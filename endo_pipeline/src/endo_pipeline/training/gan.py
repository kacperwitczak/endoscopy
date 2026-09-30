"""Trainer jednokierunkowego GAN, CUT i FastCUT."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from tqdm import tqdm

from ..config import ExperimentConfig, save_config
from ..data import PairedRestorationDataModule, UnpairedDataModule
from ..losses import EdgeConsistencyLoss, GANLoss, LowFrequencyColorLoss, PatchNCELoss, ReconstructionLoss, TargetColorStatsLoss, TotalVariationLoss
from ..models import build_model
from .checkpointing import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint
from .utils import AverageMeter, autocast_context, configure_performance, experiment_slug, make_scaler, maybe_compile, move_batch, resolve_device, save_grid, save_json, seed_everything, unwrap_model


class GANTrainer:
    """Wspólny trainer dla GAN, CUT i FastCUT.

    Model decyduje o rodzaju generatora i dodatkowym lossie, natomiast trainer
    zarządza loaderami dwóch domen, AMP, checkpointami i logowaniem.
    """

    def __init__(self, config: ExperimentConfig) -> None:
        """Buduje modele, datamodule i optymalizery."""

        self.config = config
        self.device = resolve_device(config.training.device)
        configure_performance(config.training.tf32)
        seed_everything(config.training.seed)
        self.data = (
            PairedRestorationDataModule(config.data, domain=config.data.paired_domain, training=True)
            if config.data.mode == "paired"
            else UnpairedDataModule(config.data, training=True)
        )
        built = build_model(config)
        if not isinstance(built, tuple) or len(built) != 2:
            raise ValueError("GANTrainer wymaga modelu zwracającego generator i discriminator.")
        self.generator, self.discriminator = (module.to(self.device) for module in built)
        if config.training.channels_last and self.device.type == "cuda":
            self.generator = self.generator.to(memory_format=torch.channels_last)
            self.discriminator = self.discriminator.to(memory_format=torch.channels_last)
        self.generator = maybe_compile(self.generator, config.training.compile_model)
        self.discriminator = maybe_compile(self.discriminator, config.training.compile_model)
        lr_g = config.training.lr_g or config.training.lr
        lr_d = config.training.lr_d or config.training.lr
        self.opt_g = AdamW(self.generator.parameters(), lr=lr_g, betas=config.training.betas)
        self.opt_d = AdamW(self.discriminator.parameters(), lr=lr_d, betas=config.training.betas)
        self.scaler = make_scaler(config.training.amp and self.device.type == "cuda" and config.training.amp_dtype.lower() in {"fp16", "float16"})
        self.gan_loss = GANLoss(config.losses.gan_mode).to(self.device)
        self.edge_loss = EdgeConsistencyLoss(config.losses.edge_mode).to(self.device)
        self.color_loss = LowFrequencyColorLoss().to(self.device)
        self.reconstruction_loss = ReconstructionLoss().to(self.device)
        self.target_color_loss = TargetColorStatsLoss().to(self.device)
        self.tv_loss = TotalVariationLoss().to(self.device)
        self.nce_loss = PatchNCELoss(config.losses.nce_temperature, config.losses.num_patches).to(self.device)
        self.global_step = 0
        self.start_epoch = 0

        if config.training.resume:
            self._load_resume(config.training.resume)

    def _load_resume(self, path: Path) -> None:
        """Wczytuje stan modelu i optimizerów z checkpointu."""

        checkpoint = load_checkpoint(path, self.device)
        unwrap_model(self.generator).load_state_dict(checkpoint["generator"])
        unwrap_model(self.discriminator).load_state_dict(checkpoint["discriminator"])
        self.opt_g.load_state_dict(checkpoint["optimizer_g"])
        self.opt_d.load_state_dict(checkpoint["optimizer_d"])
        self.start_epoch = int(checkpoint.get("epoch", 0))
        self.global_step = int(checkpoint.get("step", 0))
        if checkpoint.get("rng"):
            restore_rng_state(checkpoint["rng"])

    def train(self) -> Path:
        """Uruchamia trening i zwraca katalog eksperymentu."""

        experiment_name = experiment_slug(self.config.name, self.config.model.name)
        run_dir = Path(self.config.training.output_dir) / experiment_name / time.strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        save_config(self.config, run_dir / "config.yaml")
        stats = {"epoch_batches": len(self.data), "data_mode": self.config.data.mode}
        if isinstance(self.data, UnpairedDataModule):
            stats.update({"source_batches": len(self.data.source_loader), "target_batches": len(self.data.target_loader)})
        save_json(stats, run_dir / "data_stats.json")
        sample_dir = run_dir / "samples"
        checkpoint_dir = run_dir / "checkpoints"

        for epoch in range(self.start_epoch, self.config.training.epochs):
            self.generator.train()
            self.discriminator.train()
            meter = AverageMeter()
            progress = tqdm(self.data.train_batches(), total=len(self.data), desc=f"{self.config.model.name} epoch {epoch + 1}/{self.config.training.epochs}")
            for batch in progress:
                device_batch = move_batch(batch, self.device, self.config.training.channels_last)
                metrics = self._step(device_batch)
                self.global_step += 1
                meter.update(**metrics)
                if self.global_step % self.config.training.log_every == 0:
                    progress.set_postfix(meter.mean())
                    meter.reset()
                if self.global_step % self.config.training.sample_every == 0:
                    self._sample(device_batch, sample_dir)
            if (epoch + 1) % self.config.training.checkpoint_every == 0:
                payload = self._checkpoint_payload(epoch + 1)
                save_checkpoint(checkpoint_dir / f"epoch_{epoch + 1:04d}.pt", payload)
                save_checkpoint(checkpoint_dir / "latest.pt", payload)
        return run_dir

    def _step(self, batch: dict[str, Any]) -> dict[str, float]:
        """Wykonuje aktualizację dyskryminatora i generatora."""

        source = batch["source"]
        source_condition = batch["source_condition"]
        target = batch["target"]
        target_condition = batch["target_condition"]
        source_mask = batch.get("source_loss_mask")
        target_mask = batch.get("target_loss_mask")
        generation_mask = target_mask if self.config.data.mode == "paired" else source_mask
        self.opt_d.zero_grad(set_to_none=True)
        with autocast_context(self.config.training.amp, self.config.training.amp_dtype, self.device):
            with torch.no_grad():
                fake_detached = self.generator(source_condition)
            loss_d = 0.5 * (
                self.gan_loss(self.discriminator(target), True, target_mask)
                + self.gan_loss(self.discriminator(fake_detached), False, generation_mask)
            )
        self.scaler.scale(loss_d).backward()
        self.scaler.step(self.opt_d)

        self.opt_g.zero_grad(set_to_none=True)
        with autocast_context(self.config.training.amp, self.config.training.amp_dtype, self.device):
            fake = self.generator(source_condition)
            pred_fake = self.discriminator(fake)
            loss_adv = self.gan_loss(pred_fake, True, generation_mask) * self.config.losses.gan_weight
            zero = torch.zeros((), device=self.device)
            loss_edge = zero
            loss_color = zero
            loss_identity = zero
            loss_tv = zero
            loss_target_color = zero
            identity = None
            if self.config.model.name == "gan":
                field_mask = source_condition[:, 4:5] if source_condition.shape[1] >= 5 and self.config.losses.mask_losses else None
                mask = self._intersect_masks(source_mask, field_mask) if self.config.losses.mask_losses else None
                loss_edge = self.edge_loss(source, fake, mask if self.config.losses.mask_losses else None) * self.config.losses.edge_weight
                loss_color = self.color_loss(source, fake, mask if self.config.losses.mask_losses else None) * self.config.losses.color_weight
                identity = self.generator(target_condition)
                loss_identity = self.reconstruction_loss(identity, target, target_mask) * self.config.losses.identity_weight
                loss_tv = self.tv_loss(fake, generation_mask) * self.config.losses.tv_weight
                loss_target_color = self.target_color_loss(fake, target, generation_mask, target_mask) * self.config.losses.target_color_weight
            loss_reconstruction = torch.zeros((), device=self.device)
            loss_nce = torch.zeros((), device=self.device)
            loss_nce_idt = torch.zeros((), device=self.device)
            if self.config.model.name in {"cut", "fastcut"}:
                feature_generator = unwrap_model(self.generator)
                if not hasattr(feature_generator, "encode"):
                    raise TypeError("Model CUT/FastCUT musi udostępniać metodę encode().")
                layers = tuple(self.config.model.params.get("feature_layers", (0, 2, 4)))
                fake_condition = self._condition_from_image(fake, source_condition)
                fake_features = feature_generator.encode(fake_condition, layers)
                source_features = feature_generator.encode(source_condition, layers)
                loss_nce = self.nce_loss(fake_features, source_features, source_mask) * self.config.losses.nce_weight
                if self.config.model.name == "cut" and self.config.losses.nce_idt_weight > 0:
                    identity = self.generator(target_condition)
                    identity_condition = self._condition_from_image(identity, target_condition)
                    loss_nce_idt = self.nce_loss(
                        feature_generator.encode(identity_condition, layers),
                        feature_generator.encode(target_condition, layers),
                        target_mask,
                    ) * self.config.losses.nce_idt_weight
            if self.config.data.mode == "paired" and self.config.losses.reconstruction_weight > 0:
                loss_reconstruction = self.reconstruction_loss(fake, target, target_mask) * self.config.losses.reconstruction_weight
            loss_g = loss_adv + loss_edge + loss_color + loss_target_color + loss_identity + loss_tv + loss_nce + loss_nce_idt + loss_reconstruction
        self.scaler.scale(loss_g).backward()
        if self.config.training.grad_clip_norm > 0:
            self.scaler.unscale_(self.opt_g)
            torch.nn.utils.clip_grad_norm_(self.generator.parameters(), self.config.training.grad_clip_norm)
        self.scaler.step(self.opt_g)
        self.scaler.update()
        return {"loss_d": float(loss_d.detach()), "loss_g": float(loss_g.detach()), "adv": float(loss_adv.detach()), "edge": float(loss_edge.detach()), "nce": float(loss_nce.detach()), "target_color": float(loss_target_color.detach())}

    @staticmethod
    def _condition_from_image(image: torch.Tensor, template: torch.Tensor) -> torch.Tensor:
        """Podmienia RGB w condition, zachowując maskę z template."""

        from ..data.conditions import soft_edge_map

        channels = [image, soft_edge_map(image)]
        if template.shape[1] >= 5:
            channels.append(template[:, 4:5])
        return torch.cat(channels, dim=1)

    @staticmethod
    def _intersect_masks(first: torch.Tensor | None, second: torch.Tensor | None) -> torch.Tensor | None:
        """Łączy maski wiarygodności, zachowując piksele ważne w obu."""

        if first is None:
            return second
        if second is None:
            return first
        return first * second

    def _sample(self, batch: dict[str, Any], sample_dir: Path) -> None:
        """Zapisuje wizualizację source/fake/target."""

        self.generator.eval()
        with torch.no_grad():
            fake = self.generator(batch["source_condition"])
        path = sample_dir / f"step_{self.global_step:08d}.png"
        save_grid([batch["source"], fake, batch["target"]], path, min(self.config.evaluation.sample_items, batch["source"].shape[0]))
        self.generator.train()

    def _checkpoint_payload(self, epoch: int) -> dict[str, Any]:
        """Buduje kompletny payload checkpointu."""

        return {
            "epoch": epoch,
            "step": self.global_step,
            "generator": unwrap_model(self.generator).state_dict(),
            "discriminator": unwrap_model(self.discriminator).state_dict(),
            "optimizer_g": self.opt_g.state_dict(),
            "optimizer_d": self.opt_d.state_dict(),
            "config": self.config.to_dict(),
            "rng": capture_rng_state(),
        }
