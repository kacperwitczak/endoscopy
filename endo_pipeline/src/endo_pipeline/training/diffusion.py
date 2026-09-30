"""Trainer zwykłej dyfuzji target-only i restoration diffusion."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW
from tqdm import tqdm

from ..config import ExperimentConfig, save_config
from ..data import PairedRestorationDataModule, TargetDiffusionDataModule
from ..losses import masked_mse
from ..models import ControlledDenoiserUNet, DDPMScheduler, build_model
from .checkpointing import capture_rng_state, load_checkpoint, restore_rng_state, save_checkpoint
from .utils import AverageMeter, autocast_context, configure_performance, experiment_slug, make_scaler, maybe_compile, move_batch, resolve_device, save_grid, save_json, seed_everything, unwrap_model


class DiffusionTrainer:
    """Trenuje denoiser na target-domain albo paired degraded/clean."""

    def __init__(self, config: ExperimentConfig) -> None:
        """Buduje odpowiedni datamodule, denoiser i scheduler."""

        self.config = config
        self.device = resolve_device(config.training.device)
        configure_performance(config.training.tf32)
        seed_everything(config.training.seed)
        if config.model.name == "diffusion_target":
            self.data = TargetDiffusionDataModule(config.data, training=True)
        elif config.model.name == "diffusion_restoration":
            self.data = PairedRestorationDataModule(config.data, domain="target", training=True)
        else:
            raise ValueError("DiffusionTrainer wymaga diffusion_target albo diffusion_restoration.")
        built = build_model(config)
        if isinstance(built, tuple):
            raise ValueError("Dyfuzja wymaga jednego denoisera.")
        self.denoiser = built.to(self.device)
        if config.training.channels_last and self.device.type == "cuda":
            self.denoiser = self.denoiser.to(memory_format=torch.channels_last)
        self.denoiser = maybe_compile(self.denoiser, config.training.compile_model)
        params = config.model.params
        self.scheduler = DDPMScheduler(
            timesteps=int(params.get("timesteps", 1000)),
            beta_start=float(params.get("beta_start", 1e-4)),
            beta_end=float(params.get("beta_end", 0.02)),
        ).to(self.device)
        self.optimizer = AdamW(self.denoiser.parameters(), lr=config.training.lr, betas=config.training.betas)
        self.scaler = make_scaler(config.training.amp and self.device.type == "cuda" and config.training.amp_dtype.lower() in {"fp16", "float16"})
        self.global_step = 0
        self.start_epoch = 0
        if config.training.resume:
            self._load_resume(config.training.resume)

    def _load_resume(self, path: Path) -> None:
        """Wczytuje denoiser, optimizer i RNG."""

        checkpoint = load_checkpoint(path, self.device)
        unwrap_model(self.denoiser).load_state_dict(checkpoint["denoiser"])
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        self.start_epoch = int(checkpoint.get("epoch", 0))
        self.global_step = int(checkpoint.get("step", 0))
        if checkpoint.get("rng"):
            restore_rng_state(checkpoint["rng"])

    def train(self) -> Path:
        """Uruchamia trening dyfuzji i zwraca katalog eksperymentu."""

        experiment_name = experiment_slug(self.config.name, self.config.model.name)
        run_dir = Path(self.config.training.output_dir) / experiment_name / time.strftime("%Y%m%d_%H%M%S")
        run_dir.mkdir(parents=True, exist_ok=True)
        save_config(self.config, run_dir / "config.yaml")
        save_json({"target_batches": len(self.data)}, run_dir / "data_stats.json")
        checkpoint_dir = run_dir / "checkpoints"
        sample_dir = run_dir / "samples"

        for epoch in range(self.start_epoch, self.config.training.epochs):
            self.denoiser.train()
            meter = AverageMeter()
            progress = tqdm(self.data.train_batches(), total=len(self.data), desc=f"{self.config.model.name} epoch {epoch + 1}/{self.config.training.epochs}")
            for raw_batch in progress:
                batch = move_batch(raw_batch, self.device, self.config.training.channels_last)
                metrics = self._step(batch)
                self.global_step += 1
                meter.update(**metrics)
                if self.global_step % self.config.training.log_every == 0:
                    progress.set_postfix(meter.mean())
                    meter.reset()
                if self.global_step % self.config.training.sample_every == 0:
                    self._sample(batch, sample_dir)
            if (epoch + 1) % self.config.training.checkpoint_every == 0:
                payload = self._checkpoint_payload(epoch + 1)
                save_checkpoint(checkpoint_dir / f"epoch_{epoch + 1:04d}.pt", payload)
                save_checkpoint(checkpoint_dir / "latest.pt", payload)
        return run_dir

    def _step(self, batch: dict[str, Any]) -> dict[str, float]:
        """Dodaje szum i optymalizuje predykcję noise."""

        if self.config.model.name == "diffusion_restoration":
            clean = batch["target"]
            control = batch["input_condition"]
            if control.shape[1] != int(self.config.model.params.get("control_channels", control.shape[1])):
                control = control[:, 3:]
        else:
            clean = batch["target"]
            control = None
        timestep = torch.randint(0, self.scheduler.timesteps, (clean.shape[0],), device=self.device, dtype=torch.long)
        noise = torch.randn_like(clean)
        noisy = self.scheduler.add_noise(clean, noise, timestep)
        self.optimizer.zero_grad(set_to_none=True)
        with autocast_context(self.config.training.amp, self.config.training.amp_dtype, self.device):
            prediction = self.denoiser(noisy, timestep, control) if control is not None else self.denoiser(noisy, timestep)
            valid_mask = batch.get("target_loss_mask")
            loss = masked_mse(prediction, noise, valid_mask)
        self.scaler.scale(loss).backward()
        if self.config.training.grad_clip_norm > 0:
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.denoiser.parameters(), self.config.training.grad_clip_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        return {"loss": float(loss.detach())}

    @torch.no_grad()
    def sample(self, image: torch.Tensor, control: torch.Tensor | None = None, steps: int = 80, strength: float = 0.45) -> torch.Tensor:
        """Wykonuje SDEdit-style sampling z DDIM."""

        self.denoiser.eval()
        start = max(1, int((self.scheduler.timesteps - 1) * max(0.0, min(1.0, strength))))
        timestep = torch.full((image.shape[0],), start, device=image.device, dtype=torch.long)
        sample = self.scheduler.add_noise(image, torch.randn_like(image), timestep)
        step_ids = torch.linspace(start, 0, min(steps, start + 1), device=image.device).long()
        for index, step in enumerate(step_ids):
            previous = step_ids[index + 1] if index + 1 < len(step_ids) else torch.tensor(-1, device=image.device)
            t = torch.full_like(timestep, int(step.item()))
            previous_t = torch.full_like(timestep, int(previous.item()))
            prediction = self.denoiser(sample, t, control) if control is not None else self.denoiser(sample, t)
            sample = self.scheduler.ddim_step(prediction, t, previous_t, sample)
        return sample.clamp(-1, 1)

    def _sample(self, batch: dict[str, Any], sample_dir: Path) -> None:
        """Zapisuje próbkę rekonstrukcji targetu."""

        clean = batch["target"]
        input_image = batch.get("input", clean)
        control = batch.get("input_condition") if self.config.model.name == "diffusion_restoration" else None
        if control is not None and control.shape[1] != int(self.config.model.params.get("control_channels", control.shape[1])):
            control = control[:, 3:]
        fake = self.sample(input_image, control, self.config.evaluation.sample_steps, self.config.evaluation.img2img_strength)
        images = [input_image, fake, clean] if "input" in batch else [clean, fake]
        save_grid(images, sample_dir / f"step_{self.global_step:08d}.png", min(self.config.evaluation.sample_items, clean.shape[0]))
        self.denoiser.train()

    def _checkpoint_payload(self, epoch: int) -> dict[str, Any]:
        """Buduje payload checkpointu dyfuzji."""

        return {
            "epoch": epoch,
            "step": self.global_step,
            "denoiser": unwrap_model(self.denoiser).state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "config": self.config.to_dict(),
            "rng": capture_rng_state(),
        }
