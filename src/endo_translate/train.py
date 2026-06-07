from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from tqdm import tqdm

from .config import DataConfig, ExperimentConfig, LossConfig, TrainConfig, condition_channels
from .data import build_dataloader
from .losses import (
    DinoFeatureLoss,
    EdgeConsistencyLoss,
    GANLoss,
    LowFrequencyColorLoss,
    TargetColorStatsLoss,
    TotalVariationLoss,
)
from .models import PatchDiscriminator, ResUNetGenerator
from .utils import AverageMeter, ensure_dir, resolve_device, save_json, save_translation_grid, seed_everything


def build_models(cfg: ExperimentConfig, device: torch.device) -> tuple[nn.Module, nn.Module]:
    cfg.model.generator_in_channels = condition_channels(cfg.data)
    generator = ResUNetGenerator(
        in_channels=cfg.model.generator_in_channels,
        out_channels=cfg.model.generator_out_channels,
        base_channels=cfg.model.generator_base_channels,
        res_blocks=cfg.model.generator_res_blocks,
    ).to(device)
    discriminator = PatchDiscriminator(
        in_channels=cfg.model.discriminator_in_channels,
        base_channels=cfg.model.discriminator_base_channels,
        use_spectral_norm=cfg.model.use_spectral_norm,
    ).to(device)
    return generator, discriminator


def mask_from_condition(condition: torch.Tensor, cfg: DataConfig) -> torch.Tensor | None:
    if not cfg.use_mask_condition:
        return None
    index = 3
    if cfg.use_edge_condition:
        index += 1
    return condition[:, index : index + 1]


def save_checkpoint(
    path: Path,
    epoch: int,
    step: int,
    generator: nn.Module,
    discriminator: nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    cfg: ExperimentConfig,
) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "generator": generator.state_dict(),
            "discriminator": discriminator.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_d": opt_d.state_dict(),
            "config": cfg.to_dict(),
        },
        path,
    )


def load_checkpoint(
    path: Path,
    generator: nn.Module,
    discriminator: nn.Module,
    opt_g: torch.optim.Optimizer,
    opt_d: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int]:
    checkpoint = torch.load(path, map_location=device)
    generator_state = checkpoint.get("generator")
    discriminator_state = checkpoint.get("discriminator")
    if generator_state is None and "generators" in checkpoint:
        generator_state = checkpoint["generators"]["ab"]
    if discriminator_state is None and "discriminators" in checkpoint:
        discriminator_state = checkpoint["discriminators"]["b"]
    generator.load_state_dict(generator_state)
    discriminator.load_state_dict(discriminator_state)
    opt_g.load_state_dict(checkpoint["opt_g"])
    opt_d.load_state_dict(checkpoint["opt_d"])
    return int(checkpoint["epoch"]), int(checkpoint["step"])


def train(cfg: ExperimentConfig) -> None:
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    run_dir = ensure_dir(cfg.train.output_dir / time.strftime("%Y%m%d_%H%M%S"))
    sample_dir = ensure_dir(run_dir / "samples")
    ckpt_dir = ensure_dir(run_dir / "checkpoints")
    save_json(cfg.to_dict(), run_dir / "config.json")

    loader = build_dataloader(cfg.data, training=True)
    generator, discriminator = build_models(cfg, device)
    opt_g = AdamW(generator.parameters(), lr=cfg.train.lr_g, betas=cfg.train.betas)
    opt_d = AdamW(discriminator.parameters(), lr=cfg.train.lr_d, betas=cfg.train.betas)
    scaler = GradScaler(enabled=cfg.train.amp and device.type == "cuda")

    gan_loss = GANLoss(cfg.losses.gan_mode).to(device)
    edge_loss = EdgeConsistencyLoss(cfg.losses.edge_mode).to(device)
    color_loss = LowFrequencyColorLoss().to(device)
    target_color_loss = TargetColorStatsLoss().to(device)
    tv_loss = TotalVariationLoss().to(device)
    dino_loss = DinoFeatureLoss(cfg.losses.dino_model_id).to(device) if cfg.losses.dino_weight > 0 else None

    start_epoch = 0
    global_step = 0
    if cfg.train.resume:
        start_epoch, global_step = load_checkpoint(
            cfg.train.resume, generator, discriminator, opt_g, opt_d, device
        )

    for epoch in range(start_epoch, cfg.train.epochs):
        generator.train()
        discriminator.train()
        meter = AverageMeter()
        progress = tqdm(loader, desc=f"epoch {epoch + 1}/{cfg.train.epochs}")

        for batch in progress:
            source = batch["source"].to(device, non_blocking=True)
            source_condition = batch["source_condition"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            target_condition = batch["target_condition"].to(device, non_blocking=True)
            mask = mask_from_condition(source_condition, cfg.data)

            opt_d.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                fake = generator(source_condition).detach()
                pred_real = discriminator(target)
                pred_fake = discriminator(fake)
                loss_d_real = gan_loss(pred_real, True)
                loss_d_fake = gan_loss(pred_fake, False)
                loss_d = 0.5 * (loss_d_real + loss_d_fake)
            scaler.scale(loss_d).backward()
            scaler.step(opt_d)

            opt_g.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                fake = generator(source_condition)
                identity = generator(target_condition)
                pred_fake = discriminator(fake)
                loss_g_adv = gan_loss(pred_fake, True) * cfg.losses.gan_weight
                loss_edge = edge_loss(source, fake, mask if cfg.losses.mask_losses else None) * cfg.losses.edge_weight
                loss_color = color_loss(source, fake, mask if cfg.losses.mask_losses else None) * cfg.losses.color_weight
                loss_target_color = target_color_loss(fake, target) * cfg.losses.target_color_weight
                loss_identity = torch.nn.functional.l1_loss(identity, target) * cfg.losses.identity_weight
                loss_tv = tv_loss(fake) * cfg.losses.tv_weight
                loss_dino = (
                    dino_loss(source, fake) * cfg.losses.dino_weight
                    if dino_loss is not None
                    else torch.zeros((), device=device)
                )
                loss_g = (
                    loss_g_adv
                    + loss_edge
                    + loss_color
                    + loss_target_color
                    + loss_identity
                    + loss_tv
                    + loss_dino
                )

            scaler.scale(loss_g).backward()
            if cfg.train.grad_clip_norm > 0:
                scaler.unscale_(opt_g)
                torch.nn.utils.clip_grad_norm_(generator.parameters(), cfg.train.grad_clip_norm)
            scaler.step(opt_g)
            scaler.update()

            global_step += 1
            meter.update(
                loss_d=float(loss_d.detach().cpu()),
                loss_g=float(loss_g.detach().cpu()),
                adv=float(loss_g_adv.detach().cpu()),
                edge=float(loss_edge.detach().cpu()),
                color=float(loss_color.detach().cpu()),
                target_color=float(loss_target_color.detach().cpu()),
                identity=float(loss_identity.detach().cpu()),
                tv=float(loss_tv.detach().cpu()),
                dino=float(loss_dino.detach().cpu()),
            )
            if global_step % cfg.train.log_every == 0:
                progress.set_postfix(meter.mean())
                meter.reset()
            if global_step % cfg.train.sample_every == 0:
                generator.eval()
                with torch.no_grad():
                    sample_fake = generator(source_condition)
                save_translation_grid(
                    source,
                    source_condition,
                    sample_fake,
                    target,
                    sample_dir / f"step_{global_step:08d}.png",
                    max_items=cfg.train.sample_items,
                )
                generator.train()

        if (epoch + 1) % cfg.train.checkpoint_every == 0:
            save_checkpoint(
                ckpt_dir / f"epoch_{epoch + 1:04d}.pt",
                epoch + 1,
                global_step,
                generator,
                discriminator,
                opt_g,
                opt_d,
                cfg,
            )
            save_checkpoint(
                ckpt_dir / "latest.pt",
                epoch + 1,
                global_step,
                generator,
                discriminator,
                opt_g,
                opt_d,
                cfg,
            )


def parse_args() -> argparse.Namespace:
    data_defaults = DataConfig()
    train_defaults = TrainConfig()
    loss_defaults = LossConfig()
    parser = argparse.ArgumentParser(description="Train unpaired capsule-to-classical endoscopy translator.")
    parser.add_argument("--capsule-root", type=Path, default=data_defaults.capsule_root)
    parser.add_argument("--classical-root", type=Path, default=data_defaults.classical_root)
    parser.add_argument("--output-dir", type=Path, default=train_defaults.output_dir)
    parser.add_argument("--image-size", type=int, default=data_defaults.image_size)
    parser.add_argument("--batch-size", type=int, default=data_defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=train_defaults.epochs)
    parser.add_argument("--lr", type=float, default=train_defaults.lr_g)
    parser.add_argument("--num-workers", type=int, default=data_defaults.num_workers)
    parser.add_argument("--max-source-images", type=int, default=None)
    parser.add_argument("--max-target-images", type=int, default=None)
    parser.add_argument("--include-dyed-target", action="store_true", help="Keep dyed Hyper-Kvasir target classes.")
    parser.add_argument("--dino-weight", type=float, default=loss_defaults.dino_weight)
    parser.add_argument("--edge-weight", type=float, default=loss_defaults.edge_weight)
    parser.add_argument(
        "--edge-mode",
        choices=["sobel", "blurred_sobel", "scharr", "multiscale_sobel"],
        default=loss_defaults.edge_mode,
    )
    parser.add_argument("--color-weight", type=float, default=loss_defaults.color_weight)
    parser.add_argument("--target-color-weight", type=float, default=loss_defaults.target_color_weight)
    parser.add_argument("--identity-weight", type=float, default=loss_defaults.identity_weight)
    parser.add_argument("--sample-every", type=int, default=train_defaults.sample_every)
    parser.add_argument("--sample-items", type=int, default=train_defaults.sample_items)
    parser.add_argument("--log-every", type=int, default=train_defaults.log_every)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig()
    cfg.data.capsule_root = args.capsule_root
    cfg.data.classical_root = args.classical_root
    cfg.data.image_size = args.image_size
    cfg.data.batch_size = args.batch_size
    cfg.data.num_workers = args.num_workers
    cfg.data.max_source_images = args.max_source_images
    cfg.data.max_target_images = args.max_target_images
    if args.include_dyed_target:
        cfg.data.target_exclude_classes = ()
    cfg.train.output_dir = args.output_dir
    cfg.train.epochs = args.epochs
    cfg.train.lr_g = args.lr
    cfg.train.lr_d = args.lr
    cfg.train.sample_every = args.sample_every
    cfg.train.sample_items = args.sample_items
    cfg.train.log_every = args.log_every
    cfg.train.amp = not args.no_amp
    cfg.train.resume = args.resume
    cfg.losses.dino_weight = args.dino_weight
    cfg.losses.edge_weight = args.edge_weight
    cfg.losses.edge_mode = args.edge_mode
    cfg.losses.color_weight = args.color_weight
    cfg.losses.target_color_weight = args.target_color_weight
    cfg.losses.identity_weight = args.identity_weight
    train(cfg)


if __name__ == "__main__":
    main()
