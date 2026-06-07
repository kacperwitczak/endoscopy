from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torchvision.utils import make_grid, save_image
from tqdm import tqdm

from endo_translate.data import build_dataloader
from endo_translate.utils import AverageMeter, denormalize, ensure_dir, resolve_device, save_json, seed_everything

from .config import DataConfig, DiffusionConfig, ExperimentConfig, TrainConfig
from .models import DDPMScheduler, DenoiserUNet


def build_model(cfg: ExperimentConfig, device: torch.device) -> tuple[DenoiserUNet, DDPMScheduler]:
    denoiser = DenoiserUNet(
        base_channels=cfg.diffusion.base_channels,
        res_blocks=cfg.diffusion.res_blocks,
    ).to(device)
    scheduler = DDPMScheduler(
        timesteps=cfg.diffusion.timesteps,
        beta_start=cfg.diffusion.beta_start,
        beta_end=cfg.diffusion.beta_end,
    ).to(device)
    return denoiser, scheduler


@torch.no_grad()
def translate_from_source(
    denoiser: DenoiserUNet,
    scheduler: DDPMScheduler,
    source: torch.Tensor,
    sample_steps: int,
    strength: float,
) -> torch.Tensor:
    denoiser.eval()
    strength = max(0.0, min(1.0, strength))
    start_step = max(1, int((scheduler.timesteps - 1) * strength))
    timestep = torch.full((source.shape[0],), start_step, device=source.device, dtype=torch.long)
    image = scheduler.add_noise(source, torch.randn_like(source), timestep)
    steps = min(sample_steps, start_step + 1)
    step_ids = torch.linspace(start_step, 0, steps, device=source.device).long()
    for index, step in enumerate(step_ids):
        prev_step = step_ids[index + 1] if index + 1 < len(step_ids) else torch.tensor(-1, device=source.device)
        timestep = torch.full((source.shape[0],), int(step.item()), device=source.device, dtype=torch.long)
        prev_timestep = torch.full((source.shape[0],), int(prev_step.item()), device=source.device, dtype=torch.long)
        image = scheduler.ddim_step(denoiser(image, timestep), timestep, prev_timestep, image)
    return image.clamp(-1.0, 1.0)


def save_checkpoint(path: Path, epoch: int, step: int, denoiser: DenoiserUNet, optimizer: torch.optim.Optimizer, cfg: ExperimentConfig) -> None:
    ensure_dir(path.parent)
    torch.save(
        {
            "epoch": epoch,
            "step": step,
            "denoiser": denoiser.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg.to_dict(),
        },
        path,
    )


def save_diffusion_grid(
    source: torch.Tensor,
    source_fake: torch.Tensor,
    target: torch.Tensor,
    target_fake: torch.Tensor,
    path: Path,
    max_items: int = 4,
) -> None:
    rows = [
        denormalize(source[:max_items]),
        denormalize(source_fake[:max_items]),
        denormalize(target[:max_items]),
        denormalize(target_fake[:max_items]),
    ]
    grid = make_grid(torch.cat(rows, dim=0), nrow=max_items, padding=2)
    ensure_dir(path.parent)
    save_image(grid, path)


def train(cfg: ExperimentConfig) -> None:
    seed_everything(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    run_dir = ensure_dir(cfg.train.output_dir / time.strftime("%Y%m%d_%H%M%S"))
    sample_dir = ensure_dir(run_dir / "samples")
    ckpt_dir = ensure_dir(run_dir / "checkpoints")
    save_json(cfg.to_dict(), run_dir / "config.json")

    loader = build_dataloader(cfg.data, training=True)
    denoiser, scheduler = build_model(cfg, device)
    optimizer = AdamW(denoiser.parameters(), lr=cfg.train.lr, betas=cfg.train.betas)
    scaler = GradScaler(enabled=cfg.train.amp and device.type == "cuda")

    start_epoch = 0
    global_step = 0
    if cfg.train.resume:
        checkpoint = torch.load(cfg.train.resume, map_location=device)
        denoiser.load_state_dict(checkpoint["denoiser"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint["step"])

    for epoch in range(start_epoch, cfg.train.epochs):
        denoiser.train()
        meter = AverageMeter()
        progress = tqdm(loader, desc=f"diffusion epoch {epoch + 1}/{cfg.train.epochs}")
        for batch in progress:
            source = batch["source"].to(device, non_blocking=True)
            source_condition = batch["source_condition"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            timestep = torch.randint(0, scheduler.timesteps, (target.shape[0],), device=device, dtype=torch.long)
            noise = torch.randn_like(target)
            noisy_target = scheduler.add_noise(target, noise, timestep)

            optimizer.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                noise_pred = denoiser(noisy_target, timestep)
                loss = F.mse_loss(noise_pred, noise)
            scaler.scale(loss).backward()
            if cfg.train.grad_clip_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(denoiser.parameters(), cfg.train.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            global_step += 1
            meter.update(loss=float(loss.detach().cpu()))
            if global_step % cfg.train.log_every == 0:
                progress.set_postfix(meter.mean())
                meter.reset()
            if global_step % cfg.train.sample_every == 0:
                sample_source = source[: cfg.train.sample_items]
                sample_target = target[: cfg.train.sample_items]
                source_fake = translate_from_source(
                    denoiser,
                    scheduler,
                    sample_source,
                    cfg.diffusion.sample_steps,
                    cfg.diffusion.img2img_strength,
                )
                target_fake = translate_from_source(
                    denoiser,
                    scheduler,
                    sample_target,
                    cfg.diffusion.sample_steps,
                    cfg.diffusion.img2img_strength,
                )
                save_diffusion_grid(
                    sample_source,
                    source_fake,
                    sample_target,
                    target_fake,
                    sample_dir / f"step_{global_step:08d}.png",
                    max_items=cfg.train.sample_items,
                )
                denoiser.train()

        if (epoch + 1) % cfg.train.checkpoint_every == 0:
            save_checkpoint(ckpt_dir / f"epoch_{epoch + 1:04d}.pt", epoch + 1, global_step, denoiser, optimizer, cfg)
            save_checkpoint(ckpt_dir / "latest.pt", epoch + 1, global_step, denoiser, optimizer, cfg)


def parse_args() -> argparse.Namespace:
    data_defaults = DataConfig()
    diffusion_defaults = DiffusionConfig()
    train_defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train target-domain diffusion for capsule-to-classical translation.")
    parser.add_argument("--capsule-root", type=Path, default=data_defaults.capsule_root)
    parser.add_argument("--classical-root", type=Path, default=data_defaults.classical_root)
    parser.add_argument("--output-dir", type=Path, default=train_defaults.output_dir)
    parser.add_argument("--image-size", type=int, default=data_defaults.image_size)
    parser.add_argument("--batch-size", type=int, default=data_defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=train_defaults.epochs)
    parser.add_argument("--lr", type=float, default=train_defaults.lr)
    parser.add_argument("--num-workers", type=int, default=data_defaults.num_workers)
    parser.add_argument("--max-source-images", type=int, default=None)
    parser.add_argument("--max-target-images", type=int, default=None)
    parser.add_argument("--sample-every", type=int, default=train_defaults.sample_every)
    parser.add_argument("--sample-items", type=int, default=train_defaults.sample_items)
    parser.add_argument("--sample-steps", type=int, default=diffusion_defaults.sample_steps)
    parser.add_argument("--img2img-strength", type=float, default=diffusion_defaults.img2img_strength)
    parser.add_argument("--base-channels", type=int, default=diffusion_defaults.base_channels)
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
    cfg.train.output_dir = args.output_dir
    cfg.train.epochs = args.epochs
    cfg.train.lr = args.lr
    cfg.train.sample_every = args.sample_every
    cfg.train.sample_items = args.sample_items
    cfg.train.amp = not args.no_amp
    cfg.train.resume = args.resume
    cfg.diffusion.sample_steps = args.sample_steps
    cfg.diffusion.img2img_strength = args.img2img_strength
    cfg.diffusion.base_channels = args.base_channels
    train(cfg)


if __name__ == "__main__":
    main()
