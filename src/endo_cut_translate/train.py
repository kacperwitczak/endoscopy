from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from tqdm import tqdm

from endo_translate.data import build_dataloader
from endo_translate.utils import AverageMeter, ensure_dir, resolve_device, save_json, save_translation_grid, seed_everything

from .config import DataConfig, ExperimentConfig, LossConfig, ModelConfig, TrainConfig, condition_channels
from .losses import GANLoss, PatchNCELoss
from .models import CUTGenerator, PatchDiscriminator


def build_models(cfg: ExperimentConfig, device: torch.device) -> tuple[CUTGenerator, PatchDiscriminator]:
    cfg.model.generator_in_channels = condition_channels(cfg.data)
    generator = CUTGenerator(
        in_channels=cfg.model.generator_in_channels,
        out_channels=cfg.model.generator_out_channels,
        base_channels=cfg.model.generator_base_channels,
        res_blocks=cfg.model.generator_res_blocks,
    ).to(device)
    discriminator = PatchDiscriminator(
        in_channels=cfg.model.generator_out_channels,
        base_channels=cfg.model.discriminator_base_channels,
        use_spectral_norm=cfg.model.use_spectral_norm,
    ).to(device)
    return generator, discriminator


def rgb_to_gray(image: torch.Tensor) -> torch.Tensor:
    unit = (image + 1.0) * 0.5 if image.min() < 0 else image
    return 0.299 * unit[:, 0:1] + 0.587 * unit[:, 1:2] + 0.114 * unit[:, 2:3]


def soft_edges(image: torch.Tensor) -> torch.Tensor:
    gray = rgb_to_gray(image)
    sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=gray.dtype, device=gray.device)
    sobel_y = sobel_x.t()
    gx = F.conv2d(gray, sobel_x.view(1, 1, 3, 3), padding=1)
    gy = F.conv2d(gray, sobel_y.view(1, 1, 3, 3), padding=1)
    edge = torch.sqrt(gx.square() + gy.square() + 1e-8)
    return edge / edge.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-6)


def condition_from_image(image: torch.Tensor, template_condition: torch.Tensor, cfg: DataConfig) -> torch.Tensor:
    channels = [image]
    if cfg.use_edge_condition:
        channels.append(soft_edges(image))
    if cfg.use_mask_condition:
        mask_index = 3 + int(cfg.use_edge_condition)
        channels.append(template_condition[:, mask_index : mask_index + 1])
    if cfg.use_depth_condition:
        channels.append(1.0 - soft_edges(image))
    return torch.cat(channels, dim=1)


def save_checkpoint(
    path: Path,
    epoch: int,
    step: int,
    generator: CUTGenerator,
    discriminator: PatchDiscriminator,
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
    nce_loss = PatchNCELoss(cfg.losses.nce_temperature, cfg.losses.num_patches).to(device)
    use_idt_nce = cfg.losses.mode == "cut" and cfg.losses.nce_idt_weight > 0

    start_epoch = 0
    global_step = 0
    if cfg.train.resume:
        checkpoint = torch.load(cfg.train.resume, map_location=device)
        generator.load_state_dict(checkpoint["generator"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        opt_g.load_state_dict(checkpoint["opt_g"])
        opt_d.load_state_dict(checkpoint["opt_d"])
        start_epoch = int(checkpoint["epoch"])
        global_step = int(checkpoint["step"])

    for epoch in range(start_epoch, cfg.train.epochs):
        generator.train()
        discriminator.train()
        meter = AverageMeter()
        progress = tqdm(loader, desc=f"{cfg.losses.mode} epoch {epoch + 1}/{cfg.train.epochs}")
        for batch in progress:
            source_condition = batch["source_condition"].to(device, non_blocking=True)
            target_condition = batch["target_condition"].to(device, non_blocking=True)
            source = batch["source"].to(device, non_blocking=True)
            target = batch["target"].to(device, non_blocking=True)
            layers = cfg.model.feature_layers

            opt_d.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                fake = generator(source_condition).detach()
                pred_real = discriminator(target)
                pred_fake = discriminator(fake)
                loss_d = 0.5 * (gan_loss(pred_real, True) + gan_loss(pred_fake, False))
            scaler.scale(loss_d).backward()
            scaler.step(opt_d)

            opt_g.zero_grad(set_to_none=True)
            with autocast(enabled=scaler.is_enabled()):
                fake = generator(source_condition)
                fake_condition = condition_from_image(fake, source_condition, cfg.data)
                fake_feats = generator.encode(fake_condition, layers)
                source_feats = generator.encode(source_condition, layers)
                pred_fake = discriminator(fake)
                loss_g_adv = gan_loss(pred_fake, True) * cfg.losses.gan_weight
                loss_nce = nce_loss(fake_feats, source_feats) * cfg.losses.nce_weight
                loss_nce_idt = torch.zeros((), device=device)
                if use_idt_nce:
                    identity = generator(target_condition)
                    identity_condition = condition_from_image(identity, target_condition, cfg.data)
                    idt_feats = generator.encode(identity_condition, layers)
                    target_feats = generator.encode(target_condition, layers)
                    loss_nce_idt = nce_loss(idt_feats, target_feats) * cfg.losses.nce_idt_weight
                loss_g = loss_g_adv + loss_nce + loss_nce_idt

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
                nce=float(loss_nce.detach().cpu()),
                nce_idt=float(loss_nce_idt.detach().cpu()),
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
            save_checkpoint(ckpt_dir / f"epoch_{epoch + 1:04d}.pt", epoch + 1, global_step, generator, discriminator, opt_g, opt_d, cfg)
            save_checkpoint(ckpt_dir / "latest.pt", epoch + 1, global_step, generator, discriminator, opt_g, opt_d, cfg)


def parse_args() -> argparse.Namespace:
    data_defaults = DataConfig()
    model_defaults = ModelConfig()
    loss_defaults = LossConfig()
    train_defaults = TrainConfig()
    parser = argparse.ArgumentParser(description="Train CUT/FastCUT capsule-to-classical translator.")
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
    parser.add_argument("--mode", choices=["cut", "fastcut"], default=loss_defaults.mode)
    parser.add_argument("--nce-weight", type=float, default=loss_defaults.nce_weight)
    parser.add_argument("--nce-idt-weight", type=float, default=loss_defaults.nce_idt_weight)
    parser.add_argument("--num-patches", type=int, default=loss_defaults.num_patches)
    parser.add_argument("--base-channels", type=int, default=model_defaults.generator_base_channels)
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
    cfg.model.generator_base_channels = args.base_channels
    cfg.losses.mode = args.mode
    cfg.losses.nce_weight = args.nce_weight
    cfg.losses.nce_idt_weight = args.nce_idt_weight
    cfg.losses.num_patches = args.num_patches
    cfg.train.output_dir = args.output_dir
    cfg.train.epochs = args.epochs
    cfg.train.lr_g = args.lr
    cfg.train.lr_d = args.lr
    cfg.train.sample_every = args.sample_every
    cfg.train.sample_items = args.sample_items
    cfg.train.log_every = args.log_every
    cfg.train.amp = not args.no_amp
    cfg.train.resume = args.resume
    train(cfg)


if __name__ == "__main__":
    main()
