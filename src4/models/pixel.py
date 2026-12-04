"""Paired restorers built with the original RGB models in src."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import AdamW

from src.endo_cut_translate.losses import PatchNCELoss
from src.endo_cut_translate.models import CUTGenerator
from src.endo_diffusion_translate.models import ControlledDenoiserUNet, DDPMScheduler
from src.endo_translate.config import DataConfig
from src.endo_translate.data import build_condition, soft_edge_map
from src.endo_translate.losses import EdgeConsistencyLoss, GANLoss
from src.endo_translate.models.discriminator import PatchDiscriminator
from src.endo_translate.models.generator import ResUNetGenerator

from src4.optimization import optimize


_CONDITION = DataConfig()


def _condition(image):
    with torch.autocast(image.device.type, enabled=False):
        return torch.stack([build_condition(frame, _CONDITION) for frame in image.float()])


def _weight(value, name, *, positive=False):
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        raise ValueError(f"Invalid {name}: {value}")
    return value


class PairedAdversarial(nn.Module):
    def __init__(
        self,
        generator,
        discriminator_base_channels,
        use_spectral_norm,
        gan_weight,
        reconstruction_weight,
    ):
        super().__init__()
        self.generator = generator
        self.discriminator = PatchDiscriminator(
            base_channels=discriminator_base_channels, use_spectral_norm=use_spectral_norm
        )
        self.adversarial = GANLoss()
        self.gan_weight = _weight(gan_weight, "gan_weight", positive=True)
        self.reconstruction_weight = _weight(
            reconstruction_weight, "reconstruction_weight", positive=True
        )

    def configure_optimizers(self, training):
        lr = training["lr"]
        betas = tuple(training.get("betas", (0.5, 0.999)))
        return {
            "generator": AdamW(self.generator.parameters(), lr=lr, betas=betas),
            "discriminator": AdamW(
                self.discriminator.parameters(), lr=training.get("lr_d", lr), betas=betas
            ),
        }

    def training_step(self, source, target, optimizers, *, grad_clip):
        condition = _condition(source)
        fake = self.generator(condition)
        loss_d = 0.5 * (
            self.adversarial(self.discriminator(target).float(), True)
            + self.adversarial(self.discriminator(fake.detach()).float(), False)
        )
        optimize(loss_d, optimizers["discriminator"], grad_clip=grad_clip)

        discriminator_was_training = self.discriminator.training
        self.discriminator.eval().requires_grad_(False)
        try:
            terms = {
                "adversarial": self.gan_weight
                * self.adversarial(self.discriminator(fake).float(), True),
                "reconstruction": self.reconstruction_weight * F.l1_loss(fake.float(), target),
            }
            terms.update(self._extra_losses(condition, fake, target))
            loss_g = sum(terms.values())
            optimize(loss_g, optimizers["generator"], grad_clip=grad_clip)
        finally:
            self.discriminator.requires_grad_(True).train(discriminator_was_training)

        return {
            name: tensor.detach().item()
            for name, tensor in {"loss": loss_g, "loss_discriminator": loss_d, **terms}.items()
        }

    def restore(self, source, *, steps, generator):
        return self.generator(_condition(source))


class PairedGAN(PairedAdversarial):
    def __init__(
        self,
        base_channels=64,
        res_blocks=4,
        discriminator_base_channels=None,
        use_spectral_norm=True,
        gan_weight=1.0,
        reconstruction_weight=5.0,
        edge_weight=10.0,
        identity_weight=2.0,
    ):
        super().__init__(
            ResUNetGenerator(base_channels=base_channels, res_blocks=res_blocks),
            discriminator_base_channels or base_channels,
            use_spectral_norm,
            gan_weight,
            reconstruction_weight,
        )
        self.edge = EdgeConsistencyLoss()
        self.edge_weight = _weight(edge_weight, "edge_weight")
        self.identity_weight = _weight(identity_weight, "identity_weight")

    def _extra_losses(self, condition, fake, target):
        terms = {}
        if self.edge_weight:
            # The paired objective compares output geometry to the clean original.
            with torch.autocast(fake.device.type, enabled=False):
                terms["edge"] = self.edge_weight * self.edge(target.float(), fake.float())
        if self.identity_weight:
            identity = self.generator(_condition(target))
            terms["identity"] = self.identity_weight * F.l1_loss(identity.float(), target)
        return terms


class PairedFastCUT(PairedAdversarial):
    def __init__(
        self,
        base_channels=64,
        res_blocks=4,
        discriminator_base_channels=None,
        use_spectral_norm=True,
        gan_weight=1.0,
        reconstruction_weight=10.0,
        nce_weight=5.0,
        nce_temperature=0.07,
        num_patches=256,
        feature_layers=(0, 2, 4),
    ):
        super().__init__(
            CUTGenerator(base_channels=base_channels, res_blocks=res_blocks),
            discriminator_base_channels or base_channels,
            use_spectral_norm,
            gan_weight,
            reconstruction_weight,
        )
        self.feature_layers = tuple(feature_layers)
        if (
            not self.feature_layers
            or len(set(self.feature_layers)) != len(self.feature_layers)
            or any(layer not in range(5) for layer in self.feature_layers)
        ):
            raise ValueError("feature_layers must list distinct FastCUT encoder layers in 0..4")
        if num_patches < 2:
            raise ValueError("FastCUT needs at least two patches for PatchNCE")
        self.nce = PatchNCELoss(_weight(nce_temperature, "nce_temperature", positive=True), num_patches)
        self.nce_weight = _weight(nce_weight, "nce_weight", positive=True)

    def _extra_losses(self, condition, fake, target):
        with torch.autocast(fake.device.type, enabled=False):
            fake = fake.float()
            edges = torch.stack([soft_edge_map(frame) for frame in fake])
            # The original FastCUT uses the same field mask for matching patches.
            fake_condition = torch.cat((fake, edges, condition[:, 4:5]), dim=1)
        queries = self.generator.encode(fake_condition, self.feature_layers)
        with torch.no_grad():
            keys = self.generator.encode(condition, self.feature_layers)
        with torch.autocast(fake.device.type, enabled=False):
            loss = self.nce([query.float() for query in queries], [key.float() for key in keys])
        return {"patchnce": self.nce_weight * loss}


class PairedUNet(nn.Module):
    def __init__(
        self,
        base_channels=64,
        res_blocks=2,
        time_channels=256,
        timesteps=1000,
        beta_start=1e-4,
        beta_end=0.02,
        img2img_strength=0.65,
    ):
        super().__init__()
        if not (timesteps >= 2 and 0 < beta_start <= beta_end < 1):
            raise ValueError("Invalid DDPM schedule")
        if not 0 < img2img_strength <= 1:
            raise ValueError("img2img_strength must be in (0, 1]")
        if time_channels < 4 or time_channels % 2:
            raise ValueError("time_channels must be an even integer >= 4")
        self.denoiser = ControlledDenoiserUNet(
            control_channels=5,
            base_channels=base_channels,
            res_blocks=res_blocks,
            time_channels=time_channels,
        )
        self.scheduler = DDPMScheduler(timesteps, beta_start, beta_end)
        self.img2img_strength = img2img_strength

    def configure_optimizers(self, training):
        return {
            "denoiser": AdamW(
                self.denoiser.parameters(),
                lr=training["lr"],
                betas=tuple(training.get("betas", (0.9, 0.999))),
            )
        }

    def training_step(self, source, target, optimizers, *, grad_clip, scaler=None):
        time = torch.randint(self.scheduler.timesteps, (len(target),), device=target.device)
        noise = torch.randn_like(target)
        noisy_target = self.scheduler.add_noise(target, noise, time)
        prediction = self.denoiser(noisy_target, time, _condition(source))
        loss = F.mse_loss(prediction.float(), noise)
        optimize(loss, optimizers["denoiser"], grad_clip=grad_clip, scaler=scaler)
        return {"loss": loss.detach().item()}

    def restore(self, source, *, steps, generator, img2img_strength=None):
        if steps < 1:
            raise ValueError("DDIM sampling needs at least one step")
        strength = self.img2img_strength if img2img_strength is None else img2img_strength
        if not 0 < strength <= 1:
            raise ValueError("img2img_strength must be in (0, 1]")
        start = max(1, int((self.scheduler.timesteps - 1) * strength))
        time = torch.full((len(source),), start, device=source.device, dtype=torch.long)
        noise = torch.randn(source.shape, device=source.device, dtype=source.dtype, generator=generator)
        sample = self.scheduler.add_noise(source, noise, time)
        control = _condition(source)
        schedule = torch.linspace(start, 0, min(steps, start + 1)).long().tolist()
        for current, following in zip(schedule, schedule[1:] + [-1]):
            time.fill_(current)
            previous_time = torch.full_like(time, following)
            prediction = self.denoiser(sample, time, control)
            sample = self.scheduler.ddim_step(prediction.float(), time, previous_time, sample)
        return sample.clamp(-1, 1)


def build_pixel_model(method: str, options: dict) -> nn.Module:
    constructor = {"gan": PairedGAN, "fastcut": PairedFastCUT, "unet": PairedUNet}[method]
    return constructor(**options)
