"""Frozen GastroNet encoder with the historical trainable convolutional decoder."""

import math

import torch
from torch import nn

from src.utils.tensor_geometry import resize_bilinear


def validate_dino_spec(spec):
    allowed = {
        "type",
        "weights",
        "weights_sha256",
        "encoder_size",
        "layers",
        "adapter_channels",
        "residual_blocks",
        "decoder_channels",
    }
    if not isinstance(spec, dict) or spec.get("type") != "gastronet_dinov2":
        raise ValueError("generator.type must be gastronet_dinov2")
    if set(spec) - allowed:
        raise ValueError(
            f"Unknown DINO generator options: {sorted(set(spec) - allowed)}"
        )
    if not spec.get("weights"):
        raise ValueError("DINO generator requires local weights")
    size = spec.get("encoder_size", 336)
    layers = spec.get("layers", [11])
    if isinstance(size, bool) or not isinstance(size, int) or size < 28 or size % 14:
        raise ValueError("encoder_size must be a multiple of 14, at least 28")
    if (
        not isinstance(layers, list)
        or not layers
        or any(
            isinstance(i, bool) or not isinstance(i, int) or i not in range(12)
            for i in layers
        )
        or layers != sorted(set(layers))
    ):
        raise ValueError("DINO layers must be distinct increasing block indices 0..11")
    channels = spec.get("decoder_channels", [128, 64, 32])
    if not isinstance(channels, list) or not channels:
        raise ValueError("decoder_channels must be a nonempty list")
    for value in [
        spec.get("adapter_channels", 256),
        spec.get("residual_blocks", 3),
        *channels,
    ]:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(
                "Generator channel counts and residual_blocks must be positive integers"
            )
    if spec.get("weights_sha256") and (
        len(spec["weights_sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in spec["weights_sha256"])
    ):
        raise ValueError("weights_sha256 must be a lowercase SHA256 digest")
    return spec


def norm(channels):
    return nn.GroupNorm(math.gcd(channels, 32), channels)


class Upsample(nn.Module):
    def forward(self, x):
        return resize_bilinear(x, (x.shape[-2] * 2, x.shape[-1] * 2))


class ResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            norm(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
            norm(channels),
        )

    def forward(self, x):
        return x + self.body(x)


class DinoGenerator(nn.Module):
    """RGB [-1,1] → frozen DINO patches → learned adapter/decoder → RGB [-1,1].

    CUT's encode_only interface returns normalized spatial DINO block features.
    Frozen parameters do not disable autograd through generated images for NCE.
    No RGB skip bypasses the latent, and no feature loss is added here.
    """

    def __init__(self, encoder, spec, provenance=None, init_gain=0.02):
        super().__init__()
        validate_dino_spec(spec)
        self.encoder = encoder.eval().requires_grad_(False)
        self.provenance = provenance or {}
        self.layers = tuple(spec.get("layers", [11]))
        self.encoder_size = spec.get("encoder_size", 336)
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        width = spec.get("adapter_channels", 256)
        self.adapter = nn.Sequential(
            nn.Conv2d(encoder.embed_dim * len(self.layers), width, 1),
            norm(width),
            nn.ReLU(),
            *[ResidualBlock(width) for _ in range(spec.get("residual_blocks", 3))],
        )
        stages = []
        for channels in spec.get("decoder_channels", [128, 64, 32]):
            stages += [
                Upsample(),
                nn.Conv2d(width, channels, 3, padding=1),
                norm(channels),
                nn.ReLU(),
            ]
            width = channels
        self.decoder = nn.Sequential(*stages)
        self.to_rgb = nn.Sequential(nn.Conv2d(width, 3, 7, padding=3), nn.Tanh())
        # Initialize our trainable modules only. Never reinitialize pretrained DINO.
        for root in (self.adapter, self.decoder, self.to_rgb):
            for module in root.modules():
                if isinstance(module, nn.Conv2d):
                    nn.init.normal_(module.weight, 0, init_gain)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def prepare_encoder_input(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or not image.is_floating_point():
            raise ValueError("DINO generator expects floating RGB BCHW in [-1,1]")
        if image.shape[-2] != image.shape[-1]:
            raise ValueError(
                "Use common square padded preprocessing before the DINO generator"
            )
        rgb = (image + 1) / 2
        # Tensor operations preserve gradients; notebook NumPy/PIL helpers are not used.
        rgb = resize_bilinear(rgb, (self.encoder_size, self.encoder_size))
        return ((rgb - self.mean) / self.std).to(
            dtype=next(self.encoder.parameters()).dtype
        )

    def forward(self, image, layers=None, encode_only=False):
        if layers is None:
            layers = []
        if layers and not encode_only:
            raise ValueError("DINO feature requests require encode_only=True")
        selected = list(layers) if encode_only else list(self.layers)
        if (
            not selected
            or selected != sorted(set(selected))
            or any(i not in range(12) for i in selected)
        ):
            raise ValueError(
                "NCE layers must be distinct increasing DINO block indices 0..11"
            )
        maps = self.encoder.get_intermediate_layers(
            self.prepare_encoder_input(image), n=selected, reshape=True, norm=True
        )
        if encode_only:
            return list(maps)
        latent = torch.cat(maps, dim=1).to(dtype=self.mean.dtype)
        decoded = self.decoder(self.adapter(latent))
        decoded = resize_bilinear(decoded, image.shape[-2:])
        return self.to_rgb(decoded)
