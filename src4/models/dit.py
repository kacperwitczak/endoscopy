"""Source-conditioned velocity DiT in the frozen GastroNet/RAE latent space."""

import importlib
import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from src4.optimization import optimize


IMAGE_SIZE = 256
LATENT_CHANNELS = 768
LATENT_GRID = 16
LATENT_SHAPE = (LATENT_CHANNELS, LATENT_GRID, LATENT_GRID)
SRC2 = Path(__file__).resolve().parents[2] / "SRC2"
FOUNDATION_DEFAULTS = {
    "weights": "assets/weights/dinov2.pth",
    "weights_sha256": "20ab749ec4bfdd53a79fc82784d04d9480d87d9f122b877d0f20c6f40aabdc44",
    "decoder_checkpoint": "outputs/checkpoints/gastronet_rae_decoder_scaled/best.pt",
    "decoder_checkpoint_sha256": (
        "46293789d47792053fd6914ee0373588b1889f1989e87899395913ac356b9f27"
    ),
}


def load_foundation(options, device):
    """Use the existing pinned SRC2 loader alongside the legacy root src modules."""
    foundation_options = FOUNDATION_DEFAULTS | options
    extra = options.keys() - FOUNDATION_DEFAULTS.keys()
    if extra:
        raise ValueError(f"Unknown DiT foundation settings: {sorted(extra)}")
    for key in ("weights", "decoder_checkpoint", "weights_sha256", "decoder_checkpoint_sha256"):
        if not isinstance(foundation_options[key], str) or not foundation_options[key]:
            raise ValueError(f"DiT foundation requires {key}")

    src = importlib.import_module("src")
    original_path = src.__path__
    original_bytecode = sys.dont_write_bytecode
    # The pinned Transformers build probes sklearn for text candidate generation.
    # Avoid importing that unused optional binary while starting the vision codec.
    vision_only_import = "transformers" not in sys.modules and "sklearn" not in sys.modules
    try:
        src.__path__ = [*original_path, str(SRC2 / "src")]
        sys.dont_write_bytecode = True
        if vision_only_import:
            sys.modules["sklearn"] = None
        module = importlib.import_module("src.models.generators.gastronet_rae")
        if not Path(module.__file__).resolve().is_relative_to(SRC2 / "src"):
            raise RuntimeError("The loaded GastroNet adapter is outside SRC2")
        spec = {
            **foundation_options,
            "type": "gastronet_rae",
            "encoder_size": 224,
            "input_resize": "bicubic",
            "affine_free_norm": True,
            "gradient_checkpointing": False,
        }
        return module.create_gastronet_rae(spec, device)
    finally:
        src.__path__ = original_path
        sys.dont_write_bytecode = original_bytecode
        if vision_only_import:
            sys.modules.pop("sklearn", None)


def modulate(tokens, shift, scale):
    return tokens * (1.0 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    """Self-attention and MLP with zero-initialized time-conditioned gates."""

    def __init__(self, width, heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mlp_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens, time):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = (
            self.modulation(time).chunk(6, dim=-1)
        )
        normalized = modulate(self.attention_norm(tokens), shift_attn, scale_attn)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        tokens = tokens + gate_attn[:, None] * attended
        normalized = modulate(self.mlp_norm(tokens), shift_mlp, scale_mlp)
        return tokens + gate_mlp[:, None] * self.mlp(normalized)


class ConditionalDiT(nn.Module):
    def __init__(
        self, foundation, *, hidden_size, depth, heads, gradient_checkpointing, shifted_time
    ):
        super().__init__()
        self.gradient_checkpointing = gradient_checkpointing
        self.shifted_time = shifted_time
        # The frozen codec is loaded from verified external assets, once per process.
        object.__setattr__(self, "_foundation", foundation.eval().requires_grad_(False))
        self.foundation_provenance = dict(getattr(foundation, "provenance", {}))
        self.noisy_projection = nn.Linear(LATENT_CHANNELS, hidden_size)
        self.source_projection = nn.Linear(LATENT_CHANNELS, hidden_size)
        self.position = nn.Parameter(torch.empty(1, LATENT_GRID**2, hidden_size))
        nn.init.normal_(self.position, std=0.02)
        self.time_projection = nn.Sequential(
            nn.Linear(256, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size)
        )
        exponent = -math.log(10000) * torch.arange(128, dtype=torch.float32) / 128
        self.register_buffer("time_frequencies", exponent.exp(), persistent=False)
        self.blocks = nn.ModuleList(DiTBlock(hidden_size, heads) for _ in range(depth))
        self.output_norm = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.output_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.output_projection = nn.Linear(hidden_size, LATENT_CHANNELS)
        for layer in (self.output_modulation[-1], self.output_projection):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def configure_optimizers(self, training):
        return {"dit": torch.optim.AdamW(self.parameters(), lr=training["lr"], weight_decay=0.0)}

    @torch.no_grad()
    def encode(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise ValueError(f"DiT expects RGB BCHW at {IMAGE_SIZE}x{IMAGE_SIZE}")
        with torch.autocast(rgb.device.type, enabled=False):
            latent = self._foundation.encode(rgb.float()).float()
        if latent.shape != (len(rgb), *LATENT_SHAPE):
            raise ValueError(f"GastroNet/RAE must produce BCHW latents of shape {LATENT_SHAPE}")
        return latent

    def forward(self, noisy, source, time):
        if noisy.ndim != 4 or noisy.shape[1:] != LATENT_SHAPE or source.shape != noisy.shape:
            raise ValueError("The noisy and source latent grids must match the RAE geometry")
        if time.shape != (len(noisy),):
            raise ValueError("DiT expects one timestep per image")
        phases = 1000 * time.float()[:, None] * self.time_frequencies
        time = self.time_projection(torch.cat((phases.cos(), phases.sin()), dim=-1))
        target_tokens = self.noisy_projection(noisy.flatten(2).transpose(1, 2))
        source_tokens = self.source_projection(source.flatten(2).transpose(1, 2))
        tokens = target_tokens + source_tokens + self.position.to(target_tokens.dtype)
        for block in self.blocks:
            if self.training and self.gradient_checkpointing and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, time, use_reentrant=False)
            else:
                tokens = block(tokens, time)
        shift, scale = self.output_modulation(time).chunk(2, dim=-1)
        velocity = self.output_projection(modulate(self.output_norm(tokens), shift, scale))
        return velocity.transpose(1, 2).reshape_as(noisy)

    def _shift(self, time):
        if not self.shifted_time:
            return time
        scale = math.sqrt(math.prod(LATENT_SHAPE) / 4096)
        return scale * time / (1.0 + (scale - 1.0) * time)

    def training_step(self, source, target, optimizers, *, grad_clip):
        source_latent = self.encode(source)
        clean = self.encode(target)
        time = self._shift(
            torch.randn(len(clean), device=clean.device, dtype=clean.dtype).sigmoid()
        )
        noise = torch.randn_like(clean)
        noisy = torch.lerp(clean, noise, time[:, None, None, None])
        velocity = self(noisy, source_latent, time)
        loss = F.mse_loss(velocity.float(), noise - clean)
        optimize(loss, optimizers["dit"], grad_clip=grad_clip)
        return {"loss": loss.item(), "velocity_mse": loss.item()}

    @torch.inference_mode()
    def restore(self, source, *, steps, generator):
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("DiT sampling steps must be a positive integer")
        condition = self.encode(source)
        state = torch.randn(
            condition.shape, device=condition.device, dtype=condition.dtype, generator=generator
        )
        grid = self._shift(
            torch.linspace(1.0, 0.0, steps + 1, device=state.device, dtype=state.dtype)
        )
        for start, end in zip(grid[:-1], grid[1:]):
            velocity = self(state, condition, start.expand(len(state))).float()
            state = state + (end - start) * velocity
        if not torch.isfinite(state).all():
            raise FloatingPointError("DiT produced non-finite latents")
        restored = self._foundation.decode(state).float()
        if restored.shape != source.shape:
            raise ValueError("RAE decoder output does not match the input geometry")
        if not torch.isfinite(restored).all():
            raise FloatingPointError("RAE decoder produced non-finite RGB values")
        return restored.clamp(-1.0, 1.0)


def build_dit_model(options, device, *, foundation=None):
    defaults = {
        "hidden_size": 384,
        "depth": 8,
        "heads": 6,
        "gradient_checkpointing": True,
        "shifted_time": True,
    }
    unknown = options.keys() - defaults.keys() - {"foundation"}
    if unknown:
        raise ValueError(f"Unknown DiT settings: {sorted(unknown)}")
    settings = defaults | {key: options[key] for key in defaults.keys() & options.keys()}
    for key in ("hidden_size", "depth", "heads"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"DiT {key} must be a positive integer")
    if settings["hidden_size"] % settings["heads"]:
        raise ValueError("DiT hidden_size must be divisible by heads")
    for key in ("gradient_checkpointing", "shifted_time"):
        if not isinstance(settings[key], bool):
            raise ValueError(f"DiT {key} must be boolean")
    foundation_options = options.get("foundation", {})
    if not isinstance(foundation_options, dict):
        raise ValueError("DiT foundation settings must be a mapping")
    if foundation is None:
        foundation = load_foundation(foundation_options, device)
    foundation.to(device)
    return ConditionalDiT(foundation, **settings).to(device)
