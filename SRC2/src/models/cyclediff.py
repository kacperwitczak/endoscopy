"""Local RAE DiT adapters and lightweight time-dependent CycleDiff networks."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


class TimeBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False)
        self.qkv = nn.Linear(width, width * 3)
        self.proj = nn.Linear(width, width)
        self.mlp = nn.Sequential(
            nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width)
        )
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 6))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens, time):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.modulation(time).chunk(
            6, dim=-1
        )
        x = self.norm1(tokens) * (1 + scale1[:, None]) + shift1[:, None]
        b, n, c = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(b, n, 3, self.heads, c // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        attention = (
            F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        )
        tokens = tokens + gate1[:, None] * self.proj(attention)
        x = self.norm2(tokens) * (1 + scale2[:, None]) + shift2[:, None]
        return tokens + gate2[:, None] * self.mlp(x)


class TimeTranslator(nn.Module):
    def __init__(
        self, channels=768, width=768, depth=4, heads=12, grid=16, checkpointing=True
    ):
        super().__init__()
        if width % heads or width % 4:
            raise ValueError("Translator width must divide heads and four")
        self.channels, self.grid = channels, grid
        self.checkpointing = checkpointing
        self.input = nn.Linear(channels, width)
        self.time = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.blocks = nn.ModuleList(TimeBlock(width, heads) for _ in range(depth))
        self.output = nn.Linear(width, channels)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        freq = torch.exp(
            -math.log(10000) * torch.arange(width // 4) / max(width // 4 - 1, 1)
        )
        yy, xx = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
        position = torch.cat(
            [(axis.flatten()[:, None] * freq).sin() for axis in (xx, yy)]
            + [(axis.flatten()[:, None] * freq).cos() for axis in (xx, yy)],
            dim=-1,
        )
        self.register_buffer("position", position[None])
        self.register_buffer(
            "frequency",
            torch.exp(
                -math.log(10000) * torch.arange(width // 2) / max(width // 2 - 1, 1)
            ),
        )

    def forward(self, component, t):
        if component.shape[1:] != (self.channels, self.grid, self.grid):
            raise ValueError("Translator latent contract changed")
        phase = t.float()[:, None] * self.frequency[None] * 1000
        time = self.time(torch.cat([phase.sin(), phase.cos()], dim=-1))
        tokens = self.input(component.flatten(2).transpose(1, 2)) + self.position
        for block in self.blocks:
            if self.training and self.checkpointing and torch.is_grad_enabled():
                tokens = checkpoint(block, tokens, time, use_reentrant=False)
            else:
                tokens = block(tokens, time)
        delta = self.output(tokens).transpose(1, 2).reshape_as(component)
        return component + delta


class LatentDiscriminator(nn.Module):
    def __init__(self, channels=768, width=128):
        super().__init__()
        layers = []
        for output in (width, width * 2, width * 2):
            layers.extend(
                [
                    nn.Conv2d(channels, output, 3, padding=1),
                    nn.GroupNorm(min(32, output), output),
                    nn.LeakyReLU(0.2),
                ]
            )
            channels = output
        self.layers = nn.Sequential(*layers, nn.Conv2d(channels, 1, 1))

    def forward(self, x):
        return self.layers(x)


class DualHeadDiT(nn.Module):
    def __init__(self, spec, rae_lock):
        super().__init__()
        from src.models.rae_runtime import activate_rae_runtime

        if rae_lock is not None:
            activate_rae_runtime(rae_lock)
        from stage2.models.DDT import DiTwDDTHead

        self.channels = spec.get("channels", 768)
        self.checkpointing = spec.get("checkpointing", True)
        self.network = DiTwDDTHead(
            input_size=spec.get("grid", 16),
            patch_size=1,
            in_channels=self.channels,
            hidden_size=spec["hidden_size"],
            depth=spec["depth"],
            num_heads=spec["heads"],
            num_classes=1,
            class_dropout_prob=0.0,
        )
        # The upstream transformer/unpatchifier supports a wider local output;
        # input embedding keeps its original channel count. No vendor edits.
        layer = self.network.final_layer.linear
        self.network.final_layer.linear = nn.Linear(
            layer.in_features, 2 * self.channels
        )
        nn.init.zeros_(self.network.final_layer.linear.weight)
        nn.init.zeros_(self.network.final_layer.linear.bias)
        self.network.x_channel_per_token = 2 * self.channels
        self.network.out_channels = 2 * self.channels
        # Constant zero class embedding: this model conditions only on time.
        self.network.y_embedder.embedding_table.weight.data.zero_()
        self.network.y_embedder.requires_grad_(False)

    def forward(self, z, t):
        labels = torch.zeros(z.shape[0], device=z.device, dtype=torch.long)
        if self.training and self.checkpointing and torch.is_grad_enabled():
            result = checkpoint(self.network, z, t, labels, use_reentrant=False)
        else:
            result = self.network(z, t, labels)
        return result.chunk(2, dim=1)


class CycleNetworks(nn.Module):
    def __init__(self, config, denoiser_factory=None, discriminators=True):
        super().__init__()
        if denoiser_factory is None:
            from src.models.rae_runtime import activate_rae_runtime
            from src.utils.config import PROJECT_ROOT, load_settings

            lock = load_settings(PROJECT_ROOT / config["generator"]["assets_lock"])
            activate_rae_runtime(lock)

            def denoiser_factory():
                return DualHeadDiT(config["dit"], None)

        self.ce = denoiser_factory()
        self.endo = denoiser_factory()
        self.forward_translator = TimeTranslator(**config["translator"])
        self.reverse_translator = TimeTranslator(**config["translator"])
        self.disc_ce = (
            LatentDiscriminator(**config["discriminator"])
            if discriminators
            else nn.Identity()
        )
        self.disc_endo = (
            LatentDiscriminator(**config["discriminator"])
            if discriminators
            else nn.Identity()
        )

    def generators(self):
        return {
            name: getattr(self, name)
            for name in ("ce", "endo", "forward_translator", "reverse_translator")
        }

    def translation_modules(self, direction):
        if direction == "CE_TO_ENDO":
            return self.ce, self.endo, self.forward_translator
        if direction == "ENDO_TO_CE":
            return self.endo, self.ce, self.reverse_translator
        raise ValueError("Unknown translation direction")
