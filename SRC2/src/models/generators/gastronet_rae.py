"""GastroNet DINOv2 encoder + authors' RAE ViTXL decoder, no channel bottleneck."""

import json
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from src.models.rae_runtime import activate_rae_runtime
from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.files import file_hash
from src.utils.tensor_geometry import resize_bilinear


def validate_rae_spec(spec):
    allowed = {
        "type",
        "weights",
        "weights_sha256",
        "encoder_size",
        "layers",
        "assets_lock",
        "decoder_checkpoint",
        "decoder_checkpoint_sha256",
        "precision",
        "gradient_checkpointing",
        "affine_free_norm",
        "input_resize",
    }
    if spec.get("type") != "gastronet_rae" or set(spec) - allowed:
        raise ValueError("Invalid GastroNet RAE generator options")
    if not spec.get("weights"):
        raise ValueError("Local GastroNet encoder weights are required")
    size = spec.get("encoder_size", 336)
    if isinstance(size, bool) or not isinstance(size, int) or size < 28 or size % 14:
        raise ValueError("encoder_size must be a multiple of 14")
    if spec.get("layers", [11]) != [11]:
        raise ValueError("First RAE variant uses the full final GastroNet block [11]")
    if spec.get("precision", "bf16") not in ("float32", "bf16"):
        raise ValueError("RAE precision must be float32 or bf16")
    if not isinstance(spec.get("gradient_checkpointing", True), bool):
        raise ValueError("gradient_checkpointing must be boolean")
    if not isinstance(spec.get("affine_free_norm", False), bool):
        raise ValueError("affine_free_norm must be boolean")
    if spec.get("input_resize", "bilinear") not in ("bilinear", "bicubic"):
        raise ValueError("input_resize must be bilinear or bicubic")
    for key in ("weights_sha256", "decoder_checkpoint_sha256"):
        value = spec.get(key)
        if value and (
            len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ValueError(f"{key} must be a lowercase SHA256 digest")
    return spec


class GastroNetRAE(nn.Module):
    trainable_module_names = ("decoder",)

    def __init__(self, encoder, decoder, spec, provenance):
        super().__init__()
        self.encoder = encoder.eval().requires_grad_(False)
        self.decoder = decoder
        self.layers = (11,)
        self.encoder_size = spec.get("encoder_size", 336)
        self.precision = spec.get("precision", "bf16")
        self.affine_free_norm = spec.get("affine_free_norm", False)
        self.input_resize = spec.get("input_resize", "bilinear")
        self.provenance = provenance
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        decoder.gradient_checkpointing = spec.get("gradient_checkpointing", True)
        decoder._gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def prepare_encoder_input(self, image):
        if image.ndim != 4 or image.shape[1] != 3 or image.shape[-1] != image.shape[-2]:
            raise ValueError("RAE generator expects square RGB BCHW")
        rgb = (image + 1) / 2
        if rgb.shape[-2:] != (self.encoder_size, self.encoder_size):
            if self.input_resize == "bicubic":
                # Match the pinned official RAE.encode; no antialias or clipping.
                rgb = torch.nn.functional.interpolate(
                    rgb,
                    size=(self.encoder_size, self.encoder_size),
                    mode="bicubic",
                    align_corners=False,
                )
            else:
                rgb = resize_bilinear(rgb, (self.encoder_size, self.encoder_size))
        return ((rgb - self.mean) / self.std).to(next(self.encoder.parameters()).dtype)

    def decode_latent(self, latent, size):
        grid = self.encoder_size // 14
        if latent.shape[1:] != (self.encoder.embed_dim, grid, grid):
            raise ValueError("GastroNet latent dimensions differ from decoder contract")
        tokens = latent.flatten(2).transpose(1, 2)
        context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if self.precision == "bf16" and tokens.is_cuda
            else nullcontext()
        )
        with context:
            logits = self.decoder(tokens, drop_cls_token=False).logits
            rgb_normalized = self.decoder.unpatchify(logits)
        rgb = rgb_normalized.float() * self.std + self.mean
        # Official geometry: 224/14 = 16 tokens per side -> 256 RGB pixels.
        # Retain resizing only for existing models using other output geometries.
        if rgb.shape[-2:] != (size, size):
            rgb = resize_bilinear(rgb, (size, size))
        return (
            rgb * 2 - 1
        )  # raw RGB; training penalizes overshoot, previews clip only for PNG

    def encode(self, image):
        """Public latent contract, identical to the reconstruction feature path."""
        return self(image, layers=[11], encode_only=True)[0]

    def decode(self, latent):
        """Native decoder geometry; no latent clipping or additional normalization."""
        return self.decode_latent(latent, self.encoder_size // 14 * 16)

    def forward(self, image, layers=None, encode_only=False):
        chosen = list(layers) if encode_only else [11]
        if (
            not chosen
            or chosen != sorted(set(chosen))
            or any(i not in range(12) for i in chosen)
        ):
            raise ValueError("DINO layers must be distinct increasing indices 0..11")
        # Frozen weights preserve autograd w.r.t. generated images for PatchNCE.
        maps = self.encoder.get_intermediate_layers(
            self.prepare_encoder_input(image),
            n=chosen,
            reshape=True,
            norm=not self.affine_free_norm,
        )
        if self.affine_free_norm:
            eps = getattr(getattr(self.encoder, "norm", None), "eps", 1e-6)
            maps = [
                torch.nn.functional.layer_norm(
                    feature.permute(0, 2, 3, 1), (feature.shape[1],), eps=eps
                ).permute(0, 3, 1, 2)
                for feature in maps
            ]
        if encode_only:
            return list(maps)
        return self.decode_latent(maps[0], image.shape[-1])


def create_gastronet_rae(spec, device, initialize_decoder=True):
    validate_rae_spec(spec)
    from src.models.encoders.gastronet import load_gastronet_dinov2

    encoder, encoder_provenance = load_gastronet_dinov2(
        PROJECT_ROOT / spec["weights"], device="cpu"
    )
    if (
        spec.get("weights_sha256")
        and encoder_provenance["weights_sha256"] != spec["weights_sha256"]
    ):
        raise ValueError("GastroNet weights differ from config")
    lock_path = PROJECT_ROOT / spec.get("assets_lock", "rae_models.lock.yaml")
    lock = load_settings(lock_path)
    repo = activate_rae_runtime(lock)
    from stage1.decoders import GeneralDecoder
    from stage1.decoders.utils import ViTMAEConfig

    params = json.loads(
        (repo / "configs/decoder/ViTXL/config.json").read_text(encoding="utf-8")
    )
    grid = spec.get("encoder_size", 336) // 14
    params.update(hidden_size=768, patch_size=16, image_size=grid * 16)
    decoder = GeneralDecoder(ViTMAEConfig(**params), num_patches=grid * grid)
    from src.models.rae_attention import enable_decoder_sdpa

    enable_decoder_sdpa(decoder)
    contract = {
        "encoder_sha256": encoder_provenance["weights_sha256"],
        "encoder_size": spec.get("encoder_size", 336),
        "layer": 11,
        "channels": 768,
        "grid": grid,
        "norm": "affine-free final LayerNorm"
        if spec.get("affine_free_norm", False)
        else "original GastroNet final affine LayerNorm",
        "input_resize": "official bicubic align_corners=False, antialias=False"
        if spec.get("input_resize", "bilinear") == "bicubic"
        else "deterministic bilinear align_corners=False",
        "decoder": "official ViTXL",
        "decoder_patch_size": 16,
        "output": "raw RGB converted to [-1,1], resized to input size",
        "rae_commit": lock["source"]["commit"],
    }
    initialization = None
    if initialize_decoder:
        path = spec.get("decoder_checkpoint")
        if path:
            path = PROJECT_ROOT / path
            if (
                spec.get("decoder_checkpoint_sha256")
                and file_hash(path) != spec["decoder_checkpoint_sha256"]
            ):
                raise ValueError(
                    "Reconstruction decoder checkpoint differs from config"
                )
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if (
                state.get("format") != "gastronet_rae_decoder_v1"
                or state.get("contract") != contract
            ):
                raise ValueError(
                    "Decoder checkpoint is not compatible with the GastroNet representation contract"
                )
            decoder.load_state_dict(state["decoder"], strict=True)
            initialization = {
                "kind": "reconstruction",
                "path": str(path),
                "sha256": file_hash(path),
                "training": state["training"],
            }
        else:
            path = PROJECT_ROOT / lock["model"]["decoder"]
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            # Preserve every official tensor when the original grid matches.
            # Other grids require new fixed positional embeddings only.
            if state["decoder_pos_embed"].shape != decoder.decoder_pos_embed.shape:
                state = {
                    **state,
                    "decoder_pos_embed": decoder.decoder_pos_embed.detach().clone(),
                }
            decoder.load_state_dict(state, strict=True)
            initialization = {
                "kind": "official_RAE_warm_start",
                "sha256": file_hash(path),
                "fixed_position_grid": grid,
            }
    provenance = {
        **encoder_provenance,
        "representation_contract": contract,
        "rae_lock_sha256": file_hash(lock_path),
        "decoder_initialization": initialization,
    }
    return GastroNetRAE(encoder, decoder, spec, provenance).to(device)


def publish_decoder(path, reconstruction_checkpoint):
    """Publish a decoder-only checkpoint selected on validation for FastCUT."""
    state = torch.load(
        reconstruction_checkpoint, map_location="cpu", weights_only=False, mmap=True
    )
    if state["config"]["generator"]["type"] != "gastronet_rae":
        raise ValueError(
            "Publishing requires a GastroNet RAE reconstruction checkpoint"
        )
    payload = {
        "format": "gastronet_rae_decoder_v1",
        "contract": state["provenance"]["encoder"]["representation_contract"],
        "decoder": state["training_state"]["ema"]
        if state["config"].get("ema_decay", 0)
        else state["modules"]["decoder"],
        "training": {
            "step": state["step"],
            "validation_l1": state["best_validation_l1"],
            "run": str(Path(reconstruction_checkpoint).resolve().parents[1]),
            "selection_digest": state["provenance"]["selection_digest"],
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)
    return file_hash(path)
