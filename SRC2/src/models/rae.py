"""Frozen official RAE baseline with strictly matched encoder and decoder weights."""

import sys
from pathlib import Path

from src.models.rae_runtime import activate_rae_runtime
from src.utils.config import PROJECT_ROOT, load_settings


def load_rae(lock_path, device):
    """Use the authors' RAE class, exact matched weights, and strict decoder loading.

    Input/output follow upstream RGB [0,1]. Output is raw (unclipped).
    All Hugging Face calls are local; no implicit network access is needed.
    """
    import torch
    from safetensors import safe_open

    lock = load_settings(lock_path)
    repo = activate_rae_runtime(lock)
    from stage1 import RAE

    if (
        not Path(sys.modules["stage1"].__file__)
        .resolve()
        .is_relative_to(repo.resolve())
    ):
        raise RuntimeError("Another stage1 package shadows the pinned official RAE")
    encoder = PROJECT_ROOT / lock["model"]["encoder_directory"]
    # The decoder's affine-free LayerNorm is tied to this standard Meta encoder;
    # GastroNet weights are deliberately not substituted.
    model = RAE(
        encoder_cls="Dinov2withNorm",
        encoder_config_path=str(encoder),
        encoder_input_size=224,
        encoder_params={"dinov2_path": str(encoder), "normalize": True},
        decoder_config_path=str(repo / "configs/decoder/ViTXL"),
        decoder_patch_size=16,
        pretrained_decoder_path=None,
        noise_tau=0.0,
        reshape_to_2d=True,
        normalization_stat_path=str(PROJECT_ROOT / lock["model"]["stats"]),
    )
    state = torch.load(
        PROJECT_ROOT / lock["model"]["decoder"],
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    model.decoder.load_state_dict(state, strict=True)
    # Reject silent missing/default initialized encoder parameters, also across
    # Transformers versions. The two affine norm tensors are removed by upstream.
    encoder_state = model.encoder.encoder.state_dict()
    with safe_open(
        encoder / "model.safetensors", framework="pt", device="cpu"
    ) as weights:
        expected = set(weights.keys()) - {"layernorm.weight", "layernorm.bias"}
        if expected != set(encoder_state):
            raise ValueError(
                "Loaded encoder keys differ from the official safetensors checkpoint"
            )
        for key, value in encoder_state.items():
            if not torch.equal(value.cpu(), weights.get_tensor(key)):
                raise ValueError(f"Encoder weight was not loaded exactly: {key}")
    if (
        model.encoder.hidden_size != 768
        or model.encoder.patch_size != 14
        or model.base_patches != 256
    ):
        raise ValueError("Unexpected matched RAE encoder geometry")
    if (
        model.encoder.encoder.layernorm.weight is not None
        or model.encoder.encoder.layernorm.bias is not None
    ):
        raise ValueError("Official RAE requires affine-free final encoder LayerNorm")
    if (
        model.latent_mean is not None and not torch.isfinite(model.latent_mean).all()
    ) or (
        model.latent_var is not None
        and (not torch.isfinite(model.latent_var).all() or (model.latent_var < 0).any())
    ):
        raise ValueError("Invalid RAE normalization statistics")
    model.requires_grad_(False).eval().to(device=device, dtype=torch.float32)
    return model, lock
