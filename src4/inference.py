"""Load SRC4 checkpoints and restore RGB images with the original geometry."""

from contextlib import nullcontext
from pathlib import Path

import torch
from torchvision.utils import save_image

from .config import METHODS, build_model
from .data import decode_image, normalize_image, seed_for
from .paths import output_path, sha256

CHECKPOINT_FORMAT = "src4_paired_restoration_v1"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def sampling_context(sampling, device):
    if torch.device(device).type == "cuda" and sampling.get("precision") == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def read_checkpoint(path):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if (
        not isinstance(state, dict)
        or state.get("format") != CHECKPOINT_FORMAT
        or state.get("config", {}).get("method") not in METHODS
    ):
        raise ValueError(f"Invalid SRC4 restoration checkpoint: {path}")
    return state


def checked_restore(model, source, steps, seed, **restore_options):
    generator = torch.Generator(device=source.device).manual_seed(seed)
    result = model.restore(source, steps=steps, generator=generator, **restore_options)
    if result.shape != source.shape or not bool(torch.isfinite(result).all()):
        raise FloatingPointError("Restorer returned invalid RGB images")
    return result.float().clamp(-1, 1)


class Restorer:
    def __init__(self, model, state, device):
        self.model = model.eval().requires_grad_(False)
        self.device = torch.device(device)
        config = state["config"]
        self.method = config["method"]
        self.seed = config["seed"]
        self.image_size = config["data"]["image_size"]
        self.resize_mode = config["data"].get("resize_mode", "letterbox")
        self.sampling_steps = config["sampling"]["steps"]
        self.sampling = config["sampling"]
        self.manifest_sha256 = state.get("manifest_sha256")
        self.fit_groups = state.get("fit_groups")
        self.foundation_provenance = state.get("foundation_provenance")

    def prepare_image(self, image):
        device = "cpu" if self.resize_mode == "square_bicubic" else self.device
        source, field = normalize_image(image.to(device, dtype=torch.float32), self.image_size,
                                        resize_mode=self.resize_mode)
        return source.to(self.device), field

    @torch.inference_mode()
    def restore(self, image, *, seed=None, steps=None):
        if (
            image.ndim != 4 or image.shape[0] < 1 or image.shape[1] != 3
            or min(image.shape[-2:]) < 1 or not image.is_floating_point()
            or not bool(torch.isfinite(image).all())
            or bool((image.min() < 0) | (image.max() > 1))
        ):
            raise ValueError("Expected finite RGB BCHW input in [0, 1]")
        steps = self.sampling_steps if steps is None else steps
        if type(steps) is not int or steps < 1:
            raise ValueError("Sampling steps must be a positive integer")
        source, field = self.prepare_image(image)
        with sampling_context(self.sampling, self.device):
            result = checked_restore(self.model, source, steps, self.seed if seed is None else seed)
        return decode_image(result, field, image.shape[-2:]).to(image.device)


def load_restorer(checkpoint, device):
    state = read_checkpoint(checkpoint)
    model = build_model(state["config"], torch.device(device))
    if getattr(model, "foundation_provenance", None) != state.get("foundation_provenance"):
        raise ValueError("Frozen foundation differs from the checkpoint")
    model.load_state_dict(state["model"])
    return Restorer(model, state, device)


def read_legacy_control(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not {"denoiser", "config", "epoch", "step"} <= state.keys():
        raise ValueError(f"Invalid legacy ControlNet checkpoint: {path}")
    config = state["config"]
    data = config["data"]
    degradation = config["synthetic_degradation"]
    if not (data["use_edge_condition"] and data["use_mask_condition"] and not data["use_depth_condition"]
            and degradation["enabled"] and degradation["use_rgb_condition"]):
        raise ValueError("The legacy checkpoint must use RGB, edge and mask conditioning")
    return state


def load_legacy_control_restorer(checkpoint, device):
    from .models.pixel import PairedUNet

    state = read_legacy_control(checkpoint)
    diffusion = dict(state["config"]["diffusion"])
    steps = diffusion.pop("sample_steps")
    model = PairedUNet(**diffusion).to(device)
    model.denoiser.load_state_dict(state["denoiser"], strict=True)
    config = {"method": "unet", "seed": state["config"]["train"]["seed"],
              "data": {"image_size": state["config"]["data"]["image_size"], "resize_mode": "square_bicubic"},
              "sampling": {"steps": steps}}
    return Restorer(model, {"config": config}, device)


def read_legacy_cut(path):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not {"generator", "config", "epoch"} <= state.keys():
        raise ValueError(f"Invalid legacy CUT checkpoint: {path}")
    return state


def load_legacy_cut_restorer(checkpoint, device):
    from dataclasses import fields

    from src.endo_cut_translate.config import DataConfig, ModelConfig, condition_channels
    from src.endo_cut_translate.models import CUTGenerator
    from src.endo_translate.data import build_condition

    state = read_legacy_cut(checkpoint)
    saved = state["config"]
    data = DataConfig(**{f.name: saved["data"][f.name] for f in fields(DataConfig) if f.name in saved["data"]})
    options = ModelConfig(**{f.name: saved["model"][f.name] for f in fields(ModelConfig) if f.name in saved["model"]})

    class LegacyCUT(CUTGenerator):
        def restore(self, source, *, steps, generator):
            return self(torch.stack([build_condition(frame, data) for frame in source]))

    model = LegacyCUT(in_channels=condition_channels(data), out_channels=options.generator_out_channels,
                      base_channels=options.generator_base_channels, res_blocks=options.generator_res_blocks)
    model.load_state_dict(state["generator"], strict=True)
    config = {"method": "fastcut", "seed": saved["train"]["seed"], "sampling": {"steps": 1},
              "data": {"image_size": data.image_size, "resize_mode": "square_bicubic"}}
    return Restorer(model.to(device), {"config": config}, device)


def restore_files(checkpoint, source, destination, *, device, steps=None, seed=None):
    from benchamarks.shared.tasks import read_image

    source = Path(source).resolve()
    files = (
        [source] if source.is_file() else
        sorted(
            path for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
    )
    if not files:
        raise FileNotFoundError(f"No input images: {source}")
    destination = output_path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    restorer = load_restorer(checkpoint, device)
    for path in files:
        relative = path.relative_to(source) if source.is_dir() else Path(path.name)
        target = destination / relative.with_name(relative.name + ".png")
        target.parent.mkdir(parents=True, exist_ok=True)
        prediction = restorer.restore(
            read_image({"image": path}),
            seed=seed_for(restorer.seed if seed is None else seed, sha256(path)),
            steps=steps,
        )
        save_image(prediction.cpu(), target)
    return destination
