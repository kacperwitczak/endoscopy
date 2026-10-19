"""Validate the new experiment without routing it through the GAN/decoder trainers."""

from pathlib import Path

from src.models.generators.gastronet_rae import validate_rae_spec
from src.utils.config import PROJECT_ROOT
from src.utils.validation import finite_number, integer


def validate_cycle_config(config):
    if config.get("training_mode") != "cyclediff":
        raise ValueError("Expected cyclediff training_mode")
    name = config.get("name")
    if not isinstance(name, str) or not name or Path(name).name != name:
        raise ValueError("Cycle run name must be one path component")
    validate_rae_spec(config["generator"])
    spec = config["generator"]
    if (
        spec.get("encoder_size") != 224
        or not spec.get("affine_free_norm")
        or spec.get("input_resize") != "bicubic"
    ):
        raise ValueError(
            "Cycle RAE requires the trained 224px affine-free bicubic contract"
        )
    if not spec.get("decoder_checkpoint") or not spec.get("decoder_checkpoint_sha256"):
        raise ValueError("Cycle translation requires a pinned trained decoder export")
    prep = config["preprocessing"]
    if (
        prep.get("size") != 256
        or prep.get("geometry") != "pad"
        or prep.get("crop_black_border")
        or prep.get("horizontal_flip")
        or prep.get("max_crop_fraction", 0)
    ):
        raise ValueError(
            "Cycle preprocessing must preserve the full deterministic 256px frame"
        )
    if config["dit"]["channels"] != 768 or config["dit"]["grid"] != 16:
        raise ValueError("Cycle DiT must preserve all 768x16x16 encoder coordinates")
    for key in (
        "batch_size",
        "accumulation_steps",
        "pretrain_updates",
        "joint_updates",
        "cache_batch_size",
        "log_every",
        "sample_every",
        "validation_every",
        "validation_batch_size",
        "save_every",
        "warmup_updates",
    ):
        integer(config[key], key)
    integer(config["seed"], "seed", minimum=0)
    integer(config["ema_copy_updates"], "ema_copy_updates", minimum=0)
    if config["precision"] not in ("bf16", "float32"):
        raise ValueError("Cycle precision must be bf16 or float32")
    if finite_number(config["ema_decay"], "ema_decay", 0, 1) >= 1:
        raise ValueError("EMA decay must be below one; zero disables EMA")
    if finite_number(config["gradient_clip_norm"], "gradient_clip_norm", 0) <= 0:
        raise ValueError("Gradient clipping must be positive")
    for key, value in config["losses"].items():
        finite_number(value, f"losses.{key}", minimum=0)
    if config["losses"]["temperature"] <= 0:
        raise ValueError("DCL temperature must be positive")
    for key, value in config["optimizer"].items():
        if finite_number(value, key, minimum=0) <= 0:
            raise ValueError("Learning rates must be positive")
    for key in ("steps", "preview_steps"):
        integer(config["sampling"][key], f"sampling.{key}", minimum=2)
    epsilon = finite_number(config["diffusion"]["time_epsilon"], "time_epsilon", 0, 0.5)
    if not 0 < epsilon < 0.5 or not isinstance(config["diffusion"]["shifted"], bool):
        raise ValueError("Invalid diffusion time settings")
    for section in ("dit", "translator"):
        settings = config[section]
        if settings.get("channels") != 768 or settings.get("grid") != 16:
            raise ValueError("All generators must preserve the latent contract")
        if not isinstance(settings.get("checkpointing"), bool):
            raise ValueError("checkpointing must be boolean")
    dit = config["dit"]
    for key in ("hidden_size", "depth", "heads"):
        if not isinstance(dit[key], list) or len(dit[key]) != 2:
            raise ValueError(f"dit.{key} requires a backbone/head pair")
        for value in dit[key]:
            integer(value, f"dit.{key}")
    if dit["hidden_size"][1] < 768:
        raise ValueError("RAE DDT head width must cover all 768 latent channels")
    for width, heads in zip(dit["hidden_size"], dit["heads"]):
        if width % heads or (width // heads) % 4:
            raise ValueError("DiT RoPE needs head dimensions divisible by four")
    translator = config["translator"]
    for key in ("width", "depth", "heads"):
        integer(translator[key], f"translator.{key}")
    if (
        translator["width"] < 768
        or translator["width"] % translator["heads"]
        or translator["width"] % 4
    ):
        raise ValueError("Translator must preserve the latent width and valid heads")
    width = config["discriminator"]["width"]
    integer(width, "discriminator.width")
    if width % 32 or config["discriminator"]["channels"] != 768:
        raise ValueError(
            "Discriminator requires 768 channels and width divisible by 32"
        )
    if "sample_per_class" in config:
        integer(config["sample_per_class"], "sample_per_class")
    else:
        # Retain readability of checkpoints created with the former total limit.
        integer(config["sample_count"], "sample_count")
        if config["sample_count"] < 2 or config["sample_count"] % 2:
            raise ValueError("sample_count must be even to show both domains")
    for key in ("latent_cache", "rgb_cache"):
        if (
            not (PROJECT_ROOT / config[key])
            .resolve()
            .is_relative_to((PROJECT_ROOT / "data/cache").resolve())
        ):
            raise ValueError("Cache must stay under SRC2/data/cache")
    excluded = config.get("exclude_endo_classes", [])
    if not isinstance(excluded, list) or not all(isinstance(x, str) for x in excluded):
        raise ValueError("Excluded ENDO classes must be a list of names")
    return config
