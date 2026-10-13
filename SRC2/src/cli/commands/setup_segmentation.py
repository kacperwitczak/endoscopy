"""Download frozen SSL4GIE segmentation assets. No model training."""

import argparse
import importlib.util
import subprocess
import sys

from src.models.polyp_segmenter import segmentation_runtime
from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.files import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lock", default=str(PROJECT_ROOT / "segmentation_models.lock.yaml")
    )
    args = parser.parse_args()
    lock = load_settings(args.lock)
    dependencies = (
        "torch",
        "torchvision",
        "timm",
        "huggingface_hub",
        "safetensors",
        "tqdm",
        "requests",
        "bs4",
        "filelock",
        "matplotlib",
        "scipy",
    )
    missing = [name for name in dependencies if importlib.util.find_spec(name) is None]
    if missing:
        raise ValueError(
            f"Missing inference dependencies: {missing}. Run python -m pip install -r requirements-segmentation.txt"
        )
    runtime = PROJECT_ROOT / lock["runtime"]["directory"]
    try:
        segmentation_runtime(lock)
    except ValueError:
        if runtime.exists() and any(runtime.iterdir()):
            raise ValueError(
                "Existing segmentation runtime differs from lock; no files overwritten"
            )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--target",
                str(runtime),
                *[f"{k}=={v}" for k, v in lock["runtime"]["packages"].items()],
            ],
            check=True,
        )
        segmentation_runtime(lock)
    repo = PROJECT_ROOT / lock["source"]["directory"]
    if not repo.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", lock["source"]["repository"], str(repo)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "checkout", "--detach", lock["source"]["commit"]],
            check=True,
        )
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != lock["source"]["commit"]:
        raise ValueError("SSL4GIE source differs from lock; no checkout reset")
    spec = lock["model"]
    path = PROJECT_ROOT / spec["checkpoint"]
    if not path.exists():
        import gdown

        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".download")
        downloaded = gdown.download(
            id=spec["google_drive_id"], output=str(temporary), use_cookies=False
        )
        if (
            not downloaded
            or temporary.stat().st_size != spec["bytes"]
            or file_hash(temporary) != spec["sha256"]
        ):
            raise ValueError("Downloaded checkpoint differs from lock")
        temporary.replace(path)
    if path.stat().st_size != spec["bytes"] or file_hash(path) != spec["sha256"]:
        raise ValueError("Checkpoint differs from lock")
    print("Frozen SSL4GIE segmenter ready. No training or finetuning performed.")


if __name__ == "__main__":
    main()
