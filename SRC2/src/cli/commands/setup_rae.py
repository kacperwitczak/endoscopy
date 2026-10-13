"""Fetch only the pinned official RAE encoder, decoder, statistics and source."""

import argparse
import hashlib
import importlib.metadata
import subprocess
import sys
import time
import urllib.request

from src.models.rae_runtime import verify_assets
from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.files import file_hash


def download(asset):
    path = PROJECT_ROOT / asset["destination"]
    if path.exists():
        if path.stat().st_size != asset["bytes"] or file_hash(path) != asset["sha256"]:
            raise ValueError(f"Existing asset differs from lock: {path}")
        print(f"Already verified: {path.name}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".download")
    request = urllib.request.Request(
        asset["url"], headers={"User-Agent": "SRC2-RAE-diagnostic"}
    )
    sha, count, last_print = hashlib.sha256(), 0, time.monotonic()
    with (
        urllib.request.urlopen(request, timeout=60) as response,
        temporary.open("wb") as stream,
    ):
        while chunk := response.read(1024 * 1024):
            stream.write(chunk)
            sha.update(chunk)
            count += len(chunk)
            if count > asset["bytes"]:
                raise ValueError(f"Download larger than pinned asset: {path.name}")
            if time.monotonic() - last_print > 10:
                print(
                    f"{path.name}: {count / 1024**2:.0f}/{asset['bytes'] / 1024**2:.0f} MiB",
                    flush=True,
                )
                last_print = time.monotonic()
    if count != asset["bytes"] or sha.hexdigest() != asset["sha256"]:
        raise ValueError(f"Download size/hash differs from lock: {path.name}")
    temporary.replace(path)
    print(f"Downloaded and SHA256 verified: {path.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lock", default=str(PROJECT_ROOT / "rae_models.lock.yaml"))
    parser.add_argument(
        "--stage1",
        action="store_true",
        help="Also fetch pinned VGG LPIPS assets for decoder reconstruction",
    )
    args = parser.parse_args()
    lock = load_settings(args.lock)
    source = lock["source"]
    repo = PROJECT_ROOT / source["directory"]
    if not repo.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", source["repository"], str(repo)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "checkout", "--detach", source["commit"]],
            check=True,
        )
    commit = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != source["commit"]:
        raise ValueError("Existing RAE checkout differs from lock; no files were reset")
    for asset in lock["assets"]:
        download(asset)
    if args.stage1:
        download(
            {
                "url": "https://download.pytorch.org/models/vgg16-397923af.pth",
                "destination": "assets/perceptual/vgg16-397923af.pth",
                "bytes": 553433881,
                "sha256": "397923af8e79cdbb6a7127f12361acd7a2f83e06b05044ddf496e83de57a5bf0",
            }
        )
        download(
            {
                "url": "https://raw.githubusercontent.com/richzhang/PerceptualSimilarity/082bb24f84c091ea94de2867d34c4544f68e0963/lpips/weights/v0.1/vgg.pth",
                "destination": "assets/perceptual/lpips_vgg_v0.1.pth",
                "bytes": 7289,
                "sha256": "a78928a0af1e5f0fcb1f3b9e8f8c3a2a5a3de244d830ad5c1feddc79b8432868",
            }
        )
    verify_assets(lock)
    runtime = PROJECT_ROOT / lock["runtime"]["directory"]
    packages = lock["runtime"]["packages"]
    installed = {
        d.metadata["Name"].lower().replace("_", "-"): d.version
        for d in importlib.metadata.distributions(path=[str(runtime)])
    }
    if any(
        installed.get(name.lower().replace("_", "-")) != version
        for name, version in packages.items()
    ):
        if runtime.exists() and any(runtime.iterdir()):
            raise ValueError(
                "Existing isolated RAE runtime differs from lock; no files were overwritten"
            )
        runtime.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--target",
                str(runtime),
                *[f"{name}=={version}" for name, version in packages.items()],
            ],
            check=True,
        )
    print(
        "Official RAE assets and isolated dependencies ready. Existing venv was not changed.",
        flush=True,
    )


if __name__ == "__main__":
    main()
