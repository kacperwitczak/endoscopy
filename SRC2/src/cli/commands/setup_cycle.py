"""Fetch immutable CycleDiff reference sources without its obsolete environment."""

import argparse
import importlib.metadata
import subprocess
import sys

from src.utils.config import PROJECT_ROOT, load_settings
from src.utils.dependencies import verify_repository


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--install-dependencies",
        action="store_true",
        help="Install requirements-cycle.txt into the active venv",
    )
    args = parser.parse_args()
    lock = load_settings(PROJECT_ROOT / "cyclediff_source.lock.yaml")
    target = PROJECT_ROOT / lock["directory"]
    if not target.exists():
        subprocess.run(
            ["git", "clone", "--no-checkout", lock["repository"], str(target)],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(target), "checkout", "--detach", lock["commit"]],
            check=True,
        )
    verify_repository(target, lock["commit"])
    if args.install_dependencies:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-r",
                str(PROJECT_ROOT / "requirements-cycle.txt"),
            ],
            check=True,
        )
    for name, version in (("timm", "1.0.27"), ("einops", "0.8.1")):
        if importlib.metadata.version(name) != version:
            raise RuntimeError(
                "Install pinned dependencies: python -m pip install -r requirements-cycle.txt"
            )
    print(
        "CycleDiff reference ready. Also run setup.py --component rae --stage1 if RAE assets are missing."
    )


if __name__ == "__main__":
    main()
