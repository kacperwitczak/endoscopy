"""Encode immutable GastroNet views once; never invoked by training."""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json

from src.data.cycle_latents import prepare_latents
from src.utils.config import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--recover-partial",
        action="store_true",
        help="Recover legacy interrupted cache after content and encoder anchor checks",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_latents(
                load_settings(args.config), recover_partial=args.recover_partial
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
