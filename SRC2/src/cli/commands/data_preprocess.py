"""Prepare full-frame decoder RGB targets once, including held-out images."""

import argparse

from src.data.reconstruction_cache import prepare_cache
from src.data.reconstruction_training import select_data
from src.utils.config import load_settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--output", help="Cache directory under data/cache; defaults to YAML"
    )
    args = parser.parse_args()
    config = load_settings(args.config)
    cache_path = args.output or config.get("preprocessed_cache")
    if not cache_path:
        parser.error("Set preprocessed_cache in YAML or pass --output")
    prep, manifest, selected, _ = select_data(
        {k: v for k, v in config.items() if k != "preprocessed_cache"}
    )
    rows = (
        selected["train"] + selected["validation"] + manifest["splits"].get("test", [])
    )
    print(prepare_cache(cache_path, rows, prep), flush=True)


if __name__ == "__main__":
    main()
