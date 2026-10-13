"""Generate a GastroNet notebook from its own template, preserving existing files."""

import argparse

from src.exploration.notebooks import build_notebook
from src.utils.config import PROJECT_ROOT

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="notebooks/gastronet_dinov2_exploration.ipynb"
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace an existing notebook",
    )
    args = parser.parse_args()
    print(build_notebook(PROJECT_ROOT / args.output, args.overwrite))
