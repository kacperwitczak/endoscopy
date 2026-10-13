"""prepare_data command group. Run with --help to list available tasks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.cli.dispatch import dispatch

if __name__ == "__main__":
    dispatch("prepare_data")
