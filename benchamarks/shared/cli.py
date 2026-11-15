import argparse
from pathlib import Path


def parse_arguments(description, module_path):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config", nargs="?", type=Path, default=Path(module_path).with_name("experiment.yaml"),
                        help="Experiment YAML (default: this benchmark's experiment.yaml)")
    parser.add_argument("--output", type=Path, help="Parent directory for unique runs")
    return parser.parse_args()
