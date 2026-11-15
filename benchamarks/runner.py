"""Combined entry point for callers using the original protocol selector."""

from .frozen_expert import benchmark as frozen
from .shared.experiment import execute
from .training_transfer import benchmark as training


def run(config_path, protocol, output=None):
    if protocol == "frozen":
        return frozen.run(config_path, output)
    if protocol == "training":
        return training.run(config_path, output)
    if protocol == "both":
        return execute(config_path, "both", [training.evaluate_direction, frozen.evaluate_direction], output)
    raise ValueError(f"Unknown protocol: {protocol}")
