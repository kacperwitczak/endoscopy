"""Validation must preserve mixed train/eval policies such as frozen encoders."""

from contextlib import contextmanager


@contextmanager
def evaluating(*modules):
    modules = [module for module in modules if module is not None]
    states = {child: child.training for module in modules for child in module.modules()}
    try:
        for module in modules:
            module.eval()
        yield
    finally:
        for child, training in states.items():
            child.training = training
