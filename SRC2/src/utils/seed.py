import random
from contextlib import contextmanager

import numpy as np


@contextmanager
def preserve_random_state(device="cpu"):
    """Monitoring must not change subsequent unpaired draws or model randomness."""
    import torch

    device = torch.device(device)
    devices = (
        [device.index if device.index is not None else torch.cuda.current_device()]
        if device.type == "cuda"
        else []
    )
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def seed_everything(seed, deterministic=True):
    from src.utils.validation import integer

    integer(seed, "seed", minimum=0)
    if seed >= 2**32 or not isinstance(deterministic, bool):
        raise ValueError("seed must be below 2**32 and deterministic must be boolean")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(deterministic)


def seed_worker(worker_id):
    import torch

    seed = torch.initial_seed() % (2**32)
    random.seed(seed)
    np.random.seed(seed)


def loader_generator(seed):
    import torch

    return torch.Generator().manual_seed(seed)
