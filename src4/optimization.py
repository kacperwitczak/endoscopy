"""One finite-checked optimizer update shared by the restoration models."""

import torch


def optimize(loss, optimizer, *, grad_clip, scaler=None):
    optimizer.zero_grad(set_to_none=True)
    if not bool(torch.isfinite(loss.detach())):
        raise FloatingPointError("Nonfinite training loss")
    if scaler is None:
        loss.backward()
    else:
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    params = [
        param
        for group in optimizer.param_groups
        for param in group["params"]
        if param.grad is not None
    ]
    if not params:
        raise RuntimeError("Training loss produced no gradients")
    torch.nn.utils.clip_grad_norm_(params, grad_clip, error_if_nonfinite=scaler is None)
    if scaler is None:
        optimizer.step()
    else:
        scaler.step(optimizer)
