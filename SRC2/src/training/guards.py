"""Keep per-step checks, but transfer only one aggregated verdict per optimizer."""

import math

import torch


def current_losses(model):
    names = [n for n in model.loss_names if isinstance(n, str)]
    if not names:
        return {}
    device = getattr(model, "device", torch.device("cpu"))
    values = [
        torch.as_tensor(getattr(model, "loss_" + n), device=device)
        .detach()
        .to(torch.float64)
        .reshape(())
        for n in names
    ]
    # One small device-to-host transfer instead of float(tensor) for every loss.
    return dict(zip(names, torch.stack(values).cpu().tolist()))


def install_guards(model, maximum):
    if not math.isfinite(maximum) or maximum <= 0:
        raise ValueError("max_loss must be positive and finite")

    def guard(optimizer, args, kwargs):
        parameters = [p for group in optimizer.param_groups for p in group["params"]]
        if not parameters:
            return
        device = parameters[0].device
        checks = []
        for parameter in parameters:
            checks.append(torch.isfinite(parameter).all().to(device))
            if parameter.grad is not None:
                checks.append(torch.isfinite(parameter.grad).all().to(device))
        for name in model.loss_names:
            loss = getattr(model, "loss_" + name, None)
            if loss is not None:
                value = torch.as_tensor(loss, device=device).detach().to(torch.float64)
                checks.append((torch.isfinite(value) & (value.abs() <= maximum)).all())
        if not bool(torch.stack(checks).all()):
            raise FloatingPointError(
                "Non-finite parameter/gradient or invalid/exploding loss before optimizer step"
            )

    return [optimizer.register_step_pre_hook(guard) for optimizer in model.optimizers]
