"""CycleDiff linear path, dual heads and deterministic component translation.

Reference: pinned CycleDiff/ddm/ddm_const_ode_2.py. Unlike its pixel helpers,
RAE latents are never clipped, unnormalized, or scaled from the first batch.
"""

import math

import torch


def time_shift(t, dimension=196608, base=4096):
    alpha = math.sqrt(dimension / base)
    return alpha * t / (1 + (alpha - 1) * t)


def broadcast_time(t, z):
    if t.ndim != 1 or t.shape[0] != z.shape[0]:
        raise ValueError("Time must have one value per latent")
    return t.reshape(-1, *([1] * (z.ndim - 1)))


def corrupt(z, t, noise):
    if z.shape != noise.shape:
        raise ValueError("Latent and noise shapes differ")
    time = broadcast_time(t, z)
    return (1 - time) * z + time * noise


def diffusion_loss(model, z, t, noise):
    component, predicted_noise = model(corrupt(z, t, noise), t)
    if component.shape != z.shape or predicted_noise.shape != z.shape:
        raise ValueError("CycleDiff heads must match the latent shape")
    return {
        "component": (component.float() + z.float()).square().mean(),
        "noise": (predicted_noise.float() - noise.float()).square().mean(),
    }, component


@torch.no_grad()
def translate_latent(
    source,
    source_model,
    target_model,
    translator,
    steps=100,
    dimension=196608,
    shifted=True,
):
    """Euler source inversion + target integration on exactly the same grid.

    Adaptation: consistent first-order integration replaces upstream's special
    first step. Source terminal state is reused, not replaced by unrelated noise.
    Store translated C at the departure time of each reverse interval.
    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        raise ValueError("Cycle sampling needs at least two steps")
    grid = torch.linspace(0, 1, steps + 1, device=source.device)
    if shifted:
        grid = time_shift(grid, dimension)
    state = source.float().clone()
    components = []
    c, noise = source_model(state, grid[0].expand(source.shape[0]))
    for lower, upper in zip(grid[:-1], grid[1:]):
        state = state + (upper - lower) * (c.float() + noise.float())
        # The target step leaves upper, so its conditioning must also be upper.
        # Reuse these predictions for the next source interval as well.
        c, noise = source_model(state, upper.expand(source.shape[0]))
        components.append(translator(c, upper.expand(source.shape[0])).float())
    for index in reversed(range(steps)):
        lower, upper = grid[index], grid[index + 1]
        _, noise = target_model(state, upper.expand(source.shape[0]))
        state = state + (lower - upper) * (components[index] + noise.float())
        if not bool(torch.isfinite(state).all()):
            raise FloatingPointError("Cycle sampler produced NaN/Inf")
    return state
