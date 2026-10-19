"""CycleDiff objectives adapted to high-dimensional GastroNet components."""

import torch
from torch.nn import functional as F

from src.models.cyclediff_process import diffusion_loss


def structure_loss(a, b):
    if a.shape != b.shape or a.ndim != 4:
        raise ValueError("Structure loss needs matching latent BCHW tensors")
    a = F.normalize(a.float().flatten(2).transpose(1, 2), dim=-1)
    b = F.normalize(b.float().flatten(2).transpose(1, 2), dim=-1)
    return (a @ a.transpose(1, 2) - b @ b.transpose(1, 2)).square().mean()


def dcl_loss(fake, real, temperature=0.1):
    """Official row-vector DCL, evaluated in FP32 even under autocast.

    Positives: other real rows; negatives: fake rows. Spatial rows make the
    contrastive set nonempty even with a single image. No batch-size fiction.
    """
    if fake.shape != real.shape or fake.shape[-1] < 2:
        raise ValueError("DCL needs matching maps with at least two columns")
    fake = F.normalize(fake.float().reshape(-1, fake.shape[-1]), dim=-1)
    real = F.normalize(real.float().reshape(-1, real.shape[-1]), dim=-1)
    n = real.shape[0]
    if n < 2 or temperature <= 0:
        raise ValueError("DCL needs at least two real rows and positive temperature")
    logits = real @ torch.cat([fake, real]).T / temperature
    diagonal = torch.arange(n, device=real.device)
    logits[diagonal, n + diagonal] = -torch.finfo(logits.dtype).max
    positive = torch.ones(n, n, device=real.device) - torch.eye(n, device=real.device)
    return -(F.log_softmax(logits, dim=1)[:, n:] * positive).sum(1).div(n - 1).mean()


def components(networks, a, b, t, noise_a, noise_b):
    losses_a, ca = diffusion_loss(networks.ce, a, t, noise_a)
    losses_b, cb = diffusion_loss(networks.endo, b, t, noise_b)
    losses = {
        f"dm_{domain}_{key}": value
        for domain, result in (("CE", losses_a), ("ENDO", losses_b))
        for key, value in result.items()
    }
    losses["diffusion"] = sum(losses.values()) / 2
    return losses, ca, cb


def generator_objective(networks, a, b, t, noise_a, noise_b, weights, joint=True):
    losses, ca, cb = components(networks, a, b, t, noise_a, noise_b)
    if not joint:
        return losses["diffusion"], losses, None
    fake_b = networks.forward_translator(ca, t)
    fake_a = networks.reverse_translator(cb, t)
    cycle_a = networks.reverse_translator(fake_b, t)
    cycle_b = networks.forward_translator(fake_a, t)
    losses["cycle"] = (
        F.l1_loss(cycle_a.float(), ca.float()) + F.l1_loss(cycle_b.float(), cb.float())
    ) / 2
    losses["identity"] = (
        F.l1_loss(networks.reverse_translator(ca, t).float(), ca.float())
        + F.l1_loss(networks.forward_translator(cb, t).float(), cb.float())
    ) / 2
    losses["structure"] = (structure_loss(ca, fake_b) + structure_loss(cb, fake_a)) / 2
    losses["adversarial"] = (
        (networks.disc_endo(fake_b).float() - 1).square().mean()
        + (networks.disc_ce(fake_a).float() - 1).square().mean()
    ) / 2
    total = sum(
        weights[name] * losses[name]
        for name in ("diffusion", "cycle", "identity", "structure", "adversarial")
    )
    return total, losses, tuple(v.detach() for v in (ca, cb, fake_a, fake_b))


def discriminator_objective(networks, detached, weights):
    ca, cb, fake_a, fake_b = detached
    losses = {}
    for domain, discriminator, real, fake in (
        ("CE", networks.disc_ce, ca, fake_a),
        ("ENDO", networks.disc_endo, cb, fake_b),
    ):
        real_score, fake_score = discriminator(real), discriminator(fake)
        losses[f"disc_{domain}"] = (
            (real_score.float() - 1).square().mean()
            + fake_score.float().square().mean()
        ) / 2
        losses[f"dcl_{domain}"] = dcl_loss(
            fake_score, real_score, weights["temperature"]
        )
    total = (
        losses["disc_CE"]
        + losses["disc_ENDO"]
        + weights["dcl"] * (losses["dcl_CE"] + losses["dcl_ENDO"])
    ) / 2
    return total, losses
