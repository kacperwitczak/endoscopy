from torch.nn import functional as F

from src.utils.validation import matching_rgb


def identity_loss(target, generated_target):
    matching_rgb(target, generated_target)
    return F.l1_loss(generated_target, target)
