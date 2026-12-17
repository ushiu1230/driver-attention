"""Saliency target preparation shared by training and batch checks."""

from __future__ import annotations

import torch


def normalize_saliency_targets(
    target: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clear invalid pixels and scale each target to unit mass.

    Args:
        target: Floating-point saliency maps shaped [B, 1, H, W].
        mask: Boolean valid-pixel mask with the same shape.

    Returns:
        Normalized targets and a boolean [B] tensor marking samples whose
        target has positive mass. Empty targets stay all zero.

    Raises:
        ValueError: A target contains non-finite or negative values.
    """
    if not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError("Saliency targets must be finite and non-negative")
    target = target.masked_fill(~mask, 0)
    mass = target.flatten(1).sum(dim=1, keepdim=True)
    has_mass = mass.squeeze(1) > 0
    target = target / mass.clamp_min(torch.finfo(target.dtype).tiny).view(
        -1, 1, 1, 1
    )
    return target, has_mass
