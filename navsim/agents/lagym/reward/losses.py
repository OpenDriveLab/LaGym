"""Semantic supervision for reward-owned BEV features."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def bev_semantic_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    visibility: Optional[torch.Tensor],
    uncovered_weight: float,
    class_weights: Optional[torch.Tensor],
) -> torch.Tensor:
    """Visibility-aware future BEV cross entropy.

    Optional class weights redistribute semantic supervision: normalize by
    visibility times each target's class weight, rather than increasing the
    whole loss simply because objects have larger weights. The unweighted
    path keeps its historical reduction unchanged.
    """

    if logits.ndim != 5 or target.ndim != 4:
        raise ValueError(
            f"Expected logits [B,T,C,H,W] and target [B,T,H,W], got "
            f"{tuple(logits.shape)} and {tuple(target.shape)}."
        )
    if logits.shape[:2] != target.shape[:2] or logits.shape[-2:] != target.shape[-2:]:
        raise ValueError("BEV logits and targets have incompatible shapes.")
    batch, frames, classes, height, width = logits.shape
    resolved_class_weights = None
    target_class_weight = None
    if class_weights is not None:
        resolved_class_weights = torch.as_tensor(
            class_weights, device=logits.device, dtype=torch.float32
        )
        if (
            resolved_class_weights.ndim != 1
            or resolved_class_weights.numel() != classes
        ):
            raise ValueError(
                f"Expected {classes} BEV class weights, got "
                f"{tuple(resolved_class_weights.shape)}."
            )
        if not bool(torch.isfinite(resolved_class_weights).all()) or bool(
            (resolved_class_weights <= 0).any()
        ):
            raise ValueError(
                "BEV class weights must be finite and strictly positive."
            )
    loss_map = F.cross_entropy(
        logits.reshape(batch * frames, classes, height, width).float(),
        target.reshape(batch * frames, height, width).long(),
        weight=resolved_class_weights,
        reduction="none",
    ).reshape(batch, frames, height, width)
    if resolved_class_weights is not None:
        # Match cross_entropy's default ignore_index=-100 in the normalizer.
        target_indices = target.long()
        target_class_weight = torch.where(
            target_indices != -100,
            resolved_class_weights[target_indices.clamp(0, classes - 1)],
            torch.zeros_like(target_indices, dtype=torch.float32),
        )
    if visibility is None:
        if target_class_weight is not None:
            return loss_map.sum() / target_class_weight.sum().clamp_min(
                torch.finfo(torch.float32).tiny
            )
        return loss_map.mean()

    coverage = F.interpolate(
        visibility.reshape(-1, 1, *visibility.shape[-2:]).float(),
        size=(height, width),
        mode="nearest",
    ).reshape(batch, frames, height, width)
    weight = torch.where(
        coverage > 0,
        torch.ones_like(coverage),
        torch.full_like(coverage, float(uncovered_weight)),
    )
    if target_class_weight is not None:
        denominator = (weight * target_class_weight).sum().clamp_min(
            torch.finfo(torch.float32).tiny
        )
        return (loss_map * weight).sum() / denominator
    return (loss_map * weight).sum() / weight.sum().clamp_min(1.0)
