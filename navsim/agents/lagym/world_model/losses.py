"""Token prediction and dynamics consistency objectives for world-model training."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def token_prediction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    beta_cosine: float,
    token_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Weighted SmoothL1 plus cosine distance over token features."""

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: {tuple(prediction.shape)} vs "
            f"{tuple(target.shape)}."
        )
    target = target.detach()
    smooth_l1 = F.smooth_l1_loss(
        prediction.float(),
        target.float(),
        reduction="none",
    ).mean(dim=-1)
    cosine = 1.0 - F.cosine_similarity(
        prediction.float(),
        target.float(),
        dim=-1,
    )
    if token_weight is None:
        smooth_l1_mean = smooth_l1.mean()
        cosine_mean = cosine.mean()
    else:
        if token_weight.shape != smooth_l1.shape:
            raise ValueError(
                f"Expected token_weight {tuple(smooth_l1.shape)}, got "
                f"{tuple(token_weight.shape)}."
            )
        weight = token_weight.float()
        denominator = weight.sum().clamp_min(1.0)
        smooth_l1_mean = (smooth_l1 * weight).sum() / denominator
        cosine_mean = (cosine * weight).sum() / denominator

    loss = smooth_l1_mean + float(beta_cosine) * cosine_mean
    return loss, {
        "smooth_l1": smooth_l1_mean.detach(),
        "cosine": cosine_mean.detach(),
        "pred_norm": prediction.detach().float().norm(dim=-1).mean(),
        "target_norm": target.float().norm(dim=-1).mean(),
    }


def dynamics_consistency_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    valid_mask: torch.Tensor,
    max_interval: int,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Match predicted and target latent motion over multiple time gaps.

    This is the masked token-sequence equivalent of ReSim's dynamics
    consistency loss.  For every interval ``j``, it compares
    ``prediction[t + j] - prediction[t]`` with the corresponding target
    difference.  Each sequence is normalized by its own mean absolute target
    motion plus one, then valid sequences are averaged and the interval losses
    are summed.

    Args:
        prediction: Predicted future tokens with shape ``[B, T, N, D]``.
        target: Ground-truth future tokens with the same shape.
        valid_mask: Valid-frame mask with shape ``[B, T]``.
        max_interval: Largest temporal gap to include.  Values beyond
            ``T - 1`` are ignored; zero disables the loss.
    """

    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: {tuple(prediction.shape)} vs "
            f"{tuple(target.shape)}."
        )
    if prediction.ndim != 4:
        raise ValueError(
            "Dynamics consistency expects prediction/target [B,T,N,D], got "
            f"{tuple(prediction.shape)}."
        )
    expected_mask_shape = prediction.shape[:2]
    if tuple(valid_mask.shape) != tuple(expected_mask_shape):
        raise ValueError(
            f"Expected valid_mask {tuple(expected_mask_shape)}, got "
            f"{tuple(valid_mask.shape)}."
        )
    if max_interval < 0:
        raise ValueError("max_interval must be non-negative.")

    prediction_fp32 = prediction.float()
    target_fp32 = target.detach().float()
    valid = valid_mask.to(device=prediction.device, dtype=torch.bool)
    zero = prediction_fp32.sum() * 0.0
    effective_intervals = min(int(max_interval), prediction.shape[1] - 1)
    total = zero
    metrics: Dict[str, torch.Tensor] = {}
    tokens_per_frame = prediction.shape[2] * prediction.shape[3]

    for interval in range(1, effective_intervals + 1):
        pair_valid = valid[:, interval:] & valid[:, :-interval]
        eligible = pair_valid.any(dim=1)
        pair_weight = pair_valid[:, :, None, None]

        prediction_motion = (
            prediction_fp32[:, interval:] - prediction_fp32[:, :-interval]
        )
        target_motion = target_fp32[:, interval:] - target_fp32[:, :-interval]
        motion_error = torch.where(
            pair_weight,
            prediction_motion - target_motion,
            torch.zeros_like(prediction_motion),
        )
        masked_target_motion = torch.where(
            pair_weight,
            target_motion,
            torch.zeros_like(target_motion),
        )

        denominator = (
            pair_valid.sum(dim=1).float() * float(tokens_per_frame)
        ).clamp_min(1.0)
        sample_mse = motion_error.square().sum(dim=(1, 2, 3)) / denominator
        sample_target_motion = (
            masked_target_motion.abs().sum(dim=(1, 2, 3)) / denominator
        )
        sample_loss = sample_mse / (sample_target_motion + 1.0)
        eligible_weight = eligible.float()
        eligible_count = eligible_weight.sum().clamp_min(1.0)
        interval_loss = (sample_loss * eligible_weight).sum() / eligible_count
        interval_target_motion = (
            sample_target_motion * eligible_weight
        ).sum() / eligible_count

        total = total + interval_loss
        metrics[f"loss_k{interval}"] = interval_loss.detach()
        metrics[f"target_motion_k{interval}"] = (
            interval_target_motion.detach()
        )
        metrics[f"valid_fraction_k{interval}"] = (
            pair_valid.float().mean().detach()
        )

    metrics["loss"] = total.detach()
    metrics["k_eff"] = prediction_fp32.new_tensor(
        float(max(effective_intervals, 0))
    )
    return total, metrics
