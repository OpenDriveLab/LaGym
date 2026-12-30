"""Tensor-only search proxy objective, separate from PDM execution projection.

Learned NC/DAC/TTC are aggregated over the complete imagined trajectory before
this objective is applied. Progress and comfort come from executed trajectories.
This approximates PDM for search; it does not use benchmark centerlines or scores.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Literal, Optional

import torch


RewardRouting = Literal["soft", "hard"]


@dataclass(frozen=True)
class PDMRewardSelectorOutput:
    """PDM components and the final score for a candidate tree."""

    routed_components: torch.Tensor
    progress_scores: torch.Tensor
    comfort_scores: torch.Tensor
    safety_gate_scores: torch.Tensor
    trajectory_scores: torch.Tensor


@dataclass(frozen=True)
class PDMSearchObjective:
    """NC * DAC * (w_p * progress + w_t * TTC + w_c * comfort) / sum(w).

    Defaults 5/5/2 follow the NAVSIM v1 PDM component weights. The agent has
    no centerline or privileged PDM proposal, so progress is normalized against
    candidate [0, 0] (B0). NC/DAC also gate that progress reference. A
    target scale above one instead targets scaled raw B0 progress.
    """

    progress_weight: float = 5.0
    ttc_weight: float = 5.0
    comfort_weight: float = 2.0
    progress_distance_threshold: float = 5.0
    progress_target_scale: float = 1.0
    total_weight: float = field(init=False)

    def __post_init__(self) -> None:
        weights = (self.progress_weight, self.ttc_weight, self.comfort_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ValueError("PDM reward weights must be finite, non-negative, and nonzero.")
        if self.progress_distance_threshold < 0:
            raise ValueError("Progress distance threshold must be non-negative.")
        if not math.isfinite(self.progress_target_scale) or self.progress_target_scale < 1.0:
            raise ValueError("progress_target_scale must be finite and at least 1.0.")
        object.__setattr__(self, "total_weight", float(sum(weights)))
        for name in (
            "progress_weight", "ttc_weight", "comfort_weight",
            "progress_distance_threshold", "progress_target_scale",
        ):
            object.__setattr__(self, name, float(getattr(self, name)))

    @torch.no_grad()
    def score(
        self,
        raw_progress: torch.Tensor,
        comfort_scores: torch.Tensor,
        trajectory_components: torch.Tensor,
        *,
        routing: RewardRouting = "soft",
        threshold: float = 0.5,
        reference_safe_progress: Optional[torch.Tensor] = None,
        reference_raw_progress: Optional[torch.Tensor] = None,
    ) -> PDMRewardSelectorOutput:
        """Combine learned safety with projected progress and comfort."""

        candidate_shape = raw_progress.shape
        if trajectory_components.shape != (*candidate_shape, 3):
            raise ValueError(
                "Reward components must have shape [B,K1,K2,3], got "
                f"{tuple(trajectory_components.shape)}."
            )
        if comfort_scores.shape != candidate_shape:
            raise ValueError(
                "Projected comfort and progress shapes must match."
            )
        if routing not in ("soft", "hard"):
            raise ValueError(f"Unsupported reward routing: {routing!r}.")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Reward routing threshold must be in [0, 1].")

        # Reward differences inside one GRPO group can be small.  Aggregate
        # the scalar PDM terms in fp32 even when model inference uses bf16.
        components = trajectory_components.float().clamp(0.0, 1.0)
        if routing == "hard":
            components = (components >= threshold).to(components.dtype)

        nc, dac, ttc = components.unbind(dim=-1)
        safety_gate = nc * dac
        progress = self._normalize_progress(
            raw_progress.float(),
            safety_gate,
            reference_safe_progress=reference_safe_progress,
            reference_raw_progress=reference_raw_progress,
        )
        comfort_scores = comfort_scores.float()
        weighted_score = (
            self.progress_weight * progress
            + self.ttc_weight * ttc
            + self.comfort_weight * comfort_scores
        )
        trajectory_scores = safety_gate * weighted_score / self.total_weight

        return PDMRewardSelectorOutput(
            routed_components=components,
            progress_scores=progress,
            comfort_scores=comfort_scores,
            safety_gate_scores=safety_gate,
            trajectory_scores=trajectory_scores,
        )

    def _normalize_progress(
        self,
        raw_progress: torch.Tensor,
        safety_gate: torch.Tensor,
        *,
        reference_safe_progress: Optional[torch.Tensor] = None,
        reference_raw_progress: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Normalize progress against an explicit or in-tree B0 reference.

        At target scale 1: M=max(p_i*NC_i*DAC_i, p_0*NC_0*DAC_0).
        Progress is 1 when M<=5m, otherwise clip(p_i/M, 0, 1). The numerator
        is raw forward progress; the denominator and threshold are safety gated.
        """

        safe_progress = raw_progress * safety_gate
        if reference_safe_progress is None:
            reference_progress = safe_progress[:, :1, :1]
            raw_reference = raw_progress[:, :1, :1]
        else:
            reference_progress = reference_safe_progress.to(
                device=raw_progress.device,
                dtype=raw_progress.dtype,
            )
            expected_shape = (raw_progress.shape[0], 1, 1)
            if reference_progress.shape != expected_shape:
                raise ValueError(
                    "Explicit B0 safe-progress reference must have shape "
                    f"{expected_shape}, got {tuple(reference_progress.shape)}."
                )
            if reference_raw_progress is None:
                raw_reference = reference_progress
            else:
                raw_reference = reference_raw_progress.to(
                    device=raw_progress.device,
                    dtype=raw_progress.dtype,
                )
                if raw_reference.shape != expected_shape:
                    raise ValueError(
                        "Explicit B0 raw-progress reference must have shape "
                        f"{expected_shape}, got {tuple(raw_reference.shape)}."
                    )
        reference_target = reference_progress
        if self.progress_target_scale > 1.0:
            reference_target = raw_reference * self.progress_target_scale
        normalizer = torch.maximum(safe_progress, reference_target)
        normalized = (raw_progress / normalizer.clamp_min(1e-6)).clamp(0.0, 1.0)
        return torch.where(
            normalizer > self.progress_distance_threshold,
            normalized,
            torch.ones_like(normalized),
        )

