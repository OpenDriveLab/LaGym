"""Exact epoch diagnostics on low-GT NC/DAC/TTC labels and trajectories."""

from __future__ import annotations

from typing import Dict

import torch

from navsim.agents.lagym.reward.transition import REWARD_COMPONENTS

_METRIC_NAMES = {
    "collision_free": "nc",
    "drivable_compliance": "dac",
    "ttc_safe": "ttc",
}


class LowRewardDiagnosticAccumulator:
    """Keep additive statistics outside module buffers (DDP must not broadcast them).

    Step means/rates use each reward label's fractional mask as its weight.
    Trajectories use the minimum over observed steps, independently per reward
    component, and give each observed trajectory weight one. This measures the
    evaluated windows, not an unobserved part of a scene's future.
    """

    def __init__(self, *, low_score_threshold: float = 0.5,
                 high_score_threshold: float = 0.9, risk_score_threshold: float = 0.5):
        self.low_score_threshold = low_score_threshold
        self.high_score_threshold = high_score_threshold
        self.risk_score_threshold = risk_score_threshold
        # [step/trajectory, nc/dac/ttc, total count/weight, low count/weight,
        #  target sum, prediction sum, absolute error, bias, high safe, risk hit]
        self.statistics = torch.zeros(2, len(REWARD_COMPONENTS), 10, dtype=torch.float64)

    def to(self, device: torch.device) -> "LowRewardDiagnosticAccumulator":
        self.statistics = self.statistics.to(device)
        return self

    def reset(self) -> None:
        self.statistics.zero_()

    @torch.no_grad()
    def update(self, scores: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> None:
        if scores.ndim != 3 or scores.shape[-1] != len(REWARD_COMPONENTS) or (
            scores.shape != target.shape or scores.shape != mask.shape
        ):
            raise ValueError("Low-reward diagnostics require matching [B,T,3] scores/targets/masks.")
        scores, target = scores.detach().float(), target.detach().float()
        weight = mask.detach().double()
        if not torch.isfinite(weight).all() or ((weight < 0) | (weight > 1)).any():
            raise ValueError("Reward diagnostic masks must be finite and in [0,1].")
        valid = weight > 0
        if (valid & (~torch.isfinite(scores) | ~torch.isfinite(target))).any():
            raise ValueError("Valid reward diagnostic scores/targets must be finite.")
        if (valid & ((target < 0) | (target > 1))).any():
            raise ValueError("Valid reward diagnostic targets must be in [0,1].")
        # Missing labels may contain NaNs; remove them before sums and minima.
        scores, target = torch.where(valid, scores, 0.), torch.where(valid, target, 0.)
        trajectory_scores = torch.where(valid, scores, 1.).amin(dim=1)
        trajectory_target = torch.where(valid, target, 1.).amin(dim=1)
        trajectory_weight = valid.any(dim=1).double()
        for level, prediction, truth, weights in (
            (0, scores.flatten(0, 1), target.flatten(0, 1), weight.flatten(0, 1)),
            (1, trajectory_scores, trajectory_target, trajectory_weight),
        ):
            observed = weights > 0
            low = observed & (truth <= self.low_score_threshold)
            low_weight = weights * low
            error = prediction - truth
            values = torch.stack((
                observed.double().sum(0), weights.sum(0), low.double().sum(0), low_weight.sum(0),
                (truth * low_weight).sum(0), (prediction * low_weight).sum(0),
                (error.abs() * low_weight).sum(0), (error * low_weight).sum(0),
                ((prediction >= self.high_score_threshold) * low_weight).sum(0),
                ((prediction <= self.risk_score_threshold) * low_weight).sum(0),
            ), dim=-1)
            self.statistics[level].add_(values.to(self.statistics.device))

    @staticmethod
    def metrics_from_statistics(statistics: torch.Tensor) -> Dict[str, torch.Tensor]:
        if statistics.shape != (2, len(REWARD_COMPONENTS), 10):
            raise ValueError("Expected low-reward statistics [2,3,10].")
        output = {}
        for level, level_name in enumerate(("step", "trajectory")):
            for component, component_name in enumerate(REWARD_COMPONENTS):
                name = _METRIC_NAMES[component_name]
                stats = statistics[level, component]
                count, weight, low_count, low_weight = stats[:4]

                def divide(numerator, denominator):
                    # NaN with count=0 means no evidence, not perfect accuracy.
                    return torch.where(denominator > 0, numerator / denominator.clamp_min(1e-12),
                                       denominator.new_full((), float("nan")))

                metrics = {
                    "count": low_count, "weight": low_weight, "valid_count": count,
                    "fraction": divide(low_weight, weight),
                    "gt_mean": divide(stats[4], low_weight),
                    "pred_mean": divide(stats[5], low_weight),
                    "mae": divide(stats[6], low_weight),
                    "bias": divide(stats[7], low_weight),
                    "false_safe_rate": divide(stats[8], low_weight),
                    "risk_recall": divide(stats[9], low_weight),
                }
                output.update({f"{level_name}/{name}/{key}": value for key, value in metrics.items()})
        return output
