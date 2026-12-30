"""Shared imagined-rollout objective used by RL and both inference searches."""

import math
from dataclasses import dataclass
from typing import Literal


SearchRewardRouting = Literal["soft", "hard"]


@dataclass
class RolloutObjectiveConfig:
    reward_routing: SearchRewardRouting = "soft"
    reward_threshold: float = 0.5
    progress_weight: float = 5.0
    ttc_weight: float = 5.0
    comfort_weight: float = 2.0
    progress_distance_threshold: float = 5.0
    progress_target_scale: float = 1.0

    def __post_init__(self) -> None:
        if self.reward_routing not in ("soft", "hard"):
            raise ValueError("reward_routing must be 'soft' or 'hard'.")
        if not 0.0 <= self.reward_threshold <= 1.0:
            raise ValueError("reward_threshold must be in [0, 1].")
        weights = (self.progress_weight, self.ttc_weight, self.comfort_weight)
        if any(not math.isfinite(weight) or weight < 0.0 for weight in weights):
            raise ValueError("Rollout reward weights must be finite and non-negative.")
        if sum(weights) <= 0.0:
            raise ValueError("At least one rollout reward weight must be positive.")
        if self.progress_distance_threshold < 0.0:
            raise ValueError("progress_distance_threshold must be non-negative.")
        if not math.isfinite(self.progress_target_scale) or self.progress_target_scale < 1.0:
            raise ValueError("progress_target_scale must be finite and at least 1.0.")
