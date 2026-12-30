"""Canonical NAVSIM and HUGSIM inference settings; RL sampling remains separate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Tuple


@dataclass(frozen=True)
class NavsimSelectionConfig:
    """NAVSIM inference only. Distances are in metres, margins in score units."""

    enabled: bool = True
    far_m: float = 42.0
    spread_m: float = 0.12
    near_cost: float = 0.225
    margin: float = 0.0009
    tracking_cost: float = 0.50
    far_margin: float = 0.017

    def __post_init__(self) -> None:
        for key in ("far_m", "spread_m", "near_cost", "margin", "tracking_cost", "far_margin"):
            value = getattr(self, key)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"navsim_selection.{key} must be finite and non-negative.")


@dataclass
class NavsimLateralGuidanceConfig:
    enabled: bool = True
    waypoint_profile: str = "linear"
    max_lateral_offset_m: float = 1.0
    strength: float = 1.0
    denoising_steps: int = 4
    lateral_scales: Tuple[float, ...] = (0.2, 0.6)

    def __post_init__(self) -> None:
        _validate_guidance(self.max_lateral_offset_m, self.strength)
        if self.waypoint_profile not in ("linear", "quadratic", "smootherstep"):
            raise ValueError("Search waypoint profile must be linear, quadratic, or smootherstep.")
        if self.denoising_steps <= 0:
            raise ValueError("Search guidance denoising steps must be positive.")
        scales = self.lateral_scales
        if not scales or any(
            isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1
            for value in scales
        ) or any(left >= right for left, right in zip(scales, scales[1:])):
            raise ValueError("Lateral scales must be finite, strictly increasing values in (0, 1].")


@dataclass
class NavsimSearchConfig:
    enabled: bool = False
    first_stage_candidates: int = 5
    second_stage_candidates: int = 3
    min_reward_improvement: float = 0.0
    guidance: NavsimLateralGuidanceConfig = field(default_factory=NavsimLateralGuidanceConfig)
    selection: NavsimSelectionConfig = field(default_factory=NavsimSelectionConfig)

    @property
    def strategy(self) -> Literal["fixed_noise", "lateral_guidance"]:
        return "lateral_guidance" if self.guidance.enabled else "fixed_noise"

    def __post_init__(self) -> None:
        if self.first_stage_candidates <= 0:
            raise ValueError("first_stage_candidates must be positive.")
        if self.second_stage_candidates <= 0:
            raise ValueError("second_stage_candidates must be positive.")
        _validate_margin(self.min_reward_improvement)


@dataclass
class HugSimGuidanceConfig:
    enabled: bool = True
    max_lateral_offset_m: float = 1.0
    strength: float = 1.0

    def __post_init__(self) -> None:
        _validate_guidance(self.max_lateral_offset_m, self.strength)


@dataclass
class HugSimTailConfig:
    guidance_denoising_steps: int = 2
    guidance_braking_rates_mps2: Tuple[float, ...] = (0.0, 0.5)
    guidance_optimization_steps: int = 32
    guidance_optimization_device: str = "cpu"
    guidance_step_size: float = 0.25
    guidance_max_update_m: float = 0.15
    guidance_reference_comfort_weight: float = 2.0
    reuse_prefix_reward: bool = False
    cache_observations: bool = False
    cache_max_prefix_position_error_m: float = 0.25
    search_score_tolerance: float = 0.02
    search_max_prefix_position_error_m: float = 0.5
    search_max_prefix_speed_error_mps: float = 1.0
    search_max_prefix_heading_error_rad: float = 0.15

    def __post_init__(self) -> None:
        if self.guidance_denoising_steps <= 0:
            raise ValueError("Tail guidance denoising steps must be positive.")
        if self.guidance_optimization_device not in {"cpu", "native"}:
            raise ValueError("Tail guidance optimization device must be cpu or native.")
        if not self.guidance_braking_rates_mps2 or any(
            not math.isfinite(value) or value < 0 for value in self.guidance_braking_rates_mps2
        ):
            raise ValueError("Tail braking rates must be finite and non-negative.")
        if not isinstance(self.guidance_optimization_steps, int) or isinstance(self.guidance_optimization_steps, bool) or self.guidance_optimization_steps < 1:
            raise ValueError("Tail guidance optimization steps must be a positive integer.")
        for name in ("guidance_step_size", "guidance_max_update_m", "cache_max_prefix_position_error_m"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not math.isfinite(self.guidance_reference_comfort_weight) or self.guidance_reference_comfort_weight < 0:
            raise ValueError("Tail reference comfort weight must be finite and non-negative.")
        if not math.isfinite(self.search_score_tolerance) or not 0 <= self.search_score_tolerance <= 1:
            raise ValueError("Tail search score tolerance must be in [0, 1].")
        for name in ("search_max_prefix_position_error_m", "search_max_prefix_speed_error_mps", "search_max_prefix_heading_error_rad"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")


@dataclass
class HugSimSearchConfig:
    enabled: bool = False
    min_reward_improvement: float = 0.0
    guidance: HugSimGuidanceConfig = field(default_factory=HugSimGuidanceConfig)
    tail: HugSimTailConfig = field(default_factory=HugSimTailConfig)

    def __post_init__(self) -> None:
        _validate_margin(self.min_reward_improvement)


@dataclass
class PlanningSearchConfig:
    navsim: NavsimSearchConfig = field(default_factory=NavsimSearchConfig)
    hugsim: HugSimSearchConfig = field(default_factory=HugSimSearchConfig)


def _validate_margin(value: float) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError("min_reward_improvement must be finite and non-negative.")


def _validate_guidance(max_offset: float, strength: float) -> None:
    if not math.isfinite(max_offset) or max_offset <= 0.0:
        raise ValueError("Guidance maximum lateral offset must be finite and positive.")
    if not math.isfinite(strength) or not 0.0 < strength <= 1.0:
        raise ValueError("Guidance strength must be in (0, 1].")
