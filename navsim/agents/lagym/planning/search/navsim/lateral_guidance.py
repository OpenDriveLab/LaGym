"""NAVSIM lateral offsets for root proposals and their child branches."""

import math
from dataclasses import dataclass
from typing import Sequence

import torch


def waypoint_profile(name: str, poses: int, reference: torch.Tensor) -> torch.Tensor:
    progress = torch.linspace(
        1.0 / poses, 1.0, poses, device=reference.device, dtype=reference.dtype
    )
    if name == "linear":
        return progress
    if name == "quadratic":
        return progress.square()
    if name == "smootherstep":
        return 10 * progress.pow(3) - 15 * progress.pow(4) + 6 * progress.pow(5)
    raise ValueError(f"Unsupported search guidance waypoint profile: {name!r}")


def build_lateral_scales(
    count: int, *, magnitudes: Sequence[float], reference: torch.Tensor
) -> torch.Tensor:
    """B0 followed by explicitly configured +/- magnitudes; no random draws.

    Counts select a stable prefix of [0, +m0, -m0, +m1, -m1, ...]. An even
    count ends with the positive member of a pair. Additional candidates need
    additional configured magnitudes rather than duplicated or random offsets.
    """

    if count <= 0:
        raise ValueError("Lateral candidate count must be positive.")
    values = tuple(magnitudes)
    if not values or any(
        isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= 1
        for value in values
    ) or any(left >= right for left, right in zip(values, values[1:])):
        raise ValueError("Lateral scales must be finite, strictly increasing values in (0, 1].")
    capacity = 1 + 2 * len(values)
    if count > capacity:
        raise ValueError(
            f"Requested {count} lateral candidates, but configured scales provide "
            f"only {capacity}; add values to planning.search.navsim.guidance.lateral_scales."
        )
    scales = [0.0]
    for magnitude in values:
        scales.extend((magnitude, -magnitude))
    return reference.new_tensor(scales[:count])


def build_child_scales(count: int, reference: torch.Tensor) -> torch.Tensor:
    """Continue, stop, then refine same-direction strengths without duplicates.

    The prefix is [1, 0, 1/2, 1/4, 3/4, 1/8, 3/8, ...]. Child zero
    preserves the parent's full guidance; all additional factors lie in [0, 1].
    Increasing the candidate count preserves the existing prefix and RNG state.
    """

    if count <= 0:
        raise ValueError("Continuation candidate count must be positive.")
    factors = [1.0, 0.0]
    denominator = 2
    while len(factors) < count:
        for numerator in range(1, denominator, 2):
            factors.append(numerator / denominator)
            if len(factors) == count:
                break
        denominator *= 2
    return reference.new_tensor(factors[:count])


@dataclass(frozen=True)
class LateralGuidance:
    reference_trajectory: torch.Tensor  # [B,H,3], ordinary unguided B0
    lateral_scale: torch.Tensor  # [B,K], index zero stays zero at the root
    waypoint_weights: torch.Tensor  # [H]
    max_offset_m: float
    strength: float
    denoising_steps: int

    @property
    def active_branches(self) -> torch.Tensor:
        return self.lateral_scale != 0

    def _xy_offset(self, physical: torch.Tensor) -> torch.Tensor:
        heading = self.reference_trajectory[:, None, :, 2].to(physical)
        normal = torch.stack([-heading.sin(), heading.cos()], dim=-1)
        offset = (
            self.lateral_scale.to(physical)[..., None]
            * self.waypoint_weights.to(physical)
            * self.max_offset_m
            * self.strength
        )
        return offset[..., None] * normal

    def apply(
        self, physical: torch.Tensor, *, step: int, total_steps: int
    ) -> torch.Tensor:
        """Add a reference-normal residual to x0 in the last denoising steps.

        Adapted from the waypoint profiles in 751c2c3/cbad1fe. This neither
        changes transition noise nor participates in policy likelihood replay.
        The configured offset is a per-x0 correction, not a bound on the final
        accumulated trajectory deviation.
        """

        if step < total_steps - self.denoising_steps:
            return physical
        offset = self._xy_offset(physical)
        base_xy = physical[..., :2]
        guided_xy = base_xy + offset
        origin = torch.zeros_like(base_xy[..., :1, :])
        base_delta = base_xy - torch.cat([origin, base_xy[..., :-1, :]], dim=-2)
        guided_delta = guided_xy - torch.cat([origin, guided_xy[..., :-1, :]], dim=-2)
        base_valid = torch.linalg.vector_norm(base_delta, dim=-1) > 1e-6
        guided_valid = torch.linalg.vector_norm(guided_delta, dim=-1) > 1e-6
        fallback = physical.new_tensor([1.0, 0.0])
        base_delta = torch.where(base_valid[..., None], base_delta, fallback)
        guided_delta = torch.where(guided_valid[..., None], guided_delta, fallback)
        heading_delta = (
            torch.atan2(guided_delta[..., 1], guided_delta[..., 0])
            - torch.atan2(base_delta[..., 1], base_delta[..., 0])
        )
        heading_delta = torch.where(
            base_valid & guided_valid, heading_delta, torch.zeros_like(heading_delta)
        )
        guided_heading = physical[..., 2] + heading_delta
        guided_heading = torch.atan2(guided_heading.sin(), guided_heading.cos())
        guided = torch.cat([guided_xy, guided_heading[..., None]], dim=-1)
        # Preserve B0 exactly, including its original heading representation.
        return torch.where((offset != 0).any(dim=-1, keepdim=True), guided, physical)
