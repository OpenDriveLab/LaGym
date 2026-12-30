"""The six first-stage maneuvers for HUGSIM two-stage search."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


BRANCH_NAMES = (
    "baseline", "left", "right",
    "distance_80", "left_distance_80", "right_distance_80",
)
LATERAL_SCALES = (0.0, 1.0, -1.0) * 2
DISTANCE_SCALES = (1.0, 1.0, 1.0, 0.8, 0.8, 0.8)


def build_distance_maneuvers(
    reference: torch.Tensor,
    *,
    max_lateral_offset_m: float,
    max_curvature: float = 0.2,
    max_turn_angle_rad: float = math.pi / 6,
) -> torch.Tensor:
    """Return ``[B,6,H,3]`` proposals from an ego-relative ``[B,H,3]`` plan.

    Coordinates are forward x, left y, heading radians. A distance scale in
    [0,1] multiplies each segment's length. A signed lateral scale in [-1,1]
    rotates successive segments progressively left/right, using each segment's
    midpoint distance. The added angle is capped by the requested lateral
    deviation, ``max_curvature * path_length``, and ``max_turn_angle_rad``.

    Rotation preserves segment length, so turning does not spend extra distance
    beyond the branch budget. At low travel, lateral movement is O(distance^2);
    zero travel cannot introduce sideways motion. Added turn angle is at most
    30 degrees by default relative to each baseline segment, not an absolute
    forward-driving guarantee when the baseline itself points backwards.

    The (distance=1, lateral=0) branch is copied exactly, including headings.
    Other branches use segment-tangent headings and retain the last heading at
    stationary waypoints. This is a final geometric transform, not a second
    diffusion sample or a vehicle-dynamics feasibility projection.
    """

    import torch

    if reference.ndim != 3 or reference.shape[-1] != 3 or reference.shape[1] < 1:
        raise ValueError("reference must have shape [B,H,3] with H >= 1.")
    if not reference.is_floating_point() or not bool(torch.isfinite(reference).all()):
        raise ValueError("reference must contain finite floating-point values.")
    for name, value in (
        ("max_lateral_offset_m", max_lateral_offset_m),
        ("max_curvature", max_curvature),
        ("max_turn_angle_rad", max_turn_angle_rad),
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and non-negative.")
    if max_turn_angle_rad >= math.pi / 2:
        raise ValueError("max_turn_angle_rad must be smaller than pi/2.")

    distances = reference.new_tensor(DISTANCE_SCALES)[None, :]
    lateral = reference.new_tensor(LATERAL_SCALES)[None, :]
    scaled_xy = reference[:, None, :, :2] * distances[..., None, None]
    origin = torch.zeros_like(scaled_xy[..., :1, :])
    segments = scaled_xy - torch.cat([origin, scaled_xy[..., :-1, :]], dim=-2)
    lengths = torch.linalg.vector_norm(segments, dim=-1)
    cumulative = lengths.cumsum(dim=-1)
    total = cumulative[..., -1]
    eps = torch.finfo(reference.dtype).eps

    # Using atan rather than a fixed offset means low-distance plans cannot
    # receive a one-metre sideways jump. The curvature cap vanishes at rest.
    desired_offset = lateral.abs() * max_lateral_offset_m
    end_angle = torch.atan2(2 * desired_offset, total)
    end_angle = torch.minimum(end_angle, max_curvature * total)
    end_angle = end_angle.clamp(max=max_turn_angle_rad) * lateral.sign()
    midpoint_fraction = (cumulative - 0.5 * lengths) / total.clamp_min(eps)[..., None]
    angle = end_angle[..., None] * midpoint_fraction
    cos, sin = angle.cos(), angle.sin()
    rotated = torch.stack(
        [segments[..., 0] * cos - segments[..., 1] * sin,
         segments[..., 0] * sin + segments[..., 1] * cos],
        dim=-1,
    )
    turned_xy = rotated.cumsum(dim=-2)
    # Straight branches should be the direct coordinate scaling, without an
    # unnecessary subtraction/cumulative-sum round trip.
    xy = torch.where((lateral == 0)[..., None, None], scaled_xy, turned_xy)

    # Derive headings from the actual returned positions. A zero-length segment
    # carries forward the preceding heading, starting from ego heading zero.
    actual_delta = xy - torch.cat([origin, xy[..., :-1, :]], dim=-2)
    moving = torch.linalg.vector_norm(actual_delta, dim=-1) > eps
    tangent = torch.atan2(actual_delta[..., 1], actual_delta[..., 0])
    previous = torch.zeros_like(tangent[..., 0])
    headings = []
    for index in range(reference.shape[1]):
        previous = torch.where(moving[..., index], tangent[..., index], previous)
        headings.append(previous)
    candidates = torch.cat([xy, torch.stack(headings, dim=-1)[..., None]], dim=-1)
    baseline = (distances == 1) & (lateral == 0)
    return torch.where(baseline[..., None, None], reference[:, None], candidates)
