"""Select a learned continuation while keeping the short-horizon decision fixed."""

from dataclasses import dataclass
import math

import torch


def reference_trajectory_comfort(trajectories: torch.Tensor, interval_length: float = 0.5) -> torch.Tensor:
    """HUGSIM's reference-path comfort, independent of pose origin/rotation.

    The bridge constructs chord headings, drops the final submitted point,
    and the scorer prepends the current ego pose.
    Scoring these headings is essential: HUGSIM does not consume model yaw.
    This is a candidate-selection term; simulator scoring remains unchanged.
    """

    if trajectories.shape[-1] != 3 or trajectories.shape[-2] < 2:
        raise ValueError("Expected trajectories [...,H>=2,3].")
    if not math.isfinite(interval_length) or interval_length <= 0:
        raise ValueError("Reference sampling interval must be finite and positive.")
    if trajectories.shape[-2] < 4:
        return trajectories.new_ones(trajectories.shape[:-2])
    xy = trajectories[..., :2]
    chords = xy[..., 1:, :] - xy[..., :-1, :]
    heading = torch.cat([
        torch.zeros_like(chords[..., :1, 0]), torch.atan2(chords[..., 1], chords[..., 0]),
    ], dim=-1)
    heading = torch.where(
        (torch.linalg.vector_norm(xy[..., -2, :], dim=-1) < 1)[..., None],
        torch.zeros_like(heading), heading,
    )
    evaluated_xy = torch.cat([torch.zeros_like(xy[..., :1, :]), xy[..., :-1, :]], dim=-2)
    speed = torch.linalg.vector_norm(evaluated_xy.diff(dim=-2), dim=-1) / interval_length
    acceleration = speed.diff(dim=-1) / interval_length
    jerk = acceleration.diff(dim=-1) / interval_length
    angle = heading.diff(dim=-1)
    yaw_rate = torch.atan2(angle.sin(), angle.cos()) / interval_length
    yaw_acceleration = yaw_rate.diff(dim=-1) / interval_length
    comfortable = (
        (acceleration <= 2.40).all(dim=-1)
        & (acceleration >= -4.05).all(dim=-1)
        & (jerk.abs() <= 8.37).all(dim=-1)
        & (yaw_rate.abs() <= 0.95).all(dim=-1)
        & (yaw_acceleration.abs() <= 1.93).all(dim=-1)
    )
    return comfortable.to(trajectories.dtype)


@dataclass(frozen=True)
class ContinuationSelection:
    indices: torch.Tensor
    position_error_m: torch.Tensor
    speed_error_mps: torch.Tensor
    heading_error_rad: torch.Tensor
    prefix_cost: torch.Tensor
    safe: torch.Tensor
    prefix_valid: torch.Tensor
    eligible: torch.Tensor
    near_best: torch.Tensor
    # 0: all constraints; 1: relax PDM prefix; 2: no safe tail.
    fallback: torch.Tensor


def select_continuation(
    scores: torch.Tensor,
    safety_components: torch.Tensor,
    executed: torch.Tensor,
    reference_executed: torch.Tensor,
    *,
    interval_length: float,
    safety_threshold: float,
    score_tolerance: float,
    max_position_error_m: float,
    max_speed_error_mps: float,
    max_heading_error_rad: float,
) -> ContinuationSelection:
    """Select a safe continuation within the projected-prefix tolerances.

    ``executed`` is [B,K,H,3], ``reference_executed`` is the *old 2 s*
    projection [B,H1,3]. PDM is an execution proxy, not HUGSIM's iLQR.
    Scores must be computed with EP weight zero. EP never enters tie breaking.
    An empty feasible set is explicitly reported rather than called safe.
    """

    if scores.ndim != 2 or safety_components.shape != (*scores.shape, 3):
        raise ValueError("Expected scores [B,K] and NC/DAC/TTC [B,K,3].")
    if executed.ndim != 4 or executed.shape[:2] != scores.shape or executed.shape[-1] != 3:
        raise ValueError("Expected executed candidates [B,K,H,3].")
    if reference_executed.ndim != 3 or reference_executed.shape[0] != scores.shape[0] or reference_executed.shape[-1] != 3:
        raise ValueError("Expected reference execution [B,H1,3].")
    horizon = reference_executed.shape[1]
    if horizon < 1 or executed.shape[-2] < horizon:
        raise ValueError("Candidate execution is shorter than the reference prefix.")
    if any(not math.isfinite(value) or value <= 0 for value in (
        interval_length, max_position_error_m, max_speed_error_mps, max_heading_error_rad,
    )):
        raise ValueError("Sampling interval and prefix tolerances must be positive.")
    if not 0 <= safety_threshold <= 1 or not 0 <= score_tolerance <= 1:
        raise ValueError("Safety threshold and score tolerance must be in [0,1].")
    for value in (scores, safety_components, executed, reference_executed):
        if not bool(torch.isfinite(value).all()):
            raise ValueError("Continuation selection requires finite values.")

    prefix = executed[..., :horizon, :]
    reference = reference_executed[:, None]
    position_error = torch.linalg.vector_norm(prefix[..., :2] - reference[..., :2], dim=-1).amax(dim=-1)
    heading_delta = prefix[..., 2] - reference[..., 2]
    heading_error = torch.atan2(heading_delta.sin(), heading_delta.cos()).abs().amax(dim=-1)

    def speeds(poses: torch.Tensor) -> torch.Tensor:
        xy = poses[..., :2]
        origin = torch.zeros_like(xy[..., :1, :])
        delta = xy - torch.cat([origin, xy[..., :-1, :]], dim=-2)
        return torch.linalg.vector_norm(delta, dim=-1) / interval_length

    speed_error = (speeds(prefix) - speeds(reference)).abs().amax(dim=-1)
    prefix_cost = (
        position_error / max_position_error_m
        + speed_error / max_speed_error_mps
        + heading_error / max_heading_error_rad
    )
    prefix_valid = (
        (position_error <= max_position_error_m)
        & (speed_error <= max_speed_error_mps)
        & (heading_error <= max_heading_error_rad)
    )
    safe = (safety_components >= safety_threshold).all(dim=-1)
    feasible = safe & prefix_valid
    have_feasible = feasible.any(dim=-1, keepdim=True)
    have_safe = safe.any(dim=-1, keepdim=True)
    fallback = torch.where(have_feasible, 0, torch.where(have_safe, 1, 2))
    eligible = torch.where(have_feasible, feasible, torch.where(have_safe, safe, torch.ones_like(safe)))
    best_score = scores.masked_fill(~eligible, -torch.inf).amax(dim=-1, keepdim=True)
    near_best = eligible & (scores >= best_score - score_tolerance)
    # argmin is stable by candidate index: B0 then increasing guidance strength.
    indices = prefix_cost.masked_fill(~near_best, torch.inf).argmin(dim=-1)
    fallback = fallback.squeeze(-1)
    return ContinuationSelection(
        indices, position_error, speed_error, heading_error, prefix_cost,
        safe, prefix_valid, eligible, near_best, fallback,
    )
