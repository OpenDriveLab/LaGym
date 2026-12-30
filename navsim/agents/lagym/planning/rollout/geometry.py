"""Differentiable trajectory and ego-status geometry for LaGym planning."""

from __future__ import annotations

import torch


def _rotate_to_local(
    vectors: torch.Tensor,
    headings: torch.Tensor,
) -> torch.Tensor:
    """Rotate planning-frame vectors into each pose's local frame."""

    cos_heading = torch.cos(headings)
    sin_heading = torch.sin(headings)
    return torch.stack(
        [
            cos_heading * vectors[..., 0]
            + sin_heading * vectors[..., 1],
            -sin_heading * vectors[..., 0]
            + cos_heading * vectors[..., 1],
        ],
        dim=-1,
    )


def trajectory_to_local_actions(
    local_trajectory: torch.Tensor,
) -> torch.Tensor:
    """Convert ego-relative poses into step-relative world-model actions."""

    if local_trajectory.ndim != 3 or local_trajectory.shape[-1] != 3:
        raise ValueError(
            "Expected local trajectory [B,H,3], got "
            f"{tuple(local_trajectory.shape)}."
        )
    if local_trajectory.shape[1] == 0:
        return local_trajectory
    first_action = local_trajectory[:, :1]
    if local_trajectory.shape[1] == 1:
        return first_action

    previous = local_trajectory[:, :-1]
    following = local_trajectory[:, 1:]
    local_delta = _rotate_to_local(
        following[..., :2] - previous[..., :2],
        previous[..., 2],
    )
    delta_heading = following[..., 2] - previous[..., 2]
    delta_heading = torch.atan2(
        torch.sin(delta_heading),
        torch.cos(delta_heading),
    )
    actions = torch.cat([local_delta, delta_heading[..., None]], dim=-1)
    return torch.cat([first_action, actions], dim=1)


def future_ego_status(
    ego_status: torch.Tensor,
    local_trajectory: torch.Tensor,
    *,
    interval_length: float,
) -> torch.Tensor:
    """Derive future velocity/acceleration while preserving driving command.

    Ego status is laid out as ``[vx, vy, ax, ay, driving_command...]``.
    Kinematics are estimated with backward finite differences at the planner's
    trajectory interval and expressed in each future ego pose's local frame.
    """

    if ego_status.ndim != 3 or ego_status.shape[-1] < 4:
        raise ValueError(
            "Expected ego status [B,T,D] with D >= 4, got "
            f"{tuple(ego_status.shape)}."
        )
    if local_trajectory.ndim != 3 or local_trajectory.shape[-1] != 3:
        raise ValueError(
            "Expected local trajectory [B,H,3], got "
            f"{tuple(local_trajectory.shape)}."
        )
    if ego_status.shape[0] != local_trajectory.shape[0]:
        raise ValueError(
            "Ego-status and trajectory batch sizes differ: "
            f"{ego_status.shape[0]} and {local_trajectory.shape[0]}."
        )
    if interval_length <= 0:
        raise ValueError("interval_length must be positive.")

    batch, horizon, _ = local_trajectory.shape
    if horizon == 0:
        return ego_status.new_empty(batch, 0, ego_status.shape[-1])

    origin_xy = local_trajectory.new_zeros(batch, 1, 2)
    previous_xy = torch.cat(
        [origin_xy, local_trajectory[:, :-1, :2]],
        dim=1,
    )
    velocity_in_planning_frame = (
        local_trajectory[..., :2] - previous_xy
    ) / float(interval_length)

    current_velocity = ego_status[:, -1:, :2].to(
        dtype=local_trajectory.dtype
    )
    previous_velocity = torch.cat(
        [current_velocity, velocity_in_planning_frame[:, :-1]],
        dim=1,
    )
    acceleration_in_planning_frame = (
        velocity_in_planning_frame - previous_velocity
    ) / float(interval_length)

    headings = local_trajectory[..., 2]
    local_velocity = _rotate_to_local(
        velocity_in_planning_frame,
        headings,
    )
    local_acceleration = _rotate_to_local(
        acceleration_in_planning_frame,
        headings,
    )
    driving_command = ego_status[:, -1:, 4:].expand(-1, horizon, -1)
    return torch.cat(
        [local_velocity, local_acceleration, driving_command],
        dim=-1,
    ).to(dtype=ego_status.dtype)


def transform_local_trajectory(
    origin: torch.Tensor,
    local_trajectory: torch.Tensor,
) -> torch.Tensor:
    """Transform a trajectory from an origin-local frame to its parent frame."""

    heading = origin[:, 2]
    cos_heading = torch.cos(heading).unsqueeze(-1)
    sin_heading = torch.sin(heading).unsqueeze(-1)
    x_value = (
        origin[:, None, 0]
        + cos_heading * local_trajectory[..., 0]
        - sin_heading * local_trajectory[..., 1]
    )
    y_value = (
        origin[:, None, 1]
        + sin_heading * local_trajectory[..., 0]
        + cos_heading * local_trajectory[..., 1]
    )
    output_heading = origin[:, None, 2] + local_trajectory[..., 2]
    output_heading = torch.atan2(
        torch.sin(output_heading),
        torch.cos(output_heading),
    )
    return torch.stack([x_value, y_value, output_heading], dim=-1)


def trajectory_to_local_frame(
    origin: torch.Tensor,
    trajectory: torch.Tensor,
) -> torch.Tensor:
    """Transform a parent-frame trajectory into an origin-local frame."""

    delta = trajectory[..., :2] - origin[:, None, :2]
    local_xy = _rotate_to_local(delta, origin[:, None, 2])
    local_heading = trajectory[..., 2] - origin[:, None, 2]
    local_heading = torch.atan2(
        torch.sin(local_heading),
        torch.cos(local_heading),
    )
    return torch.cat([local_xy, local_heading[..., None]], dim=-1)


def sanitize_trajectory(trajectory: torch.Tensor) -> torch.Tensor:
    """Replace non-finite values and wrap trajectory headings."""

    trajectory = torch.nan_to_num(
        trajectory,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    heading = torch.atan2(
        torch.sin(trajectory[..., 2:3]),
        torch.cos(trajectory[..., 2:3]),
    )
    return torch.cat([trajectory[..., :2], heading], dim=-1)


__all__ = [
    "future_ego_status",
    "sanitize_trajectory",
    "trajectory_to_local_actions",
    "trajectory_to_local_frame",
    "transform_local_trajectory",
]
