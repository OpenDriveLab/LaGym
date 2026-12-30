"""PDM-aligned scoring for LaGym trajectory candidates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.state_representation import StateSE2, TimePoint
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.common.geometry.convert import relative_to_absolute_poses
from nuplan.planning.simulation.planner.ml_planner.transform_utils import (
    _get_fixed_timesteps,
    _se2_vel_acc_to_ego_state,
)
from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
    InterpolatedTrajectory,
)
from nuplan.planning.simulation.trajectory.trajectory_sampling import (
    TrajectorySampling,
)

from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_comfort_metrics import (
    ego_is_comfortable,
)
from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import (
    PDMSimulator,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_array_representation import (
    ego_states_to_state_array,
    state_array_to_coords_array,
)
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import (
    BBCoordsIndex,
    StateIndex,
)

from navsim.agents.lagym.planning.rollout.objective import (
    PDMRewardSelectorOutput,
    PDMSearchObjective,
    RewardRouting,
)


@dataclass(frozen=True)
class PDMCandidateProjection:
    """Dynamics-aligned candidate data produced by the PDM simulator."""

    executed_trajectories: torch.Tensor
    executed_actions: torch.Tensor
    raw_progress: torch.Tensor
    comfort_scores: torch.Tensor


class PDMRewardSelector:
    """Approximate NAVSIM v1 PDM aggregation during online search.

    NC, DAC, and TTC are supplied by the learned reward model. Candidate
    trajectories are simulated at 10 Hz before comfort and progress are
    computed. Exact PDM progress needs the metric-cache centerline and PDM
    proposal, which are unavailable to an agent, so the B0 candidate at
    ``[0, 0]`` is used as the fixed progress reference. A target scale above
    one requires candidates to safely exceed that reference for full credit.
    """

    def __init__(
        self,
        trajectory_sampling: TrajectorySampling,
        *,
        progress_weight: float = 5.0,
        ttc_weight: float = 5.0,
        comfort_weight: float = 2.0,
        progress_distance_threshold: float = 5.0,
        progress_target_scale: float = 1.0,
        simulation_interval: float = 0.1,
    ) -> None:
        if trajectory_sampling.num_poses <= 0:
            raise ValueError("Trajectory sampling must contain future poses.")
        if simulation_interval <= 0:
            raise ValueError("Simulation interval must be positive.")
        self.objective = PDMSearchObjective(
            progress_weight=progress_weight,
            ttc_weight=ttc_weight,
            comfort_weight=comfort_weight,
            progress_distance_threshold=progress_distance_threshold,
            progress_target_scale=progress_target_scale,
        )

        self._trajectory_sampling = trajectory_sampling
        self._simulation_sampling = TrajectorySampling(
            time_horizon=float(trajectory_sampling.time_horizon),
            interval_length=float(simulation_interval),
        )
        sample_stride = (
            float(trajectory_sampling.interval_length)
            / float(simulation_interval)
        )
        if not np.isclose(sample_stride, round(sample_stride)):
            raise ValueError(
                "Trajectory interval must be an integer multiple of the "
                "simulation interval."
            )
        self._action_sample_stride = int(round(sample_stride))
        self._simulator = PDMSimulator(self._simulation_sampling)
        self._vehicle_parameters = get_pacifica_parameters()

    @torch.no_grad()
    def project_candidates(
        self,
        trajectories: torch.Tensor,
        ego_status: torch.Tensor,
    ) -> PDMCandidateProjection:
        """Simulate candidates and sample their executed 0.5-second actions."""

        if trajectories.ndim != 5 or trajectories.shape[-1] != 3:
            raise ValueError(
                "Candidate trajectories must have shape [B,K1,K2,H,3], got "
                f"{tuple(trajectories.shape)}."
            )
        if trajectories.shape[-2] != self._trajectory_sampling.num_poses:
            raise ValueError(
                f"Expected {self._trajectory_sampling.num_poses} poses, got "
                f"{trajectories.shape[-2]}."
            )
        if ego_status.ndim != 3 or ego_status.shape[0] != trajectories.shape[0]:
            raise ValueError(
                "Ego status must have shape [B,T,D] with the candidate batch."
            )

        batch, first_count, second_count = trajectories.shape[:3]
        flat_count = first_count * second_count
        trajectory_batches = []
        action_batches = []
        progress_batches = []
        comfort_batches = []

        for batch_index in range(batch):
            initial_state = self._initial_ego_state(ego_status[batch_index, -1])
            candidate_poses = (
                trajectories[batch_index]
                .reshape(flat_count, trajectories.shape[-2], 3)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64, copy=False)
            )
            target_states = np.stack(
                [
                    self._trajectory_as_state_array(poses, initial_state)
                    for poses in candidate_poses
                ],
                axis=0,
            )
            simulated_states = self._simulator.simulate_proposals(
                target_states,
                initial_state,
            )
            executed_trajectories, executed_actions = (
                self._sample_executed_trajectory(simulated_states)
            )
            time_steps = np.arange(
                self._simulation_sampling.num_poses + 1,
                dtype=np.float64,
            ) * self._simulation_sampling.interval_length
            comfortable = ego_is_comfortable(
                simulated_states,
                time_steps,
                self._vehicle_parameters,
            ).all(axis=-1)

            centers = state_array_to_coords_array(
                simulated_states,
                self._vehicle_parameters,
            )[..., BBCoordsIndex.CENTER, :]
            displacement = np.diff(centers, axis=1)
            heading = simulated_states[:, :-1, StateIndex.HEADING]
            signed_forward = (
                displacement[..., 0] * np.cos(heading)
                + displacement[..., 1] * np.sin(heading)
            )
            raw_progress = np.clip(signed_forward.sum(axis=-1), 0.0, None)

            candidate_shape = (first_count, second_count)
            trajectory_batches.append(
                executed_trajectories.reshape(
                    *candidate_shape,
                    self._trajectory_sampling.num_poses,
                    3,
                )
            )
            action_batches.append(
                executed_actions.reshape(
                    *candidate_shape,
                    self._trajectory_sampling.num_poses,
                    3,
                )
            )
            progress_batches.append(raw_progress.reshape(candidate_shape))
            comfort_batches.append(comfortable.reshape(candidate_shape))

        device = trajectories.device
        dtype = trajectories.dtype

        def as_tensor(
            values: list[np.ndarray],
            *,
            output_dtype: torch.dtype = dtype,
        ) -> torch.Tensor:
            return torch.as_tensor(
                np.stack(values),
                device=device,
                dtype=output_dtype,
            )

        return PDMCandidateProjection(
            executed_trajectories=as_tensor(trajectory_batches),
            executed_actions=as_tensor(action_batches),
            raw_progress=as_tensor(
                progress_batches,
                output_dtype=torch.float32,
            ),
            comfort_scores=as_tensor(
                comfort_batches,
                output_dtype=torch.float32,
            ),
        )

    @torch.no_grad()
    def score(
        self,
        projection: PDMCandidateProjection,
        trajectory_components: torch.Tensor,
        *,
        routing: RewardRouting = "soft",
        threshold: float = 0.5,
        reference_safe_progress: Optional[torch.Tensor] = None,
        reference_raw_progress: Optional[torch.Tensor] = None,
    ) -> PDMRewardSelectorOutput:
        """Apply the search proxy objective to already projected candidates."""

        return self.objective.score(
            projection.raw_progress,
            projection.comfort_scores,
            trajectory_components,
            routing=routing,
            threshold=threshold,
            reference_safe_progress=reference_safe_progress,
            reference_raw_progress=reference_raw_progress,
        )

    def _sample_executed_trajectory(
        self,
        simulated_states: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Downsample 10 Hz executed states into 0.5-second local actions."""

        sample_indices = (
            np.arange(self._trajectory_sampling.num_poses + 1)
            * self._action_sample_stride
        )
        if sample_indices[-1] != self._simulation_sampling.num_poses:
            raise ValueError(
                "Planner and simulator horizons do not end at the same time."
            )
        poses = simulated_states[:, sample_indices, StateIndex.STATE_SE2]
        origin = poses[:, :1]
        origin_delta = poses[:, 1:, :2] - origin[..., :2]
        origin_heading = origin[..., 2]
        cos_origin = np.cos(origin_heading)
        sin_origin = np.sin(origin_heading)
        executed_trajectories = np.concatenate(
            [
                np.stack(
                    [
                        cos_origin * origin_delta[..., 0]
                        + sin_origin * origin_delta[..., 1],
                        -sin_origin * origin_delta[..., 0]
                        + cos_origin * origin_delta[..., 1],
                    ],
                    axis=-1,
                ),
                self._wrap_angle(poses[:, 1:, 2] - origin_heading)[..., None],
            ],
            axis=-1,
        )

        previous = poses[:, :-1]
        following = poses[:, 1:]
        delta = following[..., :2] - previous[..., :2]
        heading = previous[..., 2]
        cos_heading = np.cos(heading)
        sin_heading = np.sin(heading)
        executed_actions = np.stack(
            [
                cos_heading * delta[..., 0] + sin_heading * delta[..., 1],
                -sin_heading * delta[..., 0] + cos_heading * delta[..., 1],
                self._wrap_angle(following[..., 2] - heading),
            ],
            axis=-1,
        )
        return executed_trajectories, executed_actions

    @staticmethod
    def _wrap_angle(value: np.ndarray) -> np.ndarray:
        return np.arctan2(np.sin(value), np.cos(value))


    def _initial_ego_state(self, status: torch.Tensor) -> EgoState:
        if status.numel() < 4:
            raise ValueError("Ego status must contain velocity and acceleration.")
        values = status.detach().cpu().double().numpy()
        return _se2_vel_acc_to_ego_state(
            StateSE2(0.0, 0.0, 0.0),
            values[:2],
            values[2:4],
            0.0,
            self._vehicle_parameters,
        )

    def _trajectory_as_state_array(
        self,
        poses: np.ndarray,
        initial_state: EgoState,
    ) -> np.ndarray:
        timesteps = _get_fixed_timesteps(
            initial_state,
            self._trajectory_sampling.time_horizon,
            self._trajectory_sampling.interval_length,
        )
        relative_states = [StateSE2.deserialize(pose) for pose in poses]
        absolute_states = relative_to_absolute_poses(
            initial_state.rear_axle,
            relative_states,
        )
        future_states = [
            _se2_vel_acc_to_ego_state(
                state,
                [0.0, 0.0],
                [0.0, 0.0],
                timestep,
                self._vehicle_parameters,
            )
            for state, timestep in zip(absolute_states, timesteps)
        ]
        trajectory = InterpolatedTrajectory([initial_state, *future_states])

        sample_times = np.arange(
            self._simulation_sampling.num_poses + 1,
            dtype=np.float64,
        ) * self._simulation_sampling.interval_length
        sample_times += initial_state.time_point.time_s
        time_points = [
            TimePoint(int(time_s * 1e6))
            for time_s in np.clip(
                sample_times,
                trajectory.start_time.time_s,
                trajectory.end_time.time_s,
            )
        ]
        return ego_states_to_state_array(
            trajectory.get_state_at_times(time_points)
        )
