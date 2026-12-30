"""PDM-aligned reward targets for recorded NAVSIM scene rollouts."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import (
    StateSE2,
    StateVector2D,
    TimePoint,
)
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import AGENT_TYPES
from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
from nuplan.planning.simulation.observation.observation_type import (
    DetectionsTracks,
)
from nuplan.planning.simulation.trajectory.interpolated_trajectory import (
    InterpolatedTrajectory,
)
from nuplan.planning.simulation.trajectory.trajectory_sampling import (
    TrajectorySampling,
)

from navsim.agents.lagym.lagym_config import LaGymSystemConfig
from navsim.common.dataclasses import (
    NAVSIM_INTERVAL_LENGTH,
    Annotations,
    Frame,
    Scene,
)
from navsim.evaluate.pdm_score import get_trajectory_as_array
from navsim.planning.metric_caching.metric_caching_utils import StateInterpolator
from navsim.planning.scenario_builder.navsim_scenario_utils import (
    annotations_to_detection_tracks,
    ego_status_to_ego_state,
    tracked_object_types,
)
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation import (
    PDMObservation,
)
from navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map import (
    PDMDrivableMap,
)
from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import (
    PDMScorer,
    PDMScorerConfig,
)
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractTargetBuilder,
)

EPDM_INTERVAL_LENGTH = 0.1
EPDM_SAMPLES_PER_REWARD_STEP = int(
    round(NAVSIM_INTERVAL_LENGTH / EPDM_INTERVAL_LENGTH)
)
EPDM_MAP_RADIUS = 100.0
REWARD_LABEL_VERSION = "epdm_recorded_ego_10hz_v2"


class WorldModelRewardTargetBuilder(AbstractTargetBuilder):
    """Build NC, DAC, and TTC labels from the recorded scene rollout."""

    def __init__(self, config: LaGymSystemConfig) -> None:
        self._config = config

    def get_unique_name(self) -> str:
        return "lagym_reward_target"

    def compute_targets(self, scene: Scene) -> Dict[str, torch.Tensor]:
        return compute_reward_targets(scene, self._config)


def _filter_supported_annotations(annotations: Annotations) -> Annotations:
    """Drop annotation classes that NAVSIM cannot convert to tracked objects."""

    supported_indices = [
        index
        for index, name in enumerate(annotations.names)
        if name in tracked_object_types
    ]
    if len(supported_indices) == len(annotations.names):
        return annotations
    return Annotations(
        boxes=np.asarray(annotations.boxes)[supported_indices],
        names=[annotations.names[index] for index in supported_indices],
        velocity_3d=np.asarray(annotations.velocity_3d)[supported_indices],
        instance_tokens=[
            annotations.instance_tokens[index] for index in supported_indices
        ],
        track_tokens=[
            annotations.track_tokens[index] for index in supported_indices
        ],
    )


def _recorded_detection_tracks(frame: Frame) -> DetectionsTracks:
    ego_state = ego_status_to_ego_state(
        frame.ego_status,
        get_pacifica_parameters(),
        TimePoint(int(frame.timestamp)),
    )
    return annotations_to_detection_tracks(
        _filter_supported_annotations(frame.annotations),
        ego_state,
    )


def _interpolate_recorded_ego_states(
    frames: Sequence[Frame],
    proposal_sampling: TrajectorySampling,
) -> np.ndarray:
    """Interpolate recorded ego states without resimulating them."""

    expected_frames = (
        proposal_sampling.num_poses // EPDM_SAMPLES_PER_REWARD_STEP + 1
    )
    if len(frames) != expected_frames:
        raise ValueError(
            f"Recorded ego trajectory has {len(frames)} frames, expected "
            f"{expected_frames}."
        )

    initial_time_us = int(frames[0].timestamp)
    vehicle_parameters = get_pacifica_parameters()
    recorded_states = [
        ego_status_to_ego_state(
            frame.ego_status,
            vehicle_parameters,
            TimePoint(
                initial_time_us
                + int(round(frame_index * NAVSIM_INTERVAL_LENGTH * 1e6))
            ),
        )
        for frame_index, frame in enumerate(frames)
    ]
    recorded_trajectory = InterpolatedTrajectory(recorded_states)
    return get_trajectory_as_array(
        recorded_trajectory,
        proposal_sampling,
        recorded_states[0].time_point,
    )


def _interpolate_recorded_detections(
    frames: Sequence[Frame],
    proposal_sampling: TrajectorySampling,
) -> List[DetectionsTracks]:
    """Interpolate serialized actor states from 2Hz to 10Hz."""

    state_by_token: Dict[str, List[np.ndarray]] = {}
    object_by_token: Dict[str, Any] = {}
    frame_times = (
        np.arange(len(frames), dtype=np.float64) * NAVSIM_INTERVAL_LENGTH
    )
    for relative_time, frame in zip(frame_times, frames):
        detections = _recorded_detection_tracks(frame)
        for tracked_object in detections.tracked_objects:
            state = np.zeros(6, dtype=np.float64)
            state[:4] = (
                relative_time,
                tracked_object.center.x,
                tracked_object.center.y,
                tracked_object.center.heading,
            )
            if tracked_object.tracked_object_type in AGENT_TYPES:
                state[4:] = (
                    tracked_object.velocity.x,
                    tracked_object.velocity.y,
                )
            state_by_token.setdefault(tracked_object.track_token, []).append(
                state
            )
            object_by_token.setdefault(
                tracked_object.track_token, tracked_object
            )

    interpolators = {
        token: StateInterpolator(np.asarray(states, dtype=np.float64))
        for token, states in state_by_token.items()
        if len(states) > 1
    }
    interpolated_tracks: List[DetectionsTracks] = []
    sample_times = (
        np.arange(proposal_sampling.num_poses + 1, dtype=np.float64)
        * proposal_sampling.interval_length
    )
    for relative_time in sample_times:
        tracks = []
        for token, states in state_by_token.items():
            original = object_by_token[token]
            if len(states) == 1:
                tracks.append(original)
                continue

            interpolated_state = interpolators[token].interpolate(
                float(relative_time)
            )
            if interpolated_state is None:
                continue
            oriented_box = OrientedBox(
                StateSE2(*interpolated_state[:3]),
                original.box.length,
                original.box.width,
                original.box.height,
            )
            if original.tracked_object_type in AGENT_TYPES:
                tracks.append(
                    Agent(
                        tracked_object_type=original.tracked_object_type,
                        oriented_box=oriented_box,
                        velocity=StateVector2D(*interpolated_state[3:]),
                        metadata=original.metadata,
                    )
                )
            else:
                tracks.append(
                    StaticObject(
                        tracked_object_type=original.tracked_object_type,
                        oriented_box=oriented_box,
                        metadata=original.metadata,
                    )
                )
        interpolated_tracks.append(DetectionsTracks(TrackedObjects(tracks)))
    return interpolated_tracks


def _remove_initially_overlapping_tracks(
    detection_tracks: Sequence[DetectionsTracks],
    initial_ego_state: EgoState,
) -> List[DetectionsTracks]:
    """Match log-replay evaluation by ignoring tracks overlapping ego at t=0."""

    if not detection_tracks:
        return []
    ego_geometry = initial_ego_state.car_footprint.oriented_box.geometry
    overlapping_tokens = {
        tracked_object.track_token
        for tracked_object in detection_tracks[0].tracked_objects
        if tracked_object.box.geometry.intersects(ego_geometry)
    }
    if not overlapping_tokens:
        return list(detection_tracks)
    return [
        DetectionsTracks(
            TrackedObjects(
                [
                    tracked_object
                    for tracked_object in tracks.tracked_objects
                    if tracked_object.track_token not in overlapping_tokens
                ]
            )
        )
        for tracks in detection_tracks
    ]


def aggregate_epdm_reward_steps(
    component_scores: np.ndarray,
    component_valid_mask: np.ndarray,
    future_frames: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Aggregate 10Hz PDM traces into 0.5s transition labels."""

    expected_samples = future_frames * EPDM_SAMPLES_PER_REWARD_STEP + 1
    if component_scores.shape != (expected_samples, 3):
        raise ValueError(
            "PDM reward trace has shape "
            f"{component_scores.shape}, expected {(expected_samples, 3)}."
        )
    if component_valid_mask.shape != component_scores.shape:
        raise ValueError(
            "PDM reward trace and valid mask must have equal shapes."
        )

    step_targets = np.ones((future_frames, 3), dtype=np.float32)
    step_masks = np.zeros((future_frames, 3), dtype=np.float32)
    samples_per_step = EPDM_SAMPLES_PER_REWARD_STEP
    for step_index in range(future_frames):
        state_start = (
            0 if step_index == 0 else step_index * samples_per_step + 1
        )
        state_stop = (step_index + 1) * samples_per_step + 1
        for component_index in (0, 1):
            valid = component_valid_mask[
                state_start:state_stop, component_index
            ]
            if valid.any():
                values = component_scores[
                    state_start:state_stop, component_index
                ][valid]
                step_targets[step_index, component_index] = values.min()
                step_masks[step_index, component_index] = 1.0

        source_start = step_index * samples_per_step
        source_stop = (step_index + 1) * samples_per_step
        valid = component_valid_mask[source_start:source_stop, 2]
        if valid.any():
            values = component_scores[source_start:source_stop, 2][valid]
            step_targets[step_index, 2] = values.min()
            step_masks[step_index, 2] = float(valid.mean())

    for component_index in range(3):
        trace_valid = component_valid_mask[:, component_index]
        step_valid = step_masks[:, component_index] > 0
        if trace_valid.any() and step_valid.any():
            np.testing.assert_allclose(
                step_targets[step_valid, component_index].min(),
                component_scores[trace_valid, component_index].min(),
            )

    return torch.from_numpy(step_targets), torch.from_numpy(step_masks)


def compute_reward_targets(
    scene: Scene,
    config: LaGymSystemConfig,
) -> Dict[str, torch.Tensor]:
    """Compute NC, DAC, and TTC labels along a recorded scene rollout."""

    future_frames = int(scene.scene_metadata.num_future_frames)
    if future_frames <= 0:
        raise ValueError("Reward caching requires at least one future frame.")
    if not np.isclose(
        EPDM_SAMPLES_PER_REWARD_STEP * EPDM_INTERVAL_LENGTH,
        NAVSIM_INTERVAL_LENGTH,
    ):
        raise ValueError("NAVSIM reward steps must be divisible into 0.1s samples.")
    if scene.map_api is None:
        raise ValueError("PDM reward caching requires a map API.")

    proposal_sampling = TrajectorySampling(
        num_poses=future_frames * EPDM_SAMPLES_PER_REWARD_STEP,
        interval_length=EPDM_INTERVAL_LENGTH,
    )
    reference_index = scene.scene_metadata.num_history_frames - 1
    recorded_frames = scene.frames[
        reference_index : reference_index + future_frames + 1
    ]
    initial_ego_state = ego_status_to_ego_state(
        recorded_frames[0].ego_status,
        get_pacifica_parameters(),
        TimePoint(int(recorded_frames[0].timestamp)),
    )
    recorded_ego_states = _interpolate_recorded_ego_states(
        recorded_frames,
        proposal_sampling,
    )
    detection_tracks = _interpolate_recorded_detections(
        recorded_frames,
        proposal_sampling,
    )
    detection_tracks = _remove_initially_overlapping_tracks(
        detection_tracks,
        initial_ego_state,
    )
    observation = PDMObservation(
        proposal_sampling,
        proposal_sampling,
        map_radius=EPDM_MAP_RADIUS,
        observation_sample_res=1,
        extend_observation_for_ttc=False,
    )
    observation.update_detections_tracks(
        detection_tracks,
        traffic_light_data=[[] for _ in detection_tracks],
        route_lane_dict={},
        compute_traffic_light_data=True,
    )
    drivable_area_map = PDMDrivableMap.from_simulation(
        scene.map_api,
        initial_ego_state,
        map_radius=EPDM_MAP_RADIUS,
    )
    scorer = PDMScorer(
        proposal_sampling,
        config=PDMScorerConfig(
            stopped_speed_threshold=float(
                config.reward.ttc_stopped_speed_threshold
            ),
            future_collision_horizon_window=float(
                config.reward.ttc_horizon_seconds
            ),
        ),
    )
    component_scores, component_valid_mask = scorer.score_reward_components(
        recorded_ego_states[None],
        observation,
        drivable_area_map,
    )
    reward_target, reward_mask = aggregate_epdm_reward_steps(
        component_scores[0],
        component_valid_mask[0],
        future_frames,
    )

    violation_indices = torch.nonzero(
        ((reward_target[:, 0] < 1.0) & (reward_mask[:, 0] > 0))
        | ((reward_target[:, 1] < 1.0) & (reward_mask[:, 1] > 0)),
        as_tuple=False,
    ).flatten()
    violation_index = (
        int(violation_indices[0].item())
        if len(violation_indices) > 0
        else -1
    )
    inferred_type = 0
    if violation_index >= 0:
        inferred_type = (
            1 if reward_target[violation_index, 0] < 1.0 else 2
        )

    return {
        "lagym_reward_target": reward_target,
        "lagym_reward_mask": reward_mask,
        "lagym_nc_dac_future_index": torch.tensor(
            violation_index, dtype=torch.int64
        ),
        "lagym_nc_dac_inferred_type": torch.tensor(
            inferred_type, dtype=torch.int64
        ),
    }
