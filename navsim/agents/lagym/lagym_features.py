"""Shared NAVSIM feature and target builders for LaGym agents."""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import numpy.typing as npt
import torch
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.state_representation import StateSE2
from nuplan.common.maps.abstract_map import AbstractMap, SemanticMapLayer
from shapely import affinity

from navsim.agents.lagym.lagym_config import LaGymSystemConfig
from navsim.common.dataclasses import (
    AgentInput,
    Annotations,
    Camera,
    Cameras,
    Frame,
    Scene,
    SensorConfig,
)
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

warnings.filterwarnings(
    "ignore",
    message="invalid value encountered in cast",
    category=RuntimeWarning,
    module=r"nuplan\.common\.maps\.nuplan_map\.utils",
)


def normalize_dino_image(image: npt.NDArray[np.uint8]) -> torch.Tensor:
    tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)
    tensor = tensor.float().div_(255.0)
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def relative_action(first_pose: Sequence[float], second_pose: Sequence[float]) -> List[float]:
    first = np.asarray(first_pose, dtype=np.float64)
    second = np.asarray(second_pose, dtype=np.float64)
    delta = second[:2] - first[:2]
    cos_heading = math.cos(float(first[2]))
    sin_heading = math.sin(float(first[2]))
    return [
        float(cos_heading * delta[0] + sin_heading * delta[1]),
        float(-sin_heading * delta[0] + cos_heading * delta[1]),
        float(
            math.atan2(
                math.sin(float(second[2] - first[2])),
                math.cos(float(second[2] - first[2])),
            )
        ),
    ]


class LaGymFeatureBuilder(AbstractFeatureBuilder):
    """Camera observations and ego history aligned with the context frames."""

    def __init__(self, config: LaGymSystemConfig) -> None:
        self._config = config
        self._context_frames = int(config.data.context_frames)

    def get_unique_name(self) -> str:
        return "lagym_context_feature"

    def compute_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]:
        images = []
        intrinsics = []
        transforms = []
        for cameras in agent_input.cameras[-self._context_frames :]:
            frame_images, frame_intrinsics, frame_transforms = camera_tensors(
                cameras,
                config=self._config,
            )
            images.append(frame_images)
            intrinsics.append(frame_intrinsics)
            transforms.append(frame_transforms)
        return {
            "lagym_context_images": torch.stack(images, dim=0),
            "lagym_context_intrinsics": torch.stack(intrinsics, dim=0),
            "lagym_context_camera_to_ego": torch.stack(transforms, dim=0),
            "lagym_ego_status": _ego_status_tensor(agent_input.ego_statuses, self._context_frames),
        }


def _ego_status_tensor(ego_statuses: Sequence[Any], context_frames: int) -> torch.Tensor:
    statuses = ego_statuses[-context_frames:]
    if len(statuses) != context_frames:
        raise ValueError(
            f"Expected {context_frames} ego history frames, "
            f"got {len(statuses)}."
        )
    return torch.stack(
        [
            torch.cat(
                [
                    torch.as_tensor(
                        status.ego_velocity,
                        dtype=torch.float32,
                    ),
                    torch.as_tensor(
                        status.ego_acceleration,
                        dtype=torch.float32,
                    ),
                    torch.as_tensor(
                        status.driving_command,
                        dtype=torch.float32,
                    ),
                ],
                dim=-1,
            )
            for status in statuses
        ],
        dim=0,
    )


class WorldModelTargetBuilder(AbstractTargetBuilder):
    def __init__(self, config: LaGymSystemConfig) -> None:
        self._config = config

    def get_unique_name(self) -> str:
        return "lagym_world_model_target"

    def compute_targets(self, scene: Scene) -> Dict[str, torch.Tensor]:
        history = int(scene.scene_metadata.num_history_frames)
        available_future = max(0, len(scene.frames) - history)
        future_count = min(
            int(scene.scene_metadata.num_future_frames),
            available_future,
        )
        if future_count <= 0:
            raise ValueError(
                "LaGym world-model training requires a future scene frame."
            )
        if history < int(self._config.data.context_frames):
            raise ValueError(
                "LaGym world-model training requires at least "
                f"{self._config.data.context_frames} history frames, "
                f"got {history}."
            )
        future_frames = scene.frames[history : history + future_count]

        images = []
        bev_maps = []
        use_bev = bool(self._config.data.include_bev_targets)
        for frame in future_frames:
            frame_images, _, _ = camera_tensors(
                frame.cameras,
                config=self._config,
            )
            images.append(frame_images)
            if use_bev:
                bev_maps.append(self._compute_bev_semantic_map(scene.map_api, frame))

        context_start = history - int(self._config.data.context_frames)
        all_frames = scene.frames[context_start : history + future_count]
        actions = [
            relative_action(first.ego_status.ego_pose, second.ego_status.ego_pose)
            for first, second in zip(all_frames[:-1], all_frames[1:])
        ]
        targets = {
            "lagym_future_images": torch.stack(images, dim=0),
            "lagym_future_valid_mask": torch.ones(
                future_count,
                dtype=torch.bool,
            ),
            "lagym_actions": torch.tensor(actions, dtype=torch.float32),
        }
        if use_bev:
            targets["lagym_future_bev"] = torch.stack(bev_maps, dim=0)
        return targets

    def _compute_bev_semantic_map(
        self,
        map_api: Optional[AbstractMap],
        frame: Frame,
    ) -> torch.Tensor:
        if map_api is None:
            raise ValueError(
                "LaGym BEV supervision requires a NAVSIM map API. "
                "Use full scene pickles/logs rather than private image-only scenes."
            )
        semantic = np.zeros(
            self._config.data.bev_semantic_frame,
            dtype=np.int64,
        )
        ego_pose = StateSE2(*frame.ego_status.ego_pose)
        map_layers = []
        for entity_type, layers in self._config.data.bev_semantic_classes.values():
            if entity_type in ("polygon", "linestring"):
                map_layers.extend(layers)
        map_objects = map_api.get_proximal_map_objects(
            point=ego_pose.point,
            radius=self._config.data.bev_radius,
            layers=list(dict.fromkeys(map_layers)),
        )
        for label, (entity_type, layers) in (
            self._config.data.bev_semantic_classes.items()
        ):
            if entity_type == "polygon":
                mask = self._map_polygon_mask(
                    map_objects,
                    ego_pose,
                    list(layers),
                )
            elif entity_type == "linestring":
                mask = self._map_linestring_mask(
                    map_objects,
                    ego_pose,
                    list(layers),
                )
            else:
                mask = self._box_mask(frame.annotations, list(layers))
            semantic[mask] = int(label)
        return torch.from_numpy(semantic).long()

    def _map_polygon_mask(
        self,
        map_objects: Dict[SemanticMapLayer, List[Any]],
        ego_pose: StateSE2,
        layers: List[SemanticMapLayer],
    ) -> npt.NDArray[np.bool_]:
        mask = np.zeros(
            self._config.data.bev_semantic_frame[::-1],
            dtype=np.uint8,
        )
        for layer in layers:
            for map_object in map_objects.get(layer, []):
                polygon = geometry_local_coords(map_object.polygon, ego_pose)
                exterior = self._coords_to_pixel(
                    np.asarray(polygon.exterior.coords).reshape(-1, 1, 2)
                )
                cv2.fillPoly(mask, [exterior], color=255)
        return np.rot90(mask)[::-1] > 0

    def _map_linestring_mask(
        self,
        map_objects: Dict[SemanticMapLayer, List[Any]],
        ego_pose: StateSE2,
        layers: List[SemanticMapLayer],
    ) -> npt.NDArray[np.bool_]:
        mask = np.zeros(
            self._config.data.bev_semantic_frame[::-1],
            dtype=np.uint8,
        )
        for layer in layers:
            for map_object in map_objects.get(layer, []):
                baseline = getattr(map_object, "baseline_path", None)
                if baseline is None:
                    continue
                line = geometry_local_coords(baseline.linestring, ego_pose)
                points = self._coords_to_pixel(
                    np.asarray(line.coords).reshape(-1, 1, 2)
                )
                cv2.polylines(
                    mask,
                    [points],
                    isClosed=False,
                    color=255,
                    thickness=2,
                )
        return np.rot90(mask)[::-1] > 0

    def _box_mask(
        self,
        annotations: Optional[Annotations],
        layers: List[Any],
    ) -> npt.NDArray[np.bool_]:
        from navsim.planning.scenario_builder.navsim_scenario_utils import tracked_object_types

        mask = np.zeros(
            self._config.data.bev_semantic_frame[::-1],
            dtype=np.uint8,
        )
        if annotations is None:
            return np.rot90(mask)[::-1] > 0
        allowed = set(layers)
        for name, box in zip(annotations.names, annotations.boxes):
            object_type = tracked_object_types.get(name)
            if object_type not in allowed:
                continue
            values = np.asarray(box, dtype=np.float64)
            geometry = OrientedBox(
                StateSE2(float(values[0]), float(values[1]), float(values[-1])),
                float(values[3]),
                float(values[4]),
                float(values[5]),
            ).geometry
            exterior = self._coords_to_pixel(
                np.asarray(geometry.exterior.coords).reshape(-1, 1, 2)
            )
            cv2.fillPoly(mask, [exterior], color=255)
        return np.rot90(mask)[::-1] > 0

    def _coords_to_pixel(
        self,
        coordinates: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.int32]:
        center = np.array(
            [[0.0, self._config.data.bev_pixel_width / 2.0]]
        )
        return (
            coordinates / float(self._config.data.bev_pixel_size) + center
        ).astype(np.int32)


def camera_tensors(
    cameras: Cameras,
    *,
    config: LaGymSystemConfig,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    images = []
    intrinsics = []
    transforms = []
    target_height, target_width = config.data.image_size
    for camera_name in config.data.cameras:
        camera: Camera = getattr(cameras, camera_name)
        if camera.image is None:
            raise ValueError(f"NAVSIM scene is missing required camera {camera_name}.")
        source_height, source_width = camera.image.shape[:2]
        resized = cv2.resize(
            camera.image,
            (int(target_width), int(target_height)),
            interpolation=cv2.INTER_CUBIC,
        )
        images.append(normalize_dino_image(resized))
        if camera.intrinsics is None:
            raise ValueError(f"Camera {camera_name} has no intrinsics.")
        intrinsic = np.asarray(camera.intrinsics, dtype=np.float32).reshape(3, 3).copy()
        intrinsic[0, :] *= float(target_width) / float(source_width)
        intrinsic[1, :] *= float(target_height) / float(source_height)
        intrinsics.append(torch.from_numpy(intrinsic))
        transforms.append(
            torch.from_numpy(camera_to_ego_matrix(camera, config=config))
        )
    return (
        torch.stack(images, dim=0),
        torch.stack(intrinsics, dim=0),
        torch.stack(transforms, dim=0),
    )


def camera_to_ego_matrix(
    camera: Camera,
    *,
    config: LaGymSystemConfig,
) -> npt.NDArray[np.float32]:
    if camera.sensor2lidar_rotation is None or camera.sensor2lidar_translation is None:
        raise ValueError("Camera is missing sensor2lidar calibration.")
    camera_to_lidar = np.eye(4, dtype=np.float32)
    camera_to_lidar[:3, :3] = np.asarray(
        camera.sensor2lidar_rotation,
        dtype=np.float32,
    ).reshape(3, 3)
    camera_to_lidar[:3, 3] = np.asarray(
        camera.sensor2lidar_translation,
        dtype=np.float32,
    ).reshape(3)
    lidar_to_ego = np.eye(4, dtype=np.float32)
    lidar_to_ego[:3, 3] = np.asarray(
        config.data.lidar_to_ego_translation,
        dtype=np.float32,
    )
    return lidar_to_ego @ camera_to_lidar


def geometry_local_coords(geometry: Any, origin: StateSE2) -> Any:
    cos_heading = np.cos(origin.heading)
    sin_heading = np.sin(origin.heading)
    translated = affinity.affine_transform(
        geometry,
        [1, 0, 0, 1, -origin.x, -origin.y],
    )
    return affinity.affine_transform(
        translated,
        [cos_heading, sin_heading, -sin_heading, cos_heading, 0, 0],
    )


def build_sensor_config(
    config: LaGymSystemConfig,
    *,
    include_future: bool,
) -> SensorConfig:
    frame_count = int(config.data.context_frames)
    if include_future:
        frame_count += int(config.data.trajectory_sampling.num_poses)
    include = list(range(max(14, frame_count)))
    selected = set(config.data.cameras)
    return SensorConfig(
        cam_f0=include if "cam_f0" in selected else False,
        cam_l0=include if "cam_l0" in selected else False,
        cam_l1=include if "cam_l1" in selected else False,
        cam_l2=include if "cam_l2" in selected else False,
        cam_r0=include if "cam_r0" in selected else False,
        cam_r1=include if "cam_r1" in selected else False,
        cam_r2=include if "cam_r2" in selected else False,
        cam_b0=include if "cam_b0" in selected else False,
        lidar_pc=False,
    )
