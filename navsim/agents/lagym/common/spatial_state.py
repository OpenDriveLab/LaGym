"""Spatial-state contracts shared by LaGym model consumers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


@dataclass(frozen=True)
class SpatialStateSpec:
    """Shape, coordinate range, and identity of a backend-owned spatial grid."""

    name: str
    height: int
    width: int
    dim: int
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Spatial-state name must not be empty.")
        if self.height <= 0 or self.width <= 0 or self.dim <= 0:
            raise ValueError(
                "Spatial-state height, width, and dim must be positive."
            )
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("Spatial-state coordinate ranges must be ordered.")

    def reward_metadata(self) -> Dict[str, object]:
        """Return the representation fields stored with reward checkpoints."""

        return {
            "name": self.name,
            "height": self.height,
            "width": self.width,
            "dim": self.dim,
        }


@dataclass(frozen=True)
class SpatialStateCalibration:
    """Camera calibration needed to derive an ego-centric spatial state."""

    camera_intrinsics: torch.Tensor
    camera_to_ego: torch.Tensor

    def __post_init__(self) -> None:
        if self.camera_intrinsics.ndim not in (4, 5):
            raise ValueError(
                "camera_intrinsics must have shape [B,C,3,3] or "
                f"[B,T,C,3,3], got {tuple(self.camera_intrinsics.shape)}."
            )
        if self.camera_to_ego.ndim != self.camera_intrinsics.ndim:
            raise ValueError(
                "camera_intrinsics and camera_to_ego must have the same rank."
            )
        if self.camera_intrinsics.shape[:-2] != self.camera_to_ego.shape[:-2]:
            raise ValueError(
                "camera_intrinsics and camera_to_ego must share batch, time, "
                "and camera dimensions."
            )
        if tuple(self.camera_intrinsics.shape[-2:]) != (3, 3):
            raise ValueError("Camera intrinsics must end in shape [3,3].")
        if tuple(self.camera_to_ego.shape[-2:]) != (4, 4):
            raise ValueError("Camera-to-ego transforms must end in shape [4,4].")

    @property
    def is_temporal(self) -> bool:
        return self.camera_intrinsics.ndim == 5

    def latest(self) -> "SpatialStateCalibration":
        if not self.is_temporal:
            return self
        return SpatialStateCalibration(
            camera_intrinsics=self.camera_intrinsics[:, -1],
            camera_to_ego=self.camera_to_ego[:, -1],
        )

    def repeat_interleave(self, repeats: int) -> "SpatialStateCalibration":
        if repeats <= 0:
            raise ValueError("repeats must be positive.")
        return SpatialStateCalibration(
            camera_intrinsics=self.camera_intrinsics.repeat_interleave(
                repeats,
                dim=0,
            ),
            camera_to_ego=self.camera_to_ego.repeat_interleave(
                repeats,
                dim=0,
            ),
        )


__all__ = ["SpatialStateCalibration", "SpatialStateSpec"]
