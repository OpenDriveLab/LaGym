"""Reward-owned spatial readout for multi-camera DINO rollout features."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn

from navsim.agents.lagym.common.spatial_state import (
    SpatialStateCalibration,
    SpatialStateSpec,
)
from navsim.agents.lagym.reward.geometry import (
    DrivingEncoderConfig,
    DrivingStateBEVHead,
    GeometryAwareBEVEncoder,
)
from navsim.agents.lagym.reward.bev_attention import GeometryAwareBEVAttentionEncoder


@dataclass
class DinoRewardStateDecoderConfig:
    """Geometry and semantic-head settings for reward-side DINO decoding."""

    dino_dim: int = 768
    num_cameras: int = 3
    patch_size: int = 14
    image_size: Tuple[int, int] = (224, 448)

    state_dim: int = 256
    state_height: int = 16
    state_width: int = 32
    bev_height: int = 128
    bev_width: int = 256
    num_bev_classes: int = 7
    semantic_hidden_dim: int = 256
    bev_x_min: float = 0.0
    bev_x_max: float = 32.0
    bev_y_min: float = -32.0
    bev_y_max: float = 32.0
    depth_min: float = 1.0
    depth_max: float = 60.0
    num_depth_bins: int = 24
    geometry_refine_depth: int = 3
    # Keep the old default for existing recipes/checkpoints. Set this to
    # bev_cross_attention and state_height/width to 32/64 for the new experiment.
    geometry_encoder_type: str = "lift_splat"
    bev_attention_layers: int = 2
    bev_attention_heads: int = 8
    bev_attention_points: int = 4
    bev_attention_heights: Tuple[float, ...] = (-1.0, 0.0, 1.0, 2.0)
    bev_attention_max_offset: float = 2.0
    bev_attention_query_chunk_size: int = 128
    bev_attention_checkpoint: bool = True

    def resolved(
        self,
        *,
        dino_dim: int,
        num_cameras: int,
        image_size: Tuple[int, int],
        num_bev_classes: int,
        bev_height: int,
        bev_width: int,
        bev_x_max: float,
        bev_y_min: float,
        bev_y_max: float,
    ) -> "DinoRewardStateDecoderConfig":
        """Bind representation settings to the active data/world-model config."""

        return replace(
            self,
            dino_dim=int(dino_dim),
            num_cameras=int(num_cameras),
            image_size=tuple(int(value) for value in image_size),
            num_bev_classes=int(num_bev_classes),
            bev_height=int(bev_height),
            bev_width=int(bev_width),
            bev_x_max=float(bev_x_max),
            bev_y_min=float(bev_y_min),
            bev_y_max=float(bev_y_max),
        )

    def __post_init__(self) -> None:
        if self.dino_dim <= 0 or self.num_cameras <= 0:
            raise ValueError("DINO dimension and camera count must be positive.")
        if self.patch_size <= 0:
            raise ValueError("patch_size must be positive.")
        if len(self.image_size) != 2 or any(
            int(value) <= 0 for value in self.image_size
        ):
            raise ValueError("image_size must contain two positive values.")
        if any(int(value) % int(self.patch_size) for value in self.image_size):
            raise ValueError(
                f"image_size={self.image_size} must be divisible by "
                f"patch_size={self.patch_size}."
            )
        if self.state_dim <= 0 or self.state_height <= 0 or self.state_width <= 0:
            raise ValueError("Reward spatial-state dimensions must be positive.")
        if self.num_bev_classes <= 1:
            raise ValueError("num_bev_classes must be greater than one.")
        if self.semantic_hidden_dim <= 0 or self.semantic_hidden_dim % 8:
            raise ValueError(
                "semantic_hidden_dim must be positive and divisible by 8."
            )
        if not self.bev_x_min < self.bev_x_max:
            raise ValueError("bev_x_min must be smaller than bev_x_max.")
        if not self.bev_y_min < self.bev_y_max:
            raise ValueError("bev_y_min must be smaller than bev_y_max.")
        if not self.depth_min < self.depth_max or self.num_depth_bins <= 1:
            raise ValueError("Reward readout depth bins/range are invalid.")
        if self.geometry_encoder_type not in {"lift_splat", "bev_cross_attention"}:
            raise ValueError("geometry_encoder_type must be 'lift_splat' or 'bev_cross_attention'.")
        self.bev_attention_heights = tuple(float(value) for value in self.bev_attention_heights)


def normalize_reward_decoder_metadata(metadata: Mapping) -> Dict:
    """Fill geometry encoder defaults for checkpoints saved before BEV attention."""
    result = dict(metadata)
    for item in fields(DinoRewardStateDecoderConfig):
        if item.name == "geometry_encoder_type" or item.name.startswith("bev_attention_"):
            result.setdefault(item.name, item.default)
    result["bev_attention_heights"] = tuple(result["bev_attention_heights"])
    return result


class DinoRewardStateDecoder(nn.Module):
    """Decode DINO tokens into the BEV state consumed by the reward model."""

    def __init__(self, config: DinoRewardStateDecoderConfig) -> None:
        super().__init__()
        self.config = config
        driving_config = DrivingEncoderConfig(
            d_encoder=int(config.dino_dim),
            d_state=int(config.state_dim),
            num_cameras=int(config.num_cameras),
            state_height=int(config.state_height),
            state_width=int(config.state_width),
            num_bev_classes=int(config.num_bev_classes),
            bev_head_hidden_dim=int(config.semantic_hidden_dim),
            bev_height=int(config.bev_height),
            bev_width=int(config.bev_width),
            bev_x_min=float(config.bev_x_min),
            bev_x_max=float(config.bev_x_max),
            bev_y_min=float(config.bev_y_min),
            bev_y_max=float(config.bev_y_max),
            depth_min=float(config.depth_min),
            depth_max=float(config.depth_max),
            num_depth_bins=int(config.num_depth_bins),
            geometry_refine_depth=int(config.geometry_refine_depth),
            **{item.name: getattr(config, item.name)
               for item in fields(config) if item.name.startswith("bev_attention_")},
        )
        encoder = (GeometryAwareBEVAttentionEncoder
                   if config.geometry_encoder_type == "bev_cross_attention"
                   else GeometryAwareBEVEncoder)
        # Retain the historical attribute name to preserve checkpoint keys.
        self.geometry_decoder = encoder(driving_config)
        self.semantic_head = DrivingStateBEVHead(self.geometry_decoder.config)

    @property
    def patch_grid_shape(self) -> Tuple[int, int]:
        return tuple(
            int(value) // int(self.config.patch_size)
            for value in self.config.image_size
        )

    @property
    def tokens_per_camera(self) -> int:
        height, width = self.patch_grid_shape
        return int(height) * int(width)

    @property
    def spatial_state_spec(self) -> SpatialStateSpec:
        return SpatialStateSpec(
            name=("reward_bev_cross_attention_v1"
                  if self.config.geometry_encoder_type == "bev_cross_attention"
                  else "reward_geometry_bev_v1"),
            height=int(self.config.state_height),
            width=int(self.config.state_width),
            dim=int(self.config.state_dim),
            x_min=float(self.config.bev_x_min),
            x_max=float(self.config.bev_x_max),
            y_min=float(self.config.bev_y_min),
            y_max=float(self.config.bev_y_max),
        )

    def forward(
        self,
        visual_tokens: torch.Tensor,
        *,
        calibration: SpatialStateCalibration,
        target_bev_shape: Optional[Tuple[int, int]] = None,
        decode_semantic: bool = False,
        bev_geometry_gradient_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        temporal = visual_tokens.ndim == 4
        if visual_tokens.ndim == 3:
            visual_tokens = visual_tokens[:, None]
        elif visual_tokens.ndim != 4:
            raise ValueError(
                "Expected DINO tokens [B,N,D] or [B,T,N,D], got "
                f"{tuple(visual_tokens.shape)}."
            )

        batch, frames, total_tokens, channels = visual_tokens.shape
        expected_tokens = int(self.config.num_cameras) * self.tokens_per_camera
        if total_tokens != expected_tokens:
            raise ValueError(
                f"Expected {expected_tokens} reward-readout tokens, "
                f"got {total_tokens}."
            )
        if channels != int(self.config.dino_dim):
            raise ValueError(
                f"Expected DINO dim={self.config.dino_dim}, got {channels}."
            )

        intrinsics = self._flatten_calibration(
            calibration.camera_intrinsics,
            batch=batch,
            frames=frames,
            tail_shape=(int(self.config.num_cameras), 3, 3),
            name="camera_intrinsics",
        )
        transforms = self._flatten_calibration(
            calibration.camera_to_ego,
            batch=batch,
            frames=frames,
            tail_shape=(int(self.config.num_cameras), 4, 4),
            name="camera_to_ego",
        )
        patches = visual_tokens.reshape(
            batch * frames,
            int(self.config.num_cameras),
            self.tokens_per_camera,
            channels,
        )
        decoded = self.geometry_decoder(
            patches.float(),
            camera_intrinsics=intrinsics.float(),
            camera_to_ego=transforms.float(),
            patch_grid_shape=self.patch_grid_shape,
            image_shape=tuple(int(value) for value in self.config.image_size),
        )
        output: Dict[str, torch.Tensor] = {
            "state_tokens": decoded["state_tokens"].reshape(
                batch,
                frames,
                int(self.config.state_height) * int(self.config.state_width),
                int(self.config.state_dim),
            ),
            "geometry_visibility": decoded["geometry_visibility"].reshape(
                batch,
                frames,
                1,
                int(self.config.state_height),
                int(self.config.state_width),
            ),
            "geometry_coverage": decoded["geometry_coverage"].reshape(
                batch,
                frames,
                1,
                int(self.config.state_height),
                int(self.config.state_width),
            ),
        }
        if decode_semantic:
            # Route only semantic supervision through this copy. Reward and
            # footprint heads keep the original state_tokens and gradients.
            scale = float(bev_geometry_gradient_scale)
            if not math.isfinite(scale) or not 0.0 <= scale <= 1.0:
                raise ValueError("bev_geometry_gradient_scale must be finite and in [0, 1].")
            semantic_state = decoded["state_tokens"]
            if scale == 0.0:
                semantic_state = semantic_state.detach()
            elif scale != 1.0:
                detached = semantic_state.detach()
                semantic_state = detached + scale * (semantic_state - detached)
            shape = target_bev_shape or (
                int(self.config.bev_height),
                int(self.config.bev_width),
            )
            output["bev_logits"] = self.semantic_head(
                semantic_state,
                target_shape=shape,
            ).reshape(
                batch,
                frames,
                int(self.config.num_bev_classes),
                *shape,
            )
        if not temporal:
            output = {key: value[:, 0] for key, value in output.items()}
        return output

    @staticmethod
    def _flatten_calibration(
        value: torch.Tensor,
        *,
        batch: int,
        frames: int,
        tail_shape: Tuple[int, ...],
        name: str,
    ) -> torch.Tensor:
        static_shape = (batch, *tail_shape)
        temporal_shape = (batch, frames, *tail_shape)
        if tuple(value.shape) == static_shape:
            return value[:, None].expand(
                -1,
                frames,
                *([-1] * len(tail_shape)),
            ).reshape(batch * frames, *tail_shape)
        if tuple(value.shape) == temporal_shape:
            return value.reshape(batch * frames, *tail_shape)
        raise ValueError(
            f"Expected {name} shape {static_shape} or {temporal_shape}, "
            f"got {tuple(value.shape)}."
        )


__all__ = ["DinoRewardStateDecoder", "DinoRewardStateDecoderConfig"]
