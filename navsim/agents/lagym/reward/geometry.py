"""Geometry-aware BEV decoding for reward features."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.lagym.common.nn import RMSNorm


@dataclass
class DrivingEncoderConfig:
    """Geometry encoder and BEV semantic head settings for the reward model."""

    d_encoder: int = 768
    d_state: int = 256
    num_cameras: int = 3
    state_height: int = 16
    state_width: int = 32
    num_bev_classes: int = 7
    bev_head_hidden_dim: int = 256
    bev_height: int = 128
    bev_width: int = 256
    bev_x_min: float = 0.0
    bev_x_max: float = 32.0
    bev_y_min: float = -32.0
    bev_y_max: float = 32.0
    depth_min: float = 1.0
    depth_max: float = 60.0
    num_depth_bins: int = 24
    geometry_refine_depth: int = 3
    # Single-frame, calibration-guided BEV query encoder (no temporal memory).
    bev_attention_layers: int = 2
    bev_attention_heads: int = 8
    bev_attention_points: int = 4
    bev_attention_heights: Tuple[float, ...] = (-1.0, 0.0, 1.0, 2.0)
    bev_attention_max_offset: float = 2.0  # DINO patch cells
    bev_attention_query_chunk_size: int = 128
    bev_attention_checkpoint: bool = True

    @property
    def num_state_tokens(self) -> int:
        return int(self.state_height) * int(self.state_width)


class GeometryRefinementBlock(nn.Module):
    """Local residual refinement after geometry-aware BEV splatting."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class GeometryAwareBEVEncoder(nn.Module):
    """Lift frozen camera tokens along calibrated rays and splat them into BEV.

    The encoder keeps DINO tokens intact. It predicts a categorical depth
    distribution for every patch, projects each depth hypothesis through the
    camera calibration, and fuses all cameras in one metric ego-centric grid.
    This makes camera-to-BEV correspondence explicit instead of asking global
    queries to discover it from data.
    """

    def __init__(self, config: DrivingEncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.d_encoder = int(config.d_encoder)
        self.d_state = int(config.d_state)
        self.num_cameras = int(config.num_cameras)
        self.state_height = int(config.state_height)
        self.state_width = int(config.state_width)
        self.num_state_tokens = int(config.num_state_tokens)
        self.num_depth_bins = int(config.num_depth_bins)

        if self.num_depth_bins <= 1:
            raise ValueError("num_depth_bins must be greater than one.")
        if not float(config.depth_min) < float(config.depth_max):
            raise ValueError("depth_min must be smaller than depth_max.")
        if not float(config.bev_x_min) < float(config.bev_x_max):
            raise ValueError("bev_x_min must be smaller than bev_x_max.")
        if not float(config.bev_y_min) < float(config.bev_y_max):
            raise ValueError("bev_y_min must be smaller than bev_y_max.")

        self.input_proj = nn.Linear(self.d_encoder, self.d_state)
        self.camera_embed = nn.Parameter(torch.empty(self.num_cameras, self.d_state))
        self.depth_head = nn.Sequential(
            nn.LayerNorm(self.d_state),
            nn.Linear(self.d_state, self.num_depth_bins),
        )
        self.evidence_head = nn.Sequential(
            nn.LayerNorm(self.d_state),
            nn.Linear(self.d_state, 1),
        )
        self.empty_state = nn.Parameter(
            torch.empty(1, self.num_state_tokens, self.d_state)
        )
        self.visibility_embed = nn.Parameter(torch.empty(1, 1, self.d_state))
        self.coordinate_encoder = nn.Sequential(
            nn.Linear(4, self.d_state),
            nn.GELU(),
            nn.Linear(self.d_state, self.d_state),
        )
        self.refine_blocks = nn.ModuleList(
            [
                GeometryRefinementBlock(self.d_state)
                for _ in range(int(config.geometry_refine_depth))
            ]
        )
        self.output_norm = nn.LayerNorm(self.d_state, elementwise_affine=False)

        depth_values = torch.linspace(
            float(config.depth_min),
            float(config.depth_max),
            self.num_depth_bins,
            dtype=torch.float32,
        )
        self.register_buffer("depth_values", depth_values, persistent=True)
        self.register_buffer(
            "bev_coordinates",
            self._build_bev_coordinates(config),
            persistent=False,
        )

        nn.init.normal_(self.camera_embed, std=0.02)
        nn.init.normal_(self.empty_state, std=0.02)
        nn.init.normal_(self.visibility_embed, std=0.02)
        evidence_linear = self.evidence_head[-1]
        nn.init.zeros_(evidence_linear.weight)
        nn.init.constant_(evidence_linear.bias, 1.0)

    @staticmethod
    def _build_bev_coordinates(config: DrivingEncoderConfig) -> torch.Tensor:
        x = torch.linspace(-1.0, 1.0, int(config.state_height))
        y = torch.linspace(-1.0, 1.0, int(config.state_width))
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        radius = torch.sqrt(xx.square() + yy.square())
        return torch.stack((xx, yy, radius, torch.ones_like(xx)), dim=-1).reshape(-1, 4)

    @staticmethod
    def _patch_pixel_centers(
        *,
        patch_grid_shape: Tuple[int, int],
        image_shape: Tuple[int, int],
        device: torch.device,
    ) -> torch.Tensor:
        patch_height, patch_width = (int(value) for value in patch_grid_shape)
        image_height, image_width = (int(value) for value in image_shape)
        rows = (torch.arange(patch_height, device=device, dtype=torch.float32) + 0.5)
        cols = (torch.arange(patch_width, device=device, dtype=torch.float32) + 0.5)
        rows = rows * (float(image_height) / float(patch_height))
        cols = cols * (float(image_width) / float(patch_width))
        vv, uu = torch.meshgrid(rows, cols, indexing="ij")
        return torch.stack((uu, vv, torch.ones_like(uu)), dim=-1).reshape(-1, 3)

    def forward(
        self,
        patch_features: torch.Tensor,
        *,
        camera_intrinsics: torch.Tensor,
        camera_to_ego: torch.Tensor,
        patch_grid_shape: Tuple[int, int],
        image_shape: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        if patch_features.ndim != 4:
            raise ValueError(
                "Expected patch_features [B,C,N,D], "
                f"got {tuple(patch_features.shape)}."
            )
        B, C, N, D = patch_features.shape
        if D != self.d_encoder:
            raise ValueError(f"Expected d_encoder={self.d_encoder}, got {D}.")
        if C > self.num_cameras:
            raise ValueError(f"C={C} exceeds configured num_cameras={self.num_cameras}.")
        if int(patch_grid_shape[0]) * int(patch_grid_shape[1]) != N:
            raise ValueError(
                f"patch_grid_shape={patch_grid_shape} does not match N={N}."
            )
        if camera_intrinsics.shape != (B, C, 3, 3):
            raise ValueError(
                "Expected camera_intrinsics [B,C,3,3], "
                f"got {tuple(camera_intrinsics.shape)}."
            )
        if camera_to_ego.shape != (B, C, 4, 4):
            raise ValueError(
                "Expected camera_to_ego [B,C,4,4], "
                f"got {tuple(camera_to_ego.shape)}."
            )

        geometry_dtype = torch.float32
        features = self.input_proj(patch_features)
        features = features + self.camera_embed[:C][None, :, None, :]
        depth_logits = self.depth_head(features)
        depth_prob = depth_logits.float().softmax(dim=-1)
        patch_evidence = torch.sigmoid(self.evidence_head(features).float())

        pixels = self._patch_pixel_centers(
            patch_grid_shape=patch_grid_shape,
            image_shape=image_shape,
            device=patch_features.device,
        )
        intrinsics_inv = torch.linalg.inv(camera_intrinsics.to(dtype=geometry_dtype))
        rays_camera = torch.einsum("bcij,nj->bcni", intrinsics_inv, pixels)
        rotation = camera_to_ego[..., :3, :3].to(dtype=geometry_dtype)
        translation = camera_to_ego[..., :3, 3].to(dtype=geometry_dtype)
        points_camera = (
            rays_camera[:, :, :, None, :]
            * self.depth_values[None, None, None, :, None]
        )
        points_ego = torch.einsum(
            "bcij,bcndj->bcndi",
            rotation,
            points_camera,
        )
        points_ego = points_ego + translation[:, :, None, None, :]

        x = points_ego[..., 0]
        y = points_ego[..., 1]
        x_scale = self.state_height / (
            float(self.config.bev_x_max) - float(self.config.bev_x_min)
        )
        y_scale = self.state_width / (
            float(self.config.bev_y_max) - float(self.config.bev_y_min)
        )
        row = torch.floor((x - float(self.config.bev_x_min)) * x_scale).long()
        col = torch.floor((y - float(self.config.bev_y_min)) * y_scale).long()
        valid = (
            (row >= 0)
            & (row < self.state_height)
            & (col >= 0)
            & (col < self.state_width)
        )
        cell_index = (row * self.state_width + col).clamp(
            min=0,
            max=self.num_state_tokens - 1,
        )

        numerator = torch.zeros(
            (B, self.num_state_tokens, self.d_state),
            device=features.device,
            dtype=geometry_dtype,
        )
        denominator = torch.zeros(
            (B, self.num_state_tokens, 1),
            device=features.device,
            dtype=geometry_dtype,
        )
        coverage = torch.zeros_like(denominator)
        projected_features = features.to(dtype=geometry_dtype)
        flat_projected_features = projected_features.reshape(B, C * N, self.d_state)
        for depth_index in range(self.num_depth_bins):
            index = cell_index[..., depth_index].reshape(B, C * N)
            depth_weight = depth_prob[..., depth_index].unsqueeze(-1)
            valid_at_depth = valid[..., depth_index].unsqueeze(-1)
            weight = (
                depth_weight
                * patch_evidence
                * valid_at_depth
            ).reshape(B, C * N, 1)
            source = flat_projected_features * weight
            numerator.scatter_add_(
                1,
                index[..., None].expand(-1, -1, self.d_state),
                source,
            )
            denominator.scatter_add_(1, index[..., None], weight)
            coverage.scatter_add_(
                1,
                index[..., None],
                valid_at_depth.reshape(B, C * N, 1).to(dtype=geometry_dtype),
            )

        fused = numerator.float() / denominator.clamp_min(1e-6)
        visibility = 1.0 - torch.exp(-denominator)
        coordinates = self.coordinate_encoder(
            self.bev_coordinates.to(device=features.device, dtype=features.dtype)
        )
        state = self.empty_state + coordinates[None, :, :]
        state = state + (visibility * fused).to(dtype=state.dtype)
        state = state + (visibility * self.visibility_embed).to(dtype=state.dtype)
        state_map = state.transpose(1, 2).reshape(
            B,
            self.d_state,
            self.state_height,
            self.state_width,
        )
        for block in self.refine_blocks:
            state_map = block(state_map)
        state_tokens = state_map.flatten(2).transpose(1, 2)
        state_tokens = self.output_norm(state_tokens)

        return {
            "state_tokens": state_tokens,
            "geometry_visibility": visibility.transpose(1, 2).reshape(
                B, 1, self.state_height, self.state_width
            ),
            "geometry_coverage": coverage.gt(0).transpose(1, 2).reshape(
                B, 1, self.state_height, self.state_width
            ),
            "depth_prob": depth_prob,
            "patch_evidence": patch_evidence,
        }


class DrivingStateBEVHead(nn.Module):
    """Decode S_t into a BEV semantic class map."""

    def __init__(self, config: DrivingEncoderConfig) -> None:
        super().__init__()
        self.config = config
        hidden_dim = int(config.bev_head_hidden_dim)
        self.pre_norm = RMSNorm(int(config.d_state))
        self.decoder = nn.Sequential(
            nn.Conv2d(int(config.d_state), hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_dim),
            nn.GELU(),
            nn.Conv2d(hidden_dim, int(config.num_bev_classes), kernel_size=1),
        )

    def forward(
        self,
        state_tokens: torch.Tensor,
        *,
        target_shape: Optional[Tuple[int, int]] = None,
    ) -> torch.Tensor:
        if state_tokens.ndim != 3:
            raise ValueError(f"Expected state_tokens [B,S,D], got {tuple(state_tokens.shape)}.")
        B, S, D = state_tokens.shape
        expected_s = int(self.config.state_height) * int(self.config.state_width)
        if S != expected_s:
            raise ValueError(f"Expected {expected_s} state tokens, got {S}.")

        x = self.pre_norm(state_tokens)
        x = x.transpose(1, 2).reshape(B, D, int(self.config.state_height), int(self.config.state_width))
        logits = self.decoder(x)
        out_shape = target_shape or (int(self.config.bev_height), int(self.config.bev_width))
        if logits.shape[-2:] != tuple(out_shape):
            logits = F.interpolate(logits, size=tuple(out_shape), mode="bilinear", align_corners=False)
        return logits
