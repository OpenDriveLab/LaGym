"""Single-frame BEV queries with calibrated, deformable image sampling.

BEVFormer-inspired spatial attention, adapted to a single-scale DINO token
grid. This is not a full BEVFormer: there is no image pyramid, temporal BEV
memory, or temporal attention. It uses ordinary PyTorch grid_sample so reward
guidance can differentiate through world-model features without custom ops.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from navsim.agents.lagym.reward.geometry import DrivingEncoderConfig


class BEVSpatialCrossAttention(nn.Module):
    """Query-conditioned sampling around projected vertical BEV pillars."""

    def __init__(self, config: DrivingEncoderConfig) -> None:
        super().__init__()
        self.dim = int(config.d_state)
        self.heads = int(config.bev_attention_heads)
        self.cameras = int(config.num_cameras)
        self.heights = len(config.bev_attention_heights)
        self.points = int(config.bev_attention_points)
        self.max_offset = float(config.bev_attention_max_offset)
        self.chunk_size = int(config.bev_attention_query_chunk_size)
        self.checkpoint_sampling = bool(config.bev_attention_checkpoint)
        if self.heads <= 0 or self.dim % self.heads:
            raise ValueError("BEV attention heads must divide state_dim.")
        if min(self.cameras, self.heights, self.points, self.chunk_size) <= 0:
            raise ValueError("BEV attention cameras/heights/points/chunk size must be positive.")
        if not math.isfinite(self.max_offset) or self.max_offset <= 0:
            raise ValueError("BEV attention max_offset must be finite and positive.")

        self.query_norm = nn.LayerNorm(self.dim)
        self.value_projection = nn.Linear(self.dim, self.dim)
        self.offsets = nn.Linear(self.dim, self.heads * self.heights * self.points * 2)
        self.attention_weights = nn.Linear(
            self.dim, self.heads * self.cameras * self.heights * self.points,
        )
        self.output_projection = nn.Linear(self.dim, self.dim)
        self.ffn_norm = nn.LayerNorm(self.dim)
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, self.dim * 2), nn.GELU(),
            nn.Linear(self.dim * 2, self.dim),
        )
        # Begin with small radial samples. Offsets are shared across cameras,
        # while attention weights can distinguish cameras, heights and points.
        nn.init.zeros_(self.offsets.weight)
        angles = torch.arange(self.heads, dtype=torch.float32) * (2 * math.pi / self.heads)
        directions = torch.stack((angles.cos(), angles.sin()), dim=-1)
        radii = torch.linspace(0.0, 0.5, self.points)
        initial = directions[:, None, None, :] * radii[None, None, :, None]
        initial = initial.expand(-1, self.heights, -1, -1)
        with torch.no_grad():
            self.offsets.bias.copy_(torch.atanh(initial).reshape(-1))
        nn.init.zeros_(self.attention_weights.weight)
        nn.init.zeros_(self.attention_weights.bias)

    def _sample_chunk(
        self, query: torch.Tensor, values: torch.Tensor,
        reference_grid: torch.Tensor, reference_valid: torch.Tensor,
    ) -> torch.Tensor:
        batch, count, _ = query.shape
        cameras, _, patch_h, patch_w = values.shape[1:]
        dim_head = self.dim // self.heads
        normalized = self.query_norm(query)
        offsets = self.offsets(normalized).float().reshape(
            batch, count, self.heads, self.heights, self.points, 2,
        ).tanh() * self.max_offset
        # align_corners=False: one patch-cell step is 2 / feature-map size.
        offsets = offsets * offsets.new_tensor((2.0 / patch_w, 2.0 / patch_h))
        grid = reference_grid[:, :, None, :, :, None, :] + offsets.permute(0, 2, 1, 3, 4, 5)[:, None]
        valid = reference_valid[:, :, None, :, :, None] & (grid.abs() <= 1.0).all(-1)
        # Sample per attention head: [B*C*heads, head_dim, Q, heights*points].
        sampled = F.grid_sample(
            values.float().reshape(batch, cameras, self.heads, dim_head, patch_h, patch_w)
            .reshape(batch * cameras * self.heads, dim_head, patch_h, patch_w),
            grid.reshape(batch * cameras * self.heads, count, self.heights * self.points, 2),
            mode="bilinear", padding_mode="zeros", align_corners=False,
        ).reshape(batch, cameras, self.heads, dim_head, count, self.heights, self.points)
        sampled = sampled.permute(0, 4, 2, 1, 5, 6, 3)
        valid = valid.permute(0, 3, 2, 1, 4, 5)
        logits = self.attention_weights(normalized).float().reshape(
            batch, count, self.heads, self.cameras, self.heights, self.points,
        )[:, :, :, :cameras]
        # All-invalid queries get exactly zero image contribution, not NaNs.
        logits = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        weights = logits.flatten(3).softmax(-1).reshape_as(logits) * valid
        weights = weights / weights.sum((3, 4, 5), keepdim=True).clamp_min(1e-6)
        return (sampled * weights[..., None]).sum((3, 4, 5)).reshape(batch, count, self.dim)

    def forward(
        self, query: torch.Tensor, image_features: torch.Tensor,
        reference_grid: torch.Tensor, reference_valid: torch.Tensor,
        patch_grid_shape: Tuple[int, int],
    ) -> torch.Tensor:
        batch, cameras, _, _ = image_features.shape
        values = self.value_projection(image_features).permute(0, 1, 3, 2).reshape(
            batch, cameras, self.dim, *patch_grid_shape,
        )
        chunks = []
        for start in range(0, query.shape[1], self.chunk_size):
            stop = start + self.chunk_size
            inputs = (query[:, start:stop], values,
                      reference_grid[:, :, start:stop], reference_valid[:, :, start:stop])
            if (self.checkpoint_sampling and torch.is_grad_enabled()
                    and (query.requires_grad or values.requires_grad)):
                # Avoid retaining the much larger sampled [camera,head,height,
                # point,channel] tensor for every query until backward. This
                # also applies to frozen-model guidance via autograd.grad.
                attended = checkpoint(self._sample_chunk, *inputs, use_reentrant=False)
            else:
                attended = self._sample_chunk(*inputs)
            chunks.append(attended)
        attended = torch.cat(chunks, dim=1).to(query.dtype)
        visible = reference_valid.any(dim=1).any(dim=-1)
        query = query + self.output_projection(attended) * visible[..., None]
        return query + self.ffn(self.ffn_norm(query))


class GeometryAwareBEVAttentionEncoder(nn.Module):
    """Build a metric BEV grid from independent multi-camera DINO frames."""

    def __init__(self, config: DrivingEncoderConfig) -> None:
        super().__init__()
        self.config = config
        if int(config.bev_attention_layers) <= 0:
            raise ValueError("bev_attention_layers must be positive.")
        heights = torch.tensor(config.bev_attention_heights, dtype=torch.float32)
        if heights.ndim != 1 or not len(heights) or not torch.isfinite(heights).all():
            raise ValueError("bev_attention_heights must be a nonempty finite sequence in ego-frame meters.")
        if min(config.state_height, config.state_width, config.d_state) <= 0:
            raise ValueError("BEV state dimensions must be positive.")
        if not (config.bev_x_min < config.bev_x_max and config.bev_y_min < config.bev_y_max):
            raise ValueError("BEV coordinate ranges must be ordered.")

        self.input_proj = nn.Linear(int(config.d_encoder), int(config.d_state))
        self.camera_embed = nn.Parameter(torch.empty(int(config.num_cameras), int(config.d_state)))
        self.bev_queries = nn.Parameter(torch.empty(1, config.num_state_tokens, int(config.d_state)))
        self.coordinate_encoder = nn.Sequential(
            nn.Linear(2, int(config.d_state)), nn.GELU(),
            nn.Linear(int(config.d_state), int(config.d_state)),
        )
        self.layers = nn.ModuleList([
            BEVSpatialCrossAttention(config) for _ in range(int(config.bev_attention_layers))
        ])
        self.output_norm = nn.LayerNorm(int(config.d_state), elementwise_affine=False)

        # Row = forward x, column = lateral y. Query positions are cell centers.
        rows = (torch.arange(config.state_height, dtype=torch.float32) + 0.5) / config.state_height
        cols = (torch.arange(config.state_width, dtype=torch.float32) + 0.5) / config.state_width
        xx, yy = torch.meshgrid(rows, cols, indexing="ij")
        self.register_buffer("bev_coordinates", torch.stack((xx, yy), -1).reshape(-1, 2) * 2 - 1, persistent=False)
        xy = torch.stack((
            config.bev_x_min + xx * (config.bev_x_max - config.bev_x_min),
            config.bev_y_min + yy * (config.bev_y_max - config.bev_y_min),
        ), -1).reshape(-1, 2)
        points = torch.cat((
            xy[:, None].expand(-1, len(heights), -1),
            heights[None, :, None].expand(len(xy), -1, -1),
            torch.ones(len(xy), len(heights), 1),
        ), -1)
        self.register_buffer("reference_points", points, persistent=False)
        nn.init.normal_(self.camera_embed, std=0.02)
        nn.init.normal_(self.bev_queries, std=0.02)

    def project_reference_points(
        self, camera_intrinsics: torch.Tensor, camera_to_ego: torch.Tensor,
        image_shape: Tuple[int, int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Project ego pillars to normalized image coordinates, in FP32 under AMP."""
        with torch.autocast(device_type=camera_intrinsics.device.type, enabled=False):
            ego_to_camera = torch.linalg.inv(camera_to_ego.float())
            camera_points = torch.einsum("bcij,qaj->bcqai", ego_to_camera, self.reference_points.float())[..., :3]
            pixels = torch.einsum("bcij,bcqaj->bcqai", camera_intrinsics.float(), camera_points)
            uv = pixels[..., :2] / pixels[..., 2:3].clamp_min(1e-5)
            image_h, image_w = image_shape
            valid = ((camera_points[..., 2] > 1e-5)
                     & torch.isfinite(uv).all(-1)
                     & (uv[..., 0] >= 0) & (uv[..., 0] < image_w)
                     & (uv[..., 1] >= 0) & (uv[..., 1] < image_h))
            grid = uv * uv.new_tensor((2.0 / image_w, 2.0 / image_h)) - 1.0
            # Invalid references cannot acquire visibility via learned offsets.
            grid = torch.where(valid[..., None], grid, torch.zeros_like(grid))
        return grid, valid

    def forward(
        self, patch_features: torch.Tensor, *, camera_intrinsics: torch.Tensor,
        camera_to_ego: torch.Tensor, patch_grid_shape: Tuple[int, int],
        image_shape: Tuple[int, int],
    ) -> Dict[str, torch.Tensor]:
        if patch_features.ndim != 4:
            raise ValueError("Expected patch_features [B,C,N,D].")
        batch, cameras, tokens, channels = patch_features.shape
        if channels != self.config.d_encoder or not 0 < cameras <= self.config.num_cameras:
            raise ValueError("DINO feature channels/camera count disagree with BEV encoder configuration.")
        if min(*patch_grid_shape, *image_shape) <= 0 or math.prod(patch_grid_shape) != tokens:
            raise ValueError("Invalid image/patch grid shape for BEV encoder.")
        if camera_intrinsics.shape != (batch, cameras, 3, 3) or camera_to_ego.shape != (batch, cameras, 4, 4):
            raise ValueError("Expected batched camera intrinsics [B,C,3,3] and camera_to_ego [B,C,4,4].")
        grid, valid = self.project_reference_points(camera_intrinsics, camera_to_ego, image_shape)
        features = self.input_proj(patch_features) + self.camera_embed[None, :cameras, None]
        position = self.coordinate_encoder(self.bev_coordinates.to(dtype=features.dtype))
        query = (self.bev_queries + position[None]).expand(batch, -1, -1)
        for layer in self.layers:
            query = layer(query, features, grid, valid, patch_grid_shape)
        coverage = valid.any(dim=1).any(dim=-1).reshape(batch, 1, self.config.state_height, self.config.state_width)
        return {
            "state_tokens": self.output_norm(query),
            # Here visibility means geometric FOV coverage, not a learned
            # confidence or occlusion estimate. Preserve the readout contract.
            "geometry_visibility": coverage.float(),
            "geometry_coverage": coverage,
        }
