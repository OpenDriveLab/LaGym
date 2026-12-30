"""Trajectory model architecture and base diffusion sampling settings."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Tuple


@dataclass
class PlanningModelConfig:
    depth: int = 2
    dropout: float = 0.0
    num_heads: int = 8
    context_tokens_per_stream: int = 16
    context_encoder_type: Literal["average_pool", "attention"] = "average_pool"
    context_encoder_queries_per_camera: int = 64
    context_encoder_depth: int = 2
    diffusion_d_model: int = 256
    diffusion_mlp_ratio: float = 4.0
    diffusion_train_timesteps: int = 1000
    diffusion_inference_steps: int = 8
    inference_noise_scale: float = 1.0
    diffusion_noise_seed: int = 0
    trajectory_scale: Tuple[float, float, float] = (
        32.0,
        16.0,
        3.141592653589793,
    )

    def __post_init__(self) -> None:
        if self.context_encoder_type not in ("average_pool", "attention"):
            raise ValueError("context_encoder_type must be 'average_pool' or 'attention'.")
        if self.context_tokens_per_stream <= 0:
            raise ValueError("context_tokens_per_stream must be positive.")
        if self.context_encoder_queries_per_camera <= 0 or self.context_encoder_depth <= 0:
            raise ValueError("Context encoder query count and depth must be positive.")
        if self.diffusion_train_timesteps <= 1:
            raise ValueError("diffusion_train_timesteps must be greater than one.")
        if not 1 <= self.diffusion_inference_steps <= self.diffusion_train_timesteps:
            raise ValueError("diffusion_inference_steps must be in [1, diffusion_train_timesteps].")
        if not math.isfinite(self.inference_noise_scale) or self.inference_noise_scale <= 0.0:
            raise ValueError("inference_noise_scale must be positive.")
        if self.diffusion_noise_seed < 0:
            raise ValueError("diffusion_noise_seed must be non-negative.")
