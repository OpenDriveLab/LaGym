"""Tensor contract shared by observation encoders and world models."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class WorldModelState:
    """Visual-token state shared by frozen observation encoding and dynamics."""

    visual_tokens: torch.Tensor

    def __post_init__(self) -> None:
        if self.visual_tokens.ndim not in (3, 4):
            raise ValueError(
                "visual_tokens must have shape [B,N,D] or [B,T,N,D], "
                f"got {tuple(self.visual_tokens.shape)}."
            )

    @property
    def is_temporal(self) -> bool:
        return self.visual_tokens.ndim == 4

    def latest(self) -> "WorldModelState":
        if not self.is_temporal:
            return self
        return WorldModelState(
            visual_tokens=self.visual_tokens[:, -1],
        )

    def detach(self) -> "WorldModelState":
        return WorldModelState(
            visual_tokens=self.visual_tokens.detach(),
        )

    def repeat_interleave(self, repeats: int) -> "WorldModelState":
        if repeats <= 0:
            raise ValueError("repeats must be positive.")
        return WorldModelState(
            visual_tokens=self.visual_tokens.repeat_interleave(repeats, dim=0),
        )


__all__ = ["WorldModelState"]
