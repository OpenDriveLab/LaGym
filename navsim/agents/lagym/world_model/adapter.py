"""DINO dynamics and camera-stream interfaces used by LaGym agents."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.lagym.common.checkpoint_io import (
    CheckpointLoadResult,
    load_world_model_checkpoint,
    model_config_from_checkpoint,
)
from navsim.agents.lagym.lagym_config import (
    LaGymSystemConfig,
    WorldModelAdapterConfig,
)
from navsim.agents.lagym.encoders.dino import (
    MultiCameraDinoEncoder,
    build_dino_backbone,
    get_dino_backbone_spec,
)
from navsim.agents.lagym.world_model.model import (
    DinoFeatureWorldModel,
    DinoWorldModelConfig,
)
from navsim.agents.lagym.world_model.state import WorldModelState


@dataclass(frozen=True)
class WorldModelMemory:
    """Encoded DINO context consumed by a planning head."""

    visual_tokens: torch.Tensor
    visual_stream_count: int = 1

    def __post_init__(self) -> None:
        if self.visual_tokens.ndim != 3:
            raise ValueError(
                "visual memory must have shape [B,N,D], "
                f"got {tuple(self.visual_tokens.shape)}."
            )
        if self.visual_stream_count <= 0:
            raise ValueError("visual_stream_count must be positive.")
        if self.visual_tokens.shape[1] % self.visual_stream_count:
            raise ValueError(
                "Visual token count must be divisible by visual_stream_count, "
                f"got {self.visual_tokens.shape[1]} tokens and "
                f"{self.visual_stream_count} streams."
            )

    @property
    def dim(self) -> int:
        return int(self.visual_tokens.shape[-1])

    def as_planning_tokens(
        self,
        tokens_per_stream: Optional[int] = None,
    ) -> torch.Tensor:
        """Concatenate camera streams, optionally pooling each stream first."""

        streams = list(
            self.visual_tokens.chunk(self.visual_stream_count, dim=1)
        )
        if tokens_per_stream is not None:
            if tokens_per_stream <= 0:
                raise ValueError("tokens_per_stream must be positive.")
            streams = [
                F.adaptive_avg_pool1d(
                    stream.transpose(1, 2),
                    output_size=int(tokens_per_stream),
                ).transpose(1, 2)
                for stream in streams
            ]
        return torch.cat(streams, dim=1)


class DinoWorldModelAdapter(nn.Module):
    """Adapter for shared DINO dynamics over one or more camera streams."""

    backend = "dino"
    model: DinoFeatureWorldModel

    def __init__(
        self,
        config: WorldModelAdapterConfig,
        *,
        model_config: Optional[DinoWorldModelConfig] = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.model = DinoFeatureWorldModel(model_config or config.dino)

    @property
    def planning_dim(self) -> int:
        return int(self.model.d_model)

    @property
    def action_dim(self) -> int:
        return int(self.model.config.action_dim)

    def load_checkpoint(
        self,
        path: Optional[str] = None,
    ) -> CheckpointLoadResult:
        return load_world_model_checkpoint(
            self.model,
            path or self.config.checkpoint_path,
        )

    @staticmethod
    def _require_temporal(state: WorldModelState) -> None:
        if not state.is_temporal:
            raise ValueError("World-model context must have shape [B,T,N,D].")

    def encode_context(self, state: WorldModelState) -> WorldModelMemory:
        self._validate_dino_context(state)
        split, batch, _, _ = self._split_temporal_streams(
            state.visual_tokens
        )
        camera_indices = self._camera_indices(
            batch_size=batch,
            device=split.device,
        )
        memory = self.model._encode_context(
            split,
            camera_indices=camera_indices,
        )
        return WorldModelMemory(
            visual_tokens=memory.reshape(
                batch,
                self.num_state_streams * memory.shape[1],
                memory.shape[2],
            ),
            visual_stream_count=self.num_state_streams,
        )

    def predict_next(
        self,
        context: WorldModelState,
        next_action: torch.Tensor,
    ) -> WorldModelState:
        self._validate_dino_context(context)
        split, batch, _, tokens = self._split_temporal_streams(
            context.visual_tokens
        )
        stream_actions = next_action.repeat_interleave(
            self.num_state_streams,
            dim=0,
        )
        prediction = self.model.predict_next(
            split,
            stream_actions,
            camera_indices=self._camera_indices(
                batch_size=batch,
                device=split.device,
            ),
        )
        return WorldModelState(
            visual_tokens=prediction.reshape(
                batch,
                self.num_state_streams * tokens,
                prediction.shape[-1],
            )
        )

    def rollout(
        self,
        context: WorldModelState,
        future_actions: torch.Tensor,
        *,
        context_window: Optional[int] = None,
        detach_between_steps: Optional[bool] = None,
    ) -> WorldModelState:
        self._validate_dino_context(context)
        detach = (
            self.config.detach_between_rollout_steps
            if detach_between_steps is None
            else bool(detach_between_steps)
        )
        split, batch, _, tokens = self._split_temporal_streams(
            context.visual_tokens
        )
        stream_actions = future_actions.repeat_interleave(
            self.num_state_streams,
            dim=0,
        )
        prediction = self.model.rollout(
            split,
            stream_actions,
            context_window=context_window,
            detach_between_steps=detach,
            camera_indices=self._camera_indices(
                batch_size=batch,
                device=split.device,
            ),
        )
        prediction = prediction.reshape(
            batch,
            self.num_state_streams,
            prediction.shape[1],
            tokens,
            prediction.shape[-1],
        ).permute(0, 2, 1, 3, 4)
        return WorldModelState(
            visual_tokens=prediction.reshape(
                batch,
                prediction.shape[1],
                self.num_state_streams * tokens,
                prediction.shape[-1],
            )
        )

    @property
    def num_state_streams(self) -> int:
        return int(self.model.config.num_state_streams)

    def _camera_indices(
        self,
        *,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Match camera IDs to the [batch, camera] stream flattening order."""

        return torch.arange(
            self.num_state_streams,
            device=device,
            dtype=torch.long,
        ).repeat(batch_size)

    def _split_temporal_streams(
        self,
        value: torch.Tensor,
    ) -> Tuple[torch.Tensor, int, int, int]:
        batch, frames, total_tokens, channels = value.shape
        if total_tokens % self.num_state_streams:
            raise ValueError(
                f"DINO state has {total_tokens} tokens, which is not divisible "
                f"by num_state_streams={self.num_state_streams}."
            )
        tokens = total_tokens // self.num_state_streams
        split = value.reshape(
            batch,
            frames,
            self.num_state_streams,
            tokens,
            channels,
        ).permute(0, 2, 1, 3, 4)
        return (
            split.reshape(
                batch * self.num_state_streams,
                frames,
                tokens,
                channels,
            ),
            batch,
            frames,
            tokens,
        )

    def _validate_dino_context(self, state: WorldModelState) -> None:
        self._require_temporal(state)
        total_tokens = int(state.visual_tokens.shape[-2])
        if total_tokens % self.num_state_streams:
            raise ValueError(
                f"DINO state token count {total_tokens} is not divisible by "
                f"num_state_streams={self.num_state_streams}."
            )
        tokens_per_stream = total_tokens // self.num_state_streams
        if tokens_per_stream > int(self.model.max_patches):
            raise ValueError(
                f"DINO stream has {tokens_per_stream} tokens, exceeding "
                f"max_patches={self.model.max_patches}."
            )


def build_world_model_adapter(
    config: WorldModelAdapterConfig,
    *,
    load_checkpoint: bool = True,
    checkpoint_path: str = "",
) -> DinoWorldModelAdapter:
    """Build DINO dynamics and restore its checkpoint when requested."""

    # Use the same source for architecture metadata and immediate or deferred weight loading.
    if checkpoint_path:
        config = replace(config, checkpoint_path=checkpoint_path)
    model_config = model_config_from_checkpoint(
        config.checkpoint_path,
        DinoWorldModelConfig,
        config.dino,
    )
    adapter = DinoWorldModelAdapter(config, model_config=model_config)
    if config.checkpoint_path and load_checkpoint:
        adapter.load_checkpoint()
    if config.freeze:
        adapter.requires_grad_(False)
        adapter.eval()
    return adapter


def build_observation_encoder(
    config: LaGymSystemConfig,
    *,
    device: torch.device,
) -> MultiCameraDinoEncoder:
    """Build the frozen vanilla-DINO observation encoder."""

    dino_version = config.encoder.dino_version
    spec = get_dino_backbone_spec(dino_version)
    backbone = build_dino_backbone(
        dino_version,
        trainable=False,
    ).to(device=device)
    return MultiCameraDinoEncoder(
        backbone,
        cameras=[name.upper() for name in config.data.cameras],
        image_size=tuple(config.data.image_size),
        patch_size=spec.patch_size,
        dino_dim=spec.feature_dim,
        micro_batch_size=spec.micro_batch_size,
    )


def validate_observation_contract(
    adapter: DinoWorldModelAdapter,
    encoder: MultiCameraDinoEncoder,
) -> None:
    """Validate the vanilla-DINO state contract before training."""

    mismatches = []
    if encoder.state_dim != int(adapter.model.d_dino):
        mismatches.append(
            f"state dimension: encoder={encoder.state_dim}, "
            f"world-model={adapter.model.d_dino}"
        )
    if encoder.num_streams != adapter.num_state_streams:
        mismatches.append(
            f"state streams: encoder={encoder.num_streams}, "
            f"world-model={adapter.num_state_streams}"
        )
    if encoder.tokens_per_stream > int(adapter.model.max_patches):
        mismatches.append(
            f"tokens per stream: encoder={encoder.tokens_per_stream}, "
            f"world-model max={adapter.model.max_patches}"
        )
    if mismatches:
        raise ValueError(
            "Observation/world-model state contract mismatch:\n- "
            + "\n- ".join(mismatches)
        )


__all__ = [
    "CheckpointLoadResult",
    "DinoWorldModelAdapter",
    "WorldModelMemory",
    "build_observation_encoder",
    "build_world_model_adapter",
    "validate_observation_contract",
]
