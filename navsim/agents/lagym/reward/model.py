"""Reward model operating on DINO world-model features."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Dict, Mapping, Optional, Tuple

import torch
import torch.nn as nn

from navsim.agents.lagym.common.checkpoint_io import (
    CheckpointLoadResult,
    extract_component_state,
    load_component_state,
)

from navsim.agents.lagym.reward.spatial_readout import (
    DinoRewardStateDecoder,
    DinoRewardStateDecoderConfig,
    normalize_reward_decoder_metadata,
)
from navsim.agents.lagym.common.spatial_state import (
    SpatialStateCalibration,
    SpatialStateSpec,
)
from navsim.agents.lagym.reward.transition import (
    TransitionRewardModel,
    TransitionRewardModelConfig,
)


@dataclass
class DinoRewardModelConfig:
    """Spatial decoding and transition scoring owned by one reward model."""

    state_decoder: DinoRewardStateDecoderConfig = field(
        default_factory=DinoRewardStateDecoderConfig
    )
    transition: TransitionRewardModelConfig = field(
        default_factory=TransitionRewardModelConfig
    )

    def with_decoder_dimensions(self) -> "DinoRewardModelConfig":
        """The geometry decoder owns the grid; scoring never sets a second one."""
        return replace(self, transition=replace(
            self.transition,
            d_state=int(self.state_decoder.state_dim), d_sidecar=None,
            state_height=int(self.state_decoder.state_height),
            state_width=int(self.state_decoder.state_width),
        ))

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
    ) -> "DinoRewardModelConfig":
        decoder = self.state_decoder.resolved(
            dino_dim=dino_dim,
            num_cameras=num_cameras,
            image_size=image_size,
            num_bev_classes=num_bev_classes,
            bev_height=bev_height,
            bev_width=bev_width,
            bev_x_max=bev_x_max,
            bev_y_min=bev_y_min,
            bev_y_max=bev_y_max,
        )
        return replace(self, state_decoder=decoder).with_decoder_dimensions()


def reward_config_from_checkpoint(checkpoint: Mapping) -> DinoRewardModelConfig:
    """Reconstruct reward architecture, including historical decoder defaults."""
    saved = checkpoint.get("reward_model_config")
    if not isinstance(saved, Mapping):
        raise ValueError("Reward checkpoint requires reward_model_config metadata.")
    unknown = set(saved) - {"state_decoder", "transition"}
    if unknown:
        raise ValueError(f"Unknown reward model metadata fields: {sorted(unknown)}.")
    for name in ("state_decoder", "transition"):
        if not isinstance(saved.get(name), Mapping) or not saved[name]:
            raise ValueError(f"Reward checkpoint requires {name} architecture metadata.")
    decoder = normalize_reward_decoder_metadata(saved["state_decoder"])
    if "image_size" in decoder:
        decoder["image_size"] = tuple(decoder["image_size"])
    try:
        config = DinoRewardModelConfig(
            state_decoder=DinoRewardStateDecoderConfig(**decoder),
            transition=TransitionRewardModelConfig(**saved["transition"]),
        )
    except TypeError as error:
        raise ValueError(f"Invalid reward architecture metadata: {error}") from error
    for transition_name, decoder_name in (
        ("d_state", "state_dim"), ("state_height", "state_height"), ("state_width", "state_width"),
    ):
        if getattr(config.transition, transition_name) != getattr(config.state_decoder, decoder_name):
            raise ValueError(f"Reward checkpoint transition.{transition_name} disagrees with state_decoder.{decoder_name}.")
    return config.with_decoder_dimensions()


class DinoRewardModel(nn.Module):
    """Decode DINO features and score their transitions."""

    def __init__(self, config: DinoRewardModelConfig) -> None:
        super().__init__()
        config = config.with_decoder_dimensions()
        self.config = config
        self.state_decoder = DinoRewardStateDecoder(
            config.state_decoder
        )
        self.transition_head = TransitionRewardModel(config.transition)

    def load_reward_checkpoint(self, checkpoint: Mapping) -> CheckpointLoadResult:
        """Strictly restore the complete reward component and its architecture."""
        state = extract_component_state(checkpoint, "reward_model")
        if "state_dict" in checkpoint:
            saved_config = reward_config_from_checkpoint(checkpoint)
            expected_config = reward_config_from_checkpoint({"reward_model_config": asdict(self.config)})
            if asdict(saved_config) != asdict(expected_config):
                raise ValueError("Reward checkpoint architecture differs from the configured reward model.")
            expected_spec = self.spatial_state_spec.reward_metadata()
            saved_spec = checkpoint.get("reward_state_spec")
            if not isinstance(saved_spec, Mapping) or any(
                saved_spec.get(key) != value for key, value in expected_spec.items()
            ):
                raise ValueError("Reward checkpoint spatial-state metadata mismatch.")
        return load_component_state(self, state, component="reward_model")

    @property
    def spatial_state_spec(self) -> SpatialStateSpec:
        return self.state_decoder.spatial_state_spec

    def decode_state(
        self,
        visual_tokens: torch.Tensor,
        *,
        calibration: SpatialStateCalibration,
        target_bev_shape: Optional[Tuple[int, int]] = None,
        decode_semantic: bool = False,
        bev_geometry_gradient_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        return self.state_decoder(
            visual_tokens,
            calibration=calibration,
            target_bev_shape=target_bev_shape,
            decode_semantic=decode_semantic,
            bev_geometry_gradient_scale=bev_geometry_gradient_scale,
        )

    def forward(
        self,
        current_state: torch.Tensor,
        next_state: torch.Tensor,
        actions: torch.Tensor,
        *,
        recurrent_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        output = self.transition_head(
            current_state,
            next_state,
            actions,
            recurrent_state=recurrent_state,
        )
        return output

    def aggregate_components(self, scores: torch.Tensor) -> torch.Tensor:
        """Aggregate step-level safety scores over a trajectory."""

        return self.transition_head.aggregate_components(scores)

    def aggregate_trajectory_score(
        self,
        trajectory_components: torch.Tensor,
    ) -> torch.Tensor:
        """Combine trajectory-level components into one reward score."""

        return self.transition_head.aggregate_trajectory_score(
            trajectory_components
        )


__all__ = ["DinoRewardModel", "DinoRewardModelConfig", "reward_config_from_checkpoint"]
