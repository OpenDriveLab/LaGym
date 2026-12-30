"""Transition-level decomposed reward model for latent driving rollouts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


REWARD_COMPONENTS: Tuple[str, ...] = (
    "collision_free",
    "drivable_compliance",
    "ttc_safe",
)


@dataclass
class TransitionRewardModelConfig:
    d_state: int = 256
    d_sidecar: Optional[int] = None
    hidden_dim: int = 256
    action_dim: int = 3
    state_height: int = 16
    state_width: int = 32
    spatial_depth: int = 3
    temporal_layers: int = 1
    dropout: float = 0.0

    def __post_init__(self) -> None:
        if self.d_sidecar is not None:
            self.d_state = int(self.d_sidecar)


class RewardSpatialBlock(nn.Module):
    def __init__(self, channels: int, dropout: float) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.net = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.Dropout2d(float(dropout)),
            nn.GroupNorm(groups, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value + self.net(value)


class TransitionRewardModel(nn.Module):
    """Predict dense reward components from `(B_t, action_t, B_t+1)`.

    A causal GRU supplies short sequence context while retaining a one-step
    interface for world-model rollout and RL.
    """

    def __init__(self, config: TransitionRewardModelConfig) -> None:
        super().__init__()
        self.config = config
        self.num_components = len(REWARD_COMPONENTS)
        self.num_state_tokens = int(config.state_height) * int(config.state_width)

        self.transition_proj = nn.Sequential(
            nn.LayerNorm(int(config.d_state) * 3),
            nn.Linear(int(config.d_state) * 3, int(config.hidden_dim)),
            nn.GELU(),
        )
        self.spatial_blocks = nn.ModuleList(
            [
                RewardSpatialBlock(
                    int(config.hidden_dim),
                    float(config.dropout),
                )
                for _ in range(int(config.spatial_depth))
            ]
        )
        self.action_encoder = nn.Sequential(
            nn.Linear(int(config.action_dim), int(config.hidden_dim)),
            nn.SiLU(),
            nn.Linear(int(config.hidden_dim), int(config.hidden_dim)),
        )
        self.transition_fusion = nn.Sequential(
            nn.LayerNorm(int(config.hidden_dim) * 3),
            nn.Linear(int(config.hidden_dim) * 3, int(config.hidden_dim)),
            nn.GELU(),
        )
        self.temporal_model = nn.GRU(
            input_size=int(config.hidden_dim),
            hidden_size=int(config.hidden_dim),
            num_layers=int(config.temporal_layers),
            dropout=(
                float(config.dropout)
                if int(config.temporal_layers) > 1
                else 0.0
            ),
            batch_first=True,
        )
        self.component_head = nn.Sequential(
            nn.LayerNorm(int(config.hidden_dim)),
            nn.Linear(int(config.hidden_dim), self.num_components),
        )

    def forward(
        self,
        current_state: torch.Tensor,
        next_state: torch.Tensor,
        actions: torch.Tensor,
        *,
        recurrent_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if current_state.shape != next_state.shape:
            raise ValueError(
                "Current/next reward-state shapes differ: "
                f"{tuple(current_state.shape)} vs {tuple(next_state.shape)}."
            )
        if current_state.ndim != 4:
            raise ValueError(
                "Expected reward states [B,T,N,D], got "
                f"{tuple(current_state.shape)}."
            )
        batch, steps, tokens, channels = current_state.shape
        if tokens != self.num_state_tokens:
            raise ValueError(
                f"Expected {self.num_state_tokens} reward-state tokens, got {tokens}."
            )
        if channels != int(self.config.d_state):
            raise ValueError(
                f"Expected reward-state dim {self.config.d_state}, got {channels}."
            )
        expected_actions = (batch, steps, int(self.config.action_dim))
        if tuple(actions.shape) != expected_actions:
            raise ValueError(
                f"Expected actions {expected_actions}, got {tuple(actions.shape)}."
            )

        transition = torch.cat(
            [
                current_state,
                next_state,
                next_state - current_state,
            ],
            dim=-1,
        )
        spatial = self.transition_proj(transition)
        spatial = spatial.reshape(
            batch * steps,
            int(self.config.state_height),
            int(self.config.state_width),
            int(self.config.hidden_dim),
        ).permute(0, 3, 1, 2)
        for block in self.spatial_blocks:
            spatial = block(spatial)
        spatial_mean = spatial.mean(dim=(-2, -1))
        spatial_max = spatial.amax(dim=(-2, -1))
        action_embedding = self.action_encoder(actions).reshape(
            batch * steps,
            int(self.config.hidden_dim),
        )
        transition_embedding = self.transition_fusion(
            torch.cat([spatial_mean, spatial_max, action_embedding], dim=-1)
        ).reshape(batch, steps, int(self.config.hidden_dim))
        temporal, next_recurrent_state = self.temporal_model(
            transition_embedding,
            recurrent_state,
        )
        raw_components = self.component_head(temporal)
        component_scores = self.component_scores(raw_components)
        trajectory_components = self.aggregate_components(component_scores)
        trajectory_score = self.aggregate_trajectory_score(trajectory_components)
        output = {
            "raw_components": raw_components,
            "component_scores": component_scores,
            "trajectory_components": trajectory_components,
            "trajectory_score": trajectory_score,
            "recurrent_state": next_recurrent_state,
        }
        return output

    @staticmethod
    def component_scores(raw_components: torch.Tensor) -> torch.Tensor:
        if raw_components.shape[-1] != len(REWARD_COMPONENTS):
            raise ValueError(
                f"Expected {len(REWARD_COMPONENTS)} raw components, "
                f"got {raw_components.shape[-1]}."
            )
        # All heads predict violation logits and expose safety-oriented scores.
        return 1.0 - torch.sigmoid(raw_components)

    def aggregate_components(self, scores: torch.Tensor) -> torch.Tensor:
        return scores.amin(dim=1)

    def aggregate_trajectory_score(
        self,
        trajectory_components: torch.Tensor,
    ) -> torch.Tensor:
        return trajectory_components.prod(dim=-1)


def _focal_violation_loss(
    violation_logits: torch.Tensor,
    violation_target: torch.Tensor,
    *,
    positive_weight: float,
    gamma: float = 2.0,
) -> torch.Tensor:
    target = violation_target.float()
    bce = F.binary_cross_entropy_with_logits(
        violation_logits.float(),
        target,
        reduction="none",
    )
    probability = torch.sigmoid(violation_logits.float())
    probability_target = probability * target + (1.0 - probability) * (1.0 - target)
    focal = (1.0 - probability_target).pow(float(gamma))
    class_weight = torch.where(
        target > 0.5,
        torch.full_like(target, float(positive_weight)),
        torch.ones_like(target),
    )
    return bce * focal * class_weight


@torch.no_grad()
def _aggregate_trajectory_diagnostics(
    component_scores: torch.Tensor,
    step_target: torch.Tensor,
    step_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregate valid steps for diagnostics, never for reward optimization."""

    valid = step_mask > 0
    trajectory_mask = valid.any(dim=1)
    safe_fill = torch.ones_like(component_scores)
    trajectory_scores = torch.where(
        valid,
        component_scores,
        safe_fill,
    ).amin(dim=1)
    trajectory_target = torch.where(
        valid,
        step_target.float(),
        safe_fill,
    ).amin(dim=1)

    return (
        trajectory_scores,
        trajectory_target,
        trajectory_mask.float(),
    )


def _reward_component_losses(
    raw_components: torch.Tensor,
    component_scores: torch.Tensor,
    target: torch.Tensor,
    *,
    collision_positive_weight: float,
    offroad_positive_weight: float,
    ttc_positive_weight: float,
) -> torch.Tensor:
    """Compute the component-wise NC, DAC, and TTC losses."""

    losses = torch.zeros_like(component_scores.float())
    nc_error = F.smooth_l1_loss(
        component_scores[..., 0],
        target[..., 0].float(),
        reduction="none",
    )
    nc_weight = torch.where(
        target[..., 0] < 1.0,
        torch.full_like(nc_error, float(collision_positive_weight)),
        torch.ones_like(nc_error),
    )
    losses[..., 0] = nc_error * nc_weight
    losses[..., 1] = _focal_violation_loss(
        raw_components[..., 1],
        1.0 - target[..., 1],
        positive_weight=offroad_positive_weight,
    )
    losses[..., 2] = _focal_violation_loss(
        raw_components[..., 2],
        1.0 - target[..., 2],
        positive_weight=ttc_positive_weight,
    )
    return losses


def transition_reward_loss(
    prediction: Dict[str, torch.Tensor],
    *,
    step_target: torch.Tensor,
    step_mask: torch.Tensor,
    component_weights: Optional[Sequence[float]] = None,
    collision_positive_weight: float = 20.0,
    offroad_positive_weight: float = 10.0,
    ttc_positive_weight: float = 10.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Optimize masked per-step rewards; trajectory statistics are diagnostic."""
    raw = prediction["raw_components"]
    scores = prediction["component_scores"]
    if raw.shape != step_target.shape or step_mask.shape != step_target.shape:
        raise ValueError(
            "Reward step prediction/target/mask must share shape, got "
            f"{tuple(raw.shape)}, {tuple(step_target.shape)}, "
            f"{tuple(step_mask.shape)}."
        )

    losses = _reward_component_losses(
        raw,
        scores,
        step_target,
        collision_positive_weight=collision_positive_weight,
        offroad_positive_weight=offroad_positive_weight,
        ttc_positive_weight=ttc_positive_weight,
    )
    weights = losses.new_tensor(
        component_weights or [2.0, 1.5, 1.0]
    )
    weighted_mask = step_mask.float() * weights
    step_loss = (losses * weighted_mask).sum() / weighted_mask.sum().clamp_min(1.0)
    (
        trajectory_scores,
        trajectory_target,
        trajectory_mask,
    ) = _aggregate_trajectory_diagnostics(
        scores,
        step_target,
        step_mask,
    )
    metrics: Dict[str, torch.Tensor] = {
        "loss_reward_step": step_loss.detach(),
        "reward_trajectory_score_mean": trajectory_scores.prod(dim=-1)
        .detach()
        .float()
        .mean(),
    }
    # Keep the logging schema identical on every DDP rank.  A locally empty
    # component contributes a zero diagnostic (and has a zero valid fraction)
    # instead of removing its key from Lightning's epoch-level reducers.
    for index, name in enumerate(REWARD_COMPONENTS):
        valid = step_mask[..., index] > 0
        error = (
            scores[..., index].float() - step_target[..., index].float()
        ).abs()
        metrics[f"reward_mae_{name}"] = (
            error[valid].sum() / valid.sum().clamp_min(1)
        ).detach()

        trajectory_valid = trajectory_mask[..., index] > 0
        trajectory_error = (
            trajectory_scores[..., index].float()
            - trajectory_target[..., index].float()
        ).abs()
        metrics[f"reward_trajectory_mae_{name}"] = (
            trajectory_error[trajectory_valid].sum()
            / trajectory_valid.sum().clamp_min(1)
        ).detach()

    metrics["loss_reward"] = step_loss.detach()
    return step_loss, metrics
