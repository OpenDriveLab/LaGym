"""Shared configuration for NAVSIM world-model adaptation and planning."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal, Tuple

from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.common.maps.abstract_map import SemanticMapLayer
from nuplan.planning.simulation.trajectory.trajectory_sampling import (
    TrajectorySampling,
)

from navsim.agents.lagym.reward.model import (
    DinoRewardModelConfig,
)
from navsim.agents.lagym.planning.config import PlanningConfig
from navsim.agents.lagym.encoders.dino import DinoVersion
from navsim.agents.lagym.world_model.model import (
    DinoWorldModelConfig,
)


LaGymTask = Literal["world_model", "planning"]


BEV_SEMANTIC_CLASSES = {
    1: ("polygon", [SemanticMapLayer.LANE, SemanticMapLayer.INTERSECTION]),
    2: ("polygon", [SemanticMapLayer.WALKWAYS]),
    3: (
        "linestring",
        [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR],
    ),
    4: (
        "box",
        [
            TrackedObjectType.CZONE_SIGN,
            TrackedObjectType.BARRIER,
            TrackedObjectType.TRAFFIC_CONE,
            TrackedObjectType.GENERIC_OBJECT,
        ],
    ),
    5: ("box", [TrackedObjectType.VEHICLE]),
    6: ("box", [TrackedObjectType.PEDESTRIAN]),
}
BEV_SEMANTIC_CLASS_NAMES = (
    "background",
    "road",
    "walkway",
    "centerline",
    "static_object",
    "vehicle",
    "pedestrian",
)


def _default_trajectory_sampling() -> TrajectorySampling:
    return TrajectorySampling(time_horizon=4, interval_length=0.5)


@dataclass
class LaGymDataConfig:
    """NAVSIM tensors shared by world-model and planning agents."""

    trajectory_sampling: TrajectorySampling = field(
        default_factory=_default_trajectory_sampling
    )
    image_size: Tuple[int, int] = (224, 448)
    cameras: Tuple[str, ...] = ("cam_l0", "cam_f0", "cam_r0")
    front_camera: str = "cam_f0"
    context_frames: int = 4
    window_stride: int = 1
    max_windows_per_scenario: int = 0
    include_bev_targets: bool = False

    num_bev_classes: int = 7
    bev_pixel_width: int = 256
    bev_pixel_height: int = 128
    bev_pixel_size: float = 0.25
    lidar_to_ego_translation: Tuple[float, float, float] = (0.0, 0.0, 0.0)

    bev_semantic_classes = BEV_SEMANTIC_CLASSES

    def __post_init__(self) -> None:
        if self.context_frames <= 0:
            raise ValueError("context_frames must be positive.")
        if self.window_stride <= 0:
            raise ValueError("window_stride must be positive.")
        if not self.cameras:
            raise ValueError("At least one camera is required.")
        if self.front_camera not in self.cameras:
            raise ValueError(
                f"front_camera={self.front_camera!r} is not in cameras={self.cameras}."
            )

    @property
    def bev_semantic_frame(self) -> Tuple[int, int]:
        return (self.bev_pixel_height, self.bev_pixel_width)

    @property
    def bev_radius(self) -> float:
        return max(
            self.bev_pixel_height * self.bev_pixel_size,
            self.bev_pixel_width * self.bev_pixel_size / 2.0,
        )


@dataclass
class LaGymEncoderConfig:
    """Frozen vanilla DINO observation encoder settings."""

    dino_version: DinoVersion = "dino2"

    def __post_init__(self) -> None:
        if self.dino_version != "dino2":
            raise ValueError("dino_version must be 'dino2'.")


@dataclass
class WorldModelAdapterConfig:
    """DINO world-model architecture, component loading, and rollout settings."""

    checkpoint_path: str = ""
    freeze: bool = False
    detach_between_rollout_steps: bool = False
    dino: DinoWorldModelConfig = field(default_factory=DinoWorldModelConfig)

    @property
    def model_config(self) -> DinoWorldModelConfig:
        return self.dino

    @property
    def action_dim(self) -> int:
        return int(self.model_config.action_dim)


@dataclass
class WorldModelTrainingConfig:
    """DINO feature-prediction loss and optimization settings."""

    beta_cosine: float = 0.1
    beta_visual: float = 1.0

    # Keep the full-horizon one-step objective, and add a closed-loop rollout
    # spanning the complete eight-frame training horizon.  Each next context
    # state is sampled from either the DINO target or the model prediction.
    # Longer cached futures still fall back to non-overlapping blocks.
    rollout_steps: int = 8
    rollout_loss_weight: float = 1.0
    # Skip the rollout objective before this optimizer/global step. Validation
    # still evaluates free-running rollout regardless of this threshold.
    rollout_start_step: int = 0
    self_rollout_probability: float = 0.5
    # Number of optimizer/global steps over which self-context probability
    # ramps from zero to its target, starting at rollout_start_step.
    self_rollout_warmup_steps: int = 5000
    detach_self_rollout: bool = True

    # ReSim-style multi-interval latent-motion supervision on the rollout
    # sequence.  Keep the dataclass default off for backward compatibility;
    # the world-model training recipe enables it explicitly.
    dynamics_loss_weight: float = 0.0
    dynamics_max_interval: int = 4
    # Linearly ramp the DCL weight after rollout_start_step.  Zero applies the
    # full configured weight as soon as the rollout objective starts.
    dynamics_warmup_steps: int = 5000

    lr: float = 1e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 1000
    # Zero resolves the cosine horizon from Lightning's estimated optimizer
    # steps; a positive value remains available as a manual override.
    total_steps: int = 100000
    min_lr_ratio: float = 0.05

    def __post_init__(self) -> None:
        if self.rollout_steps < 0:
            raise ValueError("rollout_steps must be non-negative.")
        if self.rollout_loss_weight < 0.0:
            raise ValueError("rollout_loss_weight must be non-negative.")
        if self.rollout_start_step < 0:
            raise ValueError("rollout_start_step must be non-negative.")
        if not 0.0 <= self.self_rollout_probability <= 1.0:
            raise ValueError("self_rollout_probability must be in [0, 1].")
        if self.self_rollout_warmup_steps < 0:
            raise ValueError(
                "self_rollout_warmup_steps must be non-negative."
            )
        if (
            not math.isfinite(self.dynamics_loss_weight)
            or self.dynamics_loss_weight < 0.0
        ):
            raise ValueError(
                "dynamics_loss_weight must be finite and non-negative."
            )
        if self.dynamics_max_interval < 0:
            raise ValueError("dynamics_max_interval must be non-negative.")
        if self.dynamics_warmup_steps < 0:
            raise ValueError("dynamics_warmup_steps must be non-negative.")
        if self.warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative.")
        if self.total_steps < 0:
            raise ValueError(
                "total_steps must be zero (auto) or a positive integer."
            )
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("min_lr_ratio must be in [0, 1].")


@dataclass
class RewardCurriculumConfig:
    """Reward schedule and BEV-only gradient routing into shared geometry."""

    enabled: bool = False
    reward_ramp_start: float = 0.10
    reward_ramp_end: float = 0.35
    predicted_ramp_end: float = 0.65
    # BEV semantic -> geometry only; reward/gap gradients remain unscaled.
    # Static when disabled; with curriculum, decay from 1 to this value over
    # the predicted-state ramp. The default leaves all gradients unchanged.
    geometry_gradient_scale: float = 1.0

    def __post_init__(self) -> None:
        boundaries = (
            float(self.reward_ramp_start),
            float(self.reward_ramp_end),
            float(self.predicted_ramp_end),
        )
        if not all(math.isfinite(value) for value in boundaries):
            raise ValueError("Reward curriculum boundaries must be finite.")
        if not 0.0 <= boundaries[0] < boundaries[1] < boundaries[2] <= 1.0:
            raise ValueError(
                "Reward curriculum boundaries must satisfy "
                "0 <= reward_ramp_start < reward_ramp_end < "
                "predicted_ramp_end <= 1."
            )
        if (
            not math.isfinite(self.geometry_gradient_scale)
            or not 0.0 <= self.geometry_gradient_scale <= 1.0
        ):
            raise ValueError(
                "geometry_gradient_scale must be finite and in [0, 1]."
            )


@dataclass
class RewardValidationMetricsConfig:
    """Diagnostic-only subsets; these thresholds never change the losses."""

    enabled: bool = True
    low_score_threshold: float = 0.5
    high_score_threshold: float = 0.9
    risk_score_threshold: float = 0.5

    def __post_init__(self) -> None:
        for name in ("low_score_threshold", "high_score_threshold", "risk_score_threshold"):
            value = getattr(self, name)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and in [0,1].")
        if self.risk_score_threshold >= self.high_score_threshold:
            raise ValueError("risk_score_threshold must be smaller than high_score_threshold.")


@dataclass
class RewardTrainingConfig:
    """Optional Stage-C transition-reward training."""

    enabled: bool = False
    validation_metrics: RewardValidationMetricsConfig = field(default_factory=RewardValidationMetricsConfig)
    checkpoint_path: str = ""
    model: DinoRewardModelConfig = field(
        default_factory=DinoRewardModelConfig
    )
    curriculum: RewardCurriculumConfig = field(
        default_factory=RewardCurriculumConfig
    )
    predicted_state_mix: float = 0.5
    # D-path share of reward supervision. The remainder keeps the A/B mix.
    # Uses frozen-WM free rollouts along the cached, labelled actions.
    rollout_state_mix: float = 0.0
    detach_predicted_state: bool = True
    beta_reward: float = 1.0
    beta_bev_semantic: float = 0.0
    bev_semantic_predicted_mix: float = 0.5
    bev_uncovered_weight: float = 0.25
    # Opt-in auxiliaries: defaults preserve existing reward checkpoints/recipes.
    bev_vehicle_weight: float = 1.0
    bev_pedestrian_weight: float = 1.0
    collision_positive_weight: float = 20.0
    offroad_positive_weight: float = 10.0
    ttc_positive_weight: float = 10.0
    ttc_horizon_seconds: float = 1.0
    ttc_stopped_speed_threshold: float = 5e-3

    lr: float = 1e-4

    def __post_init__(self) -> None:
        if not 0.0 <= self.predicted_state_mix <= 1.0:
            raise ValueError("predicted_state_mix must be in [0, 1].")
        if not 0.0 <= self.rollout_state_mix <= 1.0:
            raise ValueError("rollout_state_mix must be in [0, 1].")
        if self.rollout_state_mix > 0:
            if not self.enabled or not self.detach_predicted_state:
                raise ValueError(
                    "rollout_state_mix requires reward.enabled=true and "
                    "detach_predicted_state=true."
                )
            if self.curriculum.enabled:
                raise ValueError(
                    "rollout_state_mix currently requires reward curriculum "
                    "disabled so the A/B/D weights remain explicit."
                )
        if not 0.0 <= self.bev_semantic_predicted_mix <= 1.0:
            raise ValueError("bev_semantic_predicted_mix must be in [0, 1].")
        if not math.isfinite(self.beta_reward) or self.beta_reward < 0.0:
            raise ValueError("beta_reward must be finite and non-negative.")
        if (
            not math.isfinite(self.beta_bev_semantic)
            or self.beta_bev_semantic < 0.0
        ):
            raise ValueError(
                "beta_bev_semantic must be finite and non-negative."
            )
        if not 0.0 <= self.bev_uncovered_weight <= 1.0:
            raise ValueError("bev_uncovered_weight must be in [0, 1].")
        for name in ("bev_vehicle_weight", "bev_pedestrian_weight"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if self.enabled and self.curriculum.enabled:
            if self.beta_bev_semantic <= 0.0:
                raise ValueError(
                    "Reward curriculum requires beta_bev_semantic > 0 so "
                    "BEV supervision anchors the shared geometry decoder."
                )
            if not self.detach_predicted_state:
                raise ValueError(
                    "Reward curriculum requires detach_predicted_state=true "
                    "so reward supervision cannot update the world model."
                )
        if min(
            self.collision_positive_weight,
            self.offroad_positive_weight,
            self.ttc_positive_weight,
        ) <= 0.0:
            raise ValueError("Reward positive weights must be positive.")
        if self.ttc_horizon_seconds <= 0:
            raise ValueError("ttc_horizon_seconds must be positive.")
        if self.ttc_stopped_speed_threshold < 0:
            raise ValueError(
                "ttc_stopped_speed_threshold must be non-negative."
            )


@dataclass
class GRPOTrainingConfig:
    """Tree or flat GRPO optimization over a two-stage diffusion policy."""

    enabled: bool = False
    advantage_mode: Literal["tree", "flat"] = "tree"
    first_stage_group_size: int = 8
    second_stage_group_size: int = 4

    num_policy_updates: int = 4
    advantage_epsilon: float = 1e-6
    first_stage_weight: float = 1.0
    second_stage_weight: float = 1.0
    reference_kl_weight: float = 1e-2
    gradient_clip_val: float = 1.0

    diffusion_sampling_eta: float = 1.0
    diffusion_initial_noise_scale: float = 1.0
    diffusion_min_sampling_std: float = 0.01
    diffusion_min_logprob_std: float = 0.1
    # Final transitions used by the DPPO loss; rollout noise spans the full chain.
    diffusion_train_denoising_steps: int = 1
    diffusion_denoising_discount: float = 1.0
    diffusion_clip_epsilon: float = 0.01

    lr: float = 1e-5
    weight_decay: float = 1e-4
    warmup_steps: int = 0
    total_steps: int = 10000
    min_lr_ratio: float = 0.1

    def __post_init__(self) -> None:
        if self.advantage_mode not in {"tree", "flat"}:
            raise ValueError("advantage_mode must be 'tree' or 'flat'.")
        if self.first_stage_group_size <= 1:
            raise ValueError("first_stage_group_size must be greater than one.")
        if self.second_stage_group_size <= 1:
            raise ValueError("second_stage_group_size must be greater than one.")
        if self.num_policy_updates <= 0:
            raise ValueError("num_policy_updates must be positive.")
        if self.advantage_epsilon <= 0.0:
            raise ValueError("advantage_epsilon must be positive.")
        loss_weights = (
            self.first_stage_weight,
            self.second_stage_weight,
        )
        if any(weight < 0.0 for weight in loss_weights):
            raise ValueError("GRPO stage weights must be non-negative.")
        if sum(loss_weights) <= 0.0:
            raise ValueError("At least one GRPO stage weight must be positive.")
        if self.reference_kl_weight < 0.0:
            raise ValueError("reference_kl_weight must be non-negative.")
        if self.gradient_clip_val < 0.0:
            raise ValueError("gradient_clip_val must be non-negative.")
        if not 0.0 <= self.diffusion_sampling_eta <= 1.0:
            raise ValueError("diffusion_sampling_eta must be in [0, 1].")
        if (
            not math.isfinite(self.diffusion_initial_noise_scale)
            or self.diffusion_initial_noise_scale <= 0.0
        ):
            raise ValueError(
                "diffusion_initial_noise_scale must be positive."
            )
        if (
            not math.isfinite(self.diffusion_min_sampling_std)
            or self.diffusion_min_sampling_std <= 0.0
        ):
            raise ValueError(
                "diffusion_min_sampling_std must be positive."
            )
        if (
            not math.isfinite(self.diffusion_min_logprob_std)
            or self.diffusion_min_logprob_std
            < self.diffusion_min_sampling_std
        ):
            raise ValueError(
                "diffusion_min_logprob_std must be at least "
                "diffusion_min_sampling_std."
            )
        if self.diffusion_train_denoising_steps <= 0:
            raise ValueError(
                "diffusion_train_denoising_steps must be positive."
            )
        if not 0.0 < self.diffusion_denoising_discount <= 1.0:
            raise ValueError(
                "diffusion_denoising_discount must be in (0, 1]."
            )
        if not 0.0 < self.diffusion_clip_epsilon < 1.0:
            raise ValueError("diffusion_clip_epsilon must be in (0, 1).")
        if self.lr <= 0.0:
            raise ValueError("GRPO lr must be positive.")
        if self.weight_decay < 0.0:
            raise ValueError("GRPO weight_decay must be non-negative.")
        if self.warmup_steps < 0:
            raise ValueError("GRPO warmup_steps must be non-negative.")
        if self.total_steps <= 0:
            raise ValueError("GRPO total_steps must be positive.")
        if not 0.0 <= self.min_lr_ratio <= 1.0:
            raise ValueError("GRPO min_lr_ratio must be in [0, 1].")


@dataclass
class LaGymSystemConfig:
    """Canonical configuration consumed by the three target LaGym agents."""

    task: LaGymTask = "planning"
    data: LaGymDataConfig = field(default_factory=LaGymDataConfig)
    encoder: LaGymEncoderConfig = field(default_factory=LaGymEncoderConfig)
    world_model: WorldModelAdapterConfig = field(
        default_factory=WorldModelAdapterConfig
    )
    world_model_training: WorldModelTrainingConfig = field(
        default_factory=WorldModelTrainingConfig
    )
    reward: RewardTrainingConfig = field(default_factory=RewardTrainingConfig)
    planning: PlanningConfig = field(default_factory=PlanningConfig)
    grpo: GRPOTrainingConfig = field(default_factory=GRPOTrainingConfig)

    def resolved_reward_model_config(
        self,
        *,
        dino_dim: int,
    ) -> DinoRewardModelConfig:
        resolved = self.reward.model.resolved(
            dino_dim=dino_dim,
            num_cameras=len(self.data.cameras),
            image_size=tuple(self.data.image_size),
            num_bev_classes=int(self.data.num_bev_classes),
            bev_height=int(self.data.bev_pixel_height),
            bev_width=int(self.data.bev_pixel_width),
            bev_x_max=(
                float(self.data.bev_pixel_height)
                * float(self.data.bev_pixel_size)
            ),
            bev_y_min=(
                -0.5
                * float(self.data.bev_pixel_width)
                * float(self.data.bev_pixel_size)
            ),
            bev_y_max=(
                0.5
                * float(self.data.bev_pixel_width)
                * float(self.data.bev_pixel_size)
            ),
        )

        return resolved

    def __post_init__(self) -> None:
        if self.task not in ("world_model", "planning"):
            raise ValueError(
                f"Unsupported task {self.task!r}; "
                "expected 'world_model' or 'planning'."
            )
        if self.reward.rollout_state_mix > 0 and not self.world_model.freeze:
            raise ValueError("Reward rollout supervision requires a frozen world model.")
        if self.grpo.enabled:
            if self.task != "planning":
                raise ValueError("GRPO requires task='planning'.")
            if self.planning.mode != "closed_loop":
                raise ValueError("GRPO requires closed-loop two-stage planning.")
            if not self.world_model.freeze:
                raise ValueError("GRPO requires a frozen world model.")
            if not self.reward.enabled:
                raise ValueError("GRPO requires reward.enabled=true.")
            if (
                self.grpo.diffusion_train_denoising_steps
                > self.planning.model.diffusion_inference_steps
            ):
                raise ValueError(
                    "diffusion_train_denoising_steps cannot exceed the "
                    "number of diffusion inference steps."
                )
