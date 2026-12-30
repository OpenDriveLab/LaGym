"""NAVSIM world-model and frozen-world-model reward training agent."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import numpy as np
import pytorch_lightning as pl
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.lagym.lagym_config import (
    BEV_SEMANTIC_CLASS_NAMES,
    LaGymSystemConfig,
)
from navsim.agents.lagym.lagym_features import (
    LaGymFeatureBuilder,
    WorldModelTargetBuilder,
    build_sensor_config,
)
from navsim.agents.lagym.common.spatial_state import (
    SpatialStateCalibration,
    SpatialStateSpec,
)
from navsim.agents.lagym.common.checkpoint_io import (
    load_checkpoint,
    load_world_model_checkpoint,
)
from navsim.agents.lagym.world_model.adapter import (
    build_observation_encoder,
    build_world_model_adapter,
    validate_observation_contract,
)
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)
from navsim.agents.lagym.encoders.dino import (
    MultiCameraDinoEncoder,
    get_dino_backbone_spec,
)
from navsim.agents.lagym.world_model.losses import (
    dynamics_consistency_loss,
    token_prediction_loss,
)
from navsim.agents.lagym.reward.losses import bev_semantic_loss
from navsim.agents.lagym.reward.metrics import BEVDiagnosticAccumulator, bev_target_histogram
from navsim.agents.lagym.reward.model import DinoRewardModel
from navsim.agents.lagym.reward.target_builder import WorldModelRewardTargetBuilder
from navsim.agents.lagym.reward.transition import (
    REWARD_COMPONENTS,
    transition_reward_loss,
)
from navsim.agents.lagym.reward.validation_metrics import LowRewardDiagnosticAccumulator
from navsim.agents.lagym.world_model.state import WorldModelState

logger = logging.getLogger(__name__)

REWARD_TARGET_KEYS = frozenset(
    {
        "lagym_reward_target",
        "lagym_reward_mask",
    }
)


@dataclass(frozen=True)
class RewardCurriculumState:
    """Resolved reward coefficients for one optimizer step."""

    progress: float
    beta_reward: float
    beta_bev_semantic: float
    predicted_state_mix: float
    bev_semantic_predicted_mix: float
    geometry_gradient_scale: float  # BEV semantic -> geometry, never reward.


class WorldModelAgent(AbstractAgent):
    """Train DINO dynamics or a reward model on NAVSIM data."""

    def __init__(
        self,
        config: LaGymSystemConfig,
        *,
        lr: Optional[float] = None,
        weight_decay: Optional[float] = None,
        checkpoint_path: Optional[str] = None,
    ) -> None:
        super().__init__(trajectory_sampling=config.data.trajectory_sampling)
        if config.task != "world_model":
            raise ValueError(
                "WorldModelAgent requires config.task='world_model'."
            )
        self._config = config
        self._checkpoint_path = checkpoint_path or None
        self._lr = float(
            config.world_model_training.lr if lr is None else lr
        )
        self._weight_decay = float(
            config.world_model_training.weight_decay
            if weight_decay is None
            else weight_decay
        )
        self.context_frames = int(config.data.context_frames)
        # Build world model
        self.world_model = build_world_model_adapter(
            config.world_model,
            load_checkpoint=False,
        )
        # Define other modules
        self.observation_encoder: Optional[MultiCameraDinoEncoder] = None

        self.reward_model: Optional[DinoRewardModel] = None
        if config.reward.enabled:
            self.reward_model = DinoRewardModel(
                config.resolved_reward_model_config(
                    dino_dim=int(self.world_model.model.d_dino)
                )
            )
        num_bev_classes = int(config.data.num_bev_classes)
        names = list(BEV_SEMANTIC_CLASS_NAMES[:num_bev_classes])
        names.extend(
            f"class_{index}"
            for index in range(len(names), num_bev_classes)
        )
        self._bev_class_names = tuple(names)
        self._bev_diagnostics_enabled = bool(
            config.reward.enabled
            and float(config.reward.beta_bev_semantic) > 0.0
        )
        self._active_epoch_metric_stage: Optional[str] = None
        validation_metrics = config.reward.validation_metrics
        self._low_reward_diagnostics_enabled = bool(config.reward.enabled and validation_metrics.enabled)
        self._low_reward_val = {
            branch: LowRewardDiagnosticAccumulator(
                low_score_threshold=validation_metrics.low_score_threshold,
                high_score_threshold=validation_metrics.high_score_threshold,
                risk_score_threshold=validation_metrics.risk_score_threshold,
            )
            for branch in (
                ("teacher", "predicted", "rollout")
                if config.reward.rollout_state_mix > 0 else ("teacher", "predicted")
            )
        }
        # Keep metric state outside registered buffers: DDP broadcasts module
        # buffers before forward and would overwrite rank-local epoch counts.
        self._bev_train_target_counts = torch.zeros(
            num_bev_classes,
            dtype=torch.long,
        )
        self._bev_val_teacher = BEVDiagnosticAccumulator(num_bev_classes)
        self._bev_val_predicted = BEVDiagnosticAccumulator(num_bev_classes)
        self._training_step = 0
        configured_total_steps = int(config.world_model_training.total_steps)
        self._scheduler_total_steps: Optional[int] = (
            configured_total_steps if configured_total_steps > 0 else None
        )
        self._resume_schedule_total_steps: Optional[int] = None
        self._initialized = False

    def name(self) -> str:
        return self.__class__.__name__

    def set_training_step(self, step: int) -> None:
        self._training_step = max(0, int(step))

    @staticmethod
    def _smoothstep(
        progress: float,
        start: float,
        end: float,
    ) -> float:
        """Interpolate smoothly from zero to one over a progress interval."""

        if progress <= start:
            return 0.0
        if progress >= end:
            return 1.0
        unit = (float(progress) - float(start)) / (float(end) - float(start))
        return unit * unit * (3.0 - 2.0 * unit)

    def _current_reward_curriculum(self) -> RewardCurriculumState:
        """Resolve the stateless reward curriculum at the current global step."""

        reward = self._config.reward
        curriculum = reward.curriculum
        if self.reward_model is None or not curriculum.enabled:
            return RewardCurriculumState(
                progress=1.0,
                beta_reward=float(reward.beta_reward),
                beta_bev_semantic=float(reward.beta_bev_semantic),
                predicted_state_mix=float(reward.predicted_state_mix),
                bev_semantic_predicted_mix=float(
                    reward.bev_semantic_predicted_mix
                ),
                geometry_gradient_scale=(
                    float(curriculum.geometry_gradient_scale)
                    if self.reward_model is not None else 1.0
                ),
            )
        if not self.training:
            return RewardCurriculumState(
                progress=1.0,
                beta_reward=float(reward.beta_reward),
                beta_bev_semantic=float(reward.beta_bev_semantic),
                predicted_state_mix=float(reward.predicted_state_mix),
                bev_semantic_predicted_mix=float(
                    reward.bev_semantic_predicted_mix
                ),
                geometry_gradient_scale=float(
                    curriculum.geometry_gradient_scale
                ),
            )
        total_steps = self._scheduler_total_steps
        if total_steps is None:
            raise RuntimeError(
                "Reward curriculum total_steps is unresolved. Attach the "
                "agent to AgentLightningModule or configure total_steps > 0."
            )
        progress = (
            1.0
            if int(total_steps) <= 1
            else float(self._training_step) / float(int(total_steps) - 1)
        )
        progress = float(np.clip(progress, 0.0, 1.0))
        reward_factor = self._smoothstep(
            progress,
            float(curriculum.reward_ramp_start),
            float(curriculum.reward_ramp_end),
        )
        predicted_factor = self._smoothstep(
            progress,
            float(curriculum.reward_ramp_end),
            float(curriculum.predicted_ramp_end),
        )
        return RewardCurriculumState(
            progress=progress,
            beta_reward=float(reward.beta_reward) * reward_factor,
            beta_bev_semantic=float(reward.beta_bev_semantic),
            predicted_state_mix=(
                float(reward.predicted_state_mix) * predicted_factor
            ),
            bev_semantic_predicted_mix=(
                float(reward.bev_semantic_predicted_mix) * predicted_factor
            ),
            geometry_gradient_scale=(
                1.0
                - (1.0 - float(curriculum.geometry_gradient_scale)) * predicted_factor
            ),
        )

    def _reward_curriculum_metadata(self) -> Dict[str, Any]:
        reward = self._config.reward
        metadata = {
            "objective": "step_only",
            # Same CLI key, different gradient source from older checkpoints.
            # Full resumes must not silently switch the training objective.
            "geometry_gradient_source": "bev_semantic",
            "schedule": asdict(reward.curriculum),
            "targets": {
                "beta_reward": float(reward.beta_reward),
                "beta_bev_semantic": float(reward.beta_bev_semantic),
                "predicted_state_mix": float(reward.predicted_state_mix),
                "bev_semantic_predicted_mix": float(
                    reward.bev_semantic_predicted_mix
                ),
                "detach_predicted_state": bool(
                    reward.detach_predicted_state
                ),
            },
        }
        # Only record optional auxiliary objectives when they are active.
        if reward.rollout_state_mix > 0:
            metadata["rollout_supervision"] = {
                "version": 1,
                "rollout_state_mix": float(reward.rollout_state_mix),
                "context_frames": self.context_frames,
                "window_stride": int(self._config.data.window_stride),
                "max_windows_per_scenario": int(self._config.data.max_windows_per_scenario),
                "state_source": "free_rollout_cached_actions",
                "bev_supervision": "teacher_and_single_step",
            }
        if reward.bev_vehicle_weight != 1.0 or reward.bev_pedestrian_weight != 1.0:
            metadata["bev_class_weights"] = {
                "bev_vehicle_weight": float(reward.bev_vehicle_weight),
                "bev_pedestrian_weight": float(reward.bev_pedestrian_weight),
            }
        return metadata

    def validate_checkpoint_metadata(
        self,
        checkpoint: Mapping[str, Any],
    ) -> None:
        """Reject full resumes that change reward objective, LR, or curriculum."""

        saved_total = checkpoint.get("lr_schedule_total_steps")
        if not isinstance(saved_total, int) or saved_total <= 0:
            raise RuntimeError(
                "Full Trainer resume checkpoint is missing a valid "
                "lr_schedule_total_steps value."
            )
        if (
            self._scheduler_total_steps is not None
            and self._scheduler_total_steps != int(saved_total)
        ):
            raise RuntimeError(
                "Cannot resume with a different total-step horizon: "
                f"saved={saved_total}, current={self._scheduler_total_steps}. "
                "The reward curriculum and LR schedule must remain continuous."
            )
        self._resume_schedule_total_steps = int(saved_total)

        saved = checkpoint.get("reward_curriculum_config")
        if self.reward_model is None:
            if saved is not None:
                raise RuntimeError(
                    "Cannot resume a reward-training checkpoint with the "
                    "reward model disabled in the current configuration."
                )
            return
        # Without metadata, even a static legacy run may have optimized a
        # trajectory loss. Never silently change its objective on full resume.
        expected = self._reward_curriculum_metadata()
        if not isinstance(saved, Mapping) or dict(saved) != expected:
            raise RuntimeError(
                "Cannot resume reward curriculum with different or missing "
                f"configuration: saved={saved}, expected={expected}. Use "
                "agent.config.reward.checkpoint_path for a warm start in a new run instead of a "
                "full Trainer resume when changing gradient routing."
            )

    def reset_epoch_metrics(self, stage: str) -> None:
        """Reset additive reward and BEV diagnostics for one epoch."""

        if stage not in {"train", "val"}:
            raise ValueError(f"Unsupported metric stage: {stage!r}.")
        self._active_epoch_metric_stage = stage
        if stage == "val" and getattr(self, "_low_reward_diagnostics_enabled", False):
            device = next(self.parameters()).device
            for accumulator in self._low_reward_val.values():
                accumulator.to(device).reset()
        if not self._bev_diagnostics_enabled:
            return
        device = next(self.parameters()).device
        self._bev_train_target_counts = self._bev_train_target_counts.to(device)
        self._bev_val_teacher.to(device)
        self._bev_val_predicted.to(device)
        if stage == "train":
            self._bev_train_target_counts.zero_()
        else:
            self._bev_val_teacher.reset()
            self._bev_val_predicted.reset()

    @staticmethod
    def _distributed_sum(value: torch.Tensor) -> torch.Tensor:
        return BEVDiagnosticAccumulator._distributed_sum(value)

    def _format_bev_diagnostic_metrics(
        self,
        metrics: Dict[str, torch.Tensor],
        *,
        branch: str,
    ) -> Dict[str, torch.Tensor]:
        output: Dict[str, torch.Tensor] = {}
        for name, value in metrics.items():
            if name.startswith("bev_target_fraction/"):
                class_name = name.removeprefix("bev_target_fraction/")
                output[f"reward/bev_target/fraction/{class_name}"] = value
                continue
            suffix = name.removeprefix("bev_")
            output[f"reward/bev_{branch}/{suffix}"] = value
            if branch == "predicted" and name in {
                "bev_pixel_acc",
                "bev_miou",
                "bev_foreground_miou",
            }:
                # Preserve the existing W&B keys while changing their
                # aggregation from a mean of batch ratios to exact epoch counts.
                output[f"reward/{name}"] = value
        return output

    @torch.no_grad()
    def compute_epoch_metrics(self, stage: str) -> Dict[str, torch.Tensor]:
        """Compute diagnostics from globally summed additive statistics."""

        if stage not in {"train", "val"}:
            raise ValueError(f"Unsupported metric stage: {stage!r}.")
        self._active_epoch_metric_stage = None
        output: Dict[str, torch.Tensor] = {}
        if stage == "val" and getattr(self, "_low_reward_diagnostics_enabled", False):
            branches = tuple(self._low_reward_val)
            statistics = self._distributed_sum(torch.stack([
                self._low_reward_val[branch].statistics for branch in branches
            ]))
            for branch, values in zip(branches, statistics):
                output.update({
                    f"reward/low_gt/{branch}/{key}": value
                    for key, value in LowRewardDiagnosticAccumulator.metrics_from_statistics(values).items()
                })
            settings = self._config.reward.validation_metrics
            output.update({
                f"reward/low_gt/{key}": statistics.new_tensor(float(getattr(settings, key)))
                for key in ("low_score_threshold", "high_score_threshold", "risk_score_threshold")
            })
        if not self._bev_diagnostics_enabled:
            return output
        if stage == "train":
            counts = self._distributed_sum(self._bev_train_target_counts)
            total = counts.sum()
            if total <= 0:
                return output
            fraction = counts.double() / total.double()
            output.update({
                f"reward/bev_target/fraction/{name}": fraction[index]
                for index, name in enumerate(self._bev_class_names)
            })
            return output

        teacher = self._bev_val_teacher.compute(
            class_names=self._bev_class_names,
            sync_dist=True,
        )
        predicted = self._bev_val_predicted.compute(
            class_names=self._bev_class_names,
            sync_dist=True,
        )
        output.update(self._format_bev_diagnostic_metrics(
            teacher,
            branch="teacher",
        ))
        output.update(
            self._format_bev_diagnostic_metrics(
                predicted,
                branch="predicted",
            )
        )
        return output

    @torch.no_grad()
    def _update_low_reward_diagnostics(self, prediction, windows, *, branch: str) -> None:
        if (
            getattr(self, "_low_reward_diagnostics_enabled", False)
            and getattr(self, "_active_epoch_metric_stage", None) == "val"
        ):
            self._low_reward_val[branch].update(
                prediction["component_scores"], windows["reward_target"], windows["reward_mask"],
            )

    @torch.no_grad()
    def _update_bev_diagnostics(
        self,
        teacher_logits: torch.Tensor,
        predicted_logits: torch.Tensor,
        target: torch.Tensor,
    ) -> None:
        """Accumulate only the additive statistics needed by the active stage."""

        if not self._bev_diagnostics_enabled:
            return
        if self._active_epoch_metric_stage == "train":
            self._bev_train_target_counts.add_(
                bev_target_histogram(
                    target,
                    num_classes=int(self._config.data.num_bev_classes),
                )
            )
        elif self._active_epoch_metric_stage == "val":
            self._bev_val_teacher.update(teacher_logits, target)
            self._bev_val_predicted.update(predicted_logits, target)

    def configure_training_schedule(self, trainer: pl.Trainer) -> None:
        """Resolve the LR horizon from config or the attached Trainer."""

        configured = int(self._config.world_model_training.total_steps)
        if configured > 0:
            self._scheduler_total_steps = configured
            source = "configured override"
        else:
            estimated_steps = float(trainer.estimated_stepping_batches)
            if (
                not math.isfinite(estimated_steps)
                or estimated_steps <= 0.0
                or not estimated_steps.is_integer()
            ):
                raise ValueError(
                    "Automatic world-model LR scheduling requires a finite, "
                    "positive Trainer estimated_stepping_batches value."
                )
            self._scheduler_total_steps = int(estimated_steps)
            source = "Trainer estimate"
        assert self._scheduler_total_steps is not None
        resume_total = getattr(self, "_resume_schedule_total_steps", None)
        if (
            resume_total is not None
            and int(resume_total) != self._scheduler_total_steps
        ):
            raise RuntimeError(
                "Cannot resume with a different total-step horizon: "
                f"saved={resume_total}, current={self._scheduler_total_steps}. "
                "The reward curriculum and LR schedule must remain continuous."
            )
        logger.info(
            "World-model LR schedule: total_steps=%d (%s), "
            "warmup_steps=%d, min_lr_ratio=%.4f",
            self._scheduler_total_steps,
            source,
            int(self._config.world_model_training.warmup_steps),
            float(self._config.world_model_training.min_lr_ratio),
        )
        if (
            int(self._config.world_model_training.warmup_steps)
            >= self._scheduler_total_steps
        ):
            logger.warning(
                "World-model warmup_steps (%d) is not smaller than the "
                "resolved LR total_steps (%d); cosine decay will not run.",
                int(self._config.world_model_training.warmup_steps),
                self._scheduler_total_steps,
            )

    def get_checkpoint_metadata(self) -> Dict[str, Any]:
        dino_version = self._config.encoder.dino_version
        dino_spec = get_dino_backbone_spec(dino_version)
        metadata = {
            "dino_version": dino_version,
            "dino_model": dino_spec.model_name,
            "dino_checkpoint": dino_spec.checkpoint_path,
            "model_config": asdict(self.world_model.model.config),
            "world_model_backend": self.world_model.backend,
        }
        if self._scheduler_total_steps is not None:
            metadata["lr_schedule_total_steps"] = self._scheduler_total_steps
        dino_checkpoint = Path(dino_spec.checkpoint_path)
        if dino_checkpoint.is_file():
            metadata["dino_checkpoint_size"] = dino_checkpoint.stat().st_size
        spatial_state_spec = self.reward_model.spatial_state_spec if self.reward_model is not None else None
        if spatial_state_spec is not None:
            metadata["spatial_state_spec"] = asdict(spatial_state_spec)
            metadata["reward_state_spec"] = (
                spatial_state_spec.reward_metadata()
            )
        if self.reward_model is not None:
            metadata["reward_validation_metrics"] = asdict(self._config.reward.validation_metrics)
            metadata["reward_model_config"] = asdict(
                self.reward_model.config
            )
            metadata["reward_curriculum_config"] = (
                self._reward_curriculum_metadata()
            )
        return metadata

    def _decode_reward_spatial_state(
        self,
        state: WorldModelState,
        *,
        calibration: SpatialStateCalibration,
        decode_semantic: bool = False,
        target_bev_shape: Optional[Tuple[int, int]] = None,
        bev_geometry_gradient_scale: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        if self.reward_model is None:
            raise RuntimeError("Reward model is disabled.")
        return self.reward_model.decode_state(
            state.visual_tokens,
            calibration=calibration,
            decode_semantic=decode_semantic,
            target_bev_shape=target_bev_shape,
            bev_geometry_gradient_scale=bev_geometry_gradient_scale,
        )

    def get_sensor_config(self) -> SensorConfig:
        return build_sensor_config(self._config, include_future=True)

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        return [LaGymFeatureBuilder(self._config)]

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        builders: List[AbstractTargetBuilder] = [
            WorldModelTargetBuilder(self._config)
        ]
        if self._config.reward.enabled:
            builders.append(WorldModelRewardTargetBuilder(self._config))
        return builders

    def initialize(self) -> None:
        if self._initialized:
            return
        device = next(self.world_model.parameters()).device
        self.observation_encoder = build_observation_encoder(
            self._config,
            device=device,
        )
        validate_observation_contract(
            self.world_model,
            self.observation_encoder,
        )

        if self._config.world_model.checkpoint_path:
            result = self.world_model.load_checkpoint()
            print(
                "[LaGym WM] loaded "
                f"{result.path}; loaded={result.loaded_keys} "
                f"skipped={result.skipped_keys}",
                flush=True,
            )
        if self._checkpoint_path:
            self._load_agent_checkpoint(self._checkpoint_path)
        if self.reward_model is not None and self._config.reward.checkpoint_path:
            if self._checkpoint_path:
                raise ValueError("Use reward.checkpoint_path for warm start or agent checkpoint for initialization, not both.")
            source = Path(self._config.reward.checkpoint_path)
            checkpoint = load_checkpoint(source)
            self.reward_model.load_reward_checkpoint(checkpoint)
            print(f"[LaGym reward] warm start {source}", flush=True)
        self._initialized = True

    def train(self, mode: bool = True) -> "WorldModelAgent":
        super().train(mode)
        if self._config.world_model.freeze:
            self.world_model.eval()
        encoder = self.observation_encoder
        if encoder is not None and not any(
            parameter.requires_grad for parameter in encoder.parameters()
        ):
            encoder.eval()
        return self

    def _load_agent_checkpoint(self, path: str) -> None:
        """Initialize WM/reward weights from a current Lightning checkpoint."""
        checkpoint = load_checkpoint(path)
        world_result = load_world_model_checkpoint(self.world_model.model, checkpoint)
        reward_count = 0
        if self.reward_model is not None:
            reward_result = self.reward_model.load_reward_checkpoint(checkpoint)
            reward_count = reward_result.loaded_keys
        print(
            f"[LaGym WM] loaded agent checkpoint {path}; "
            f"world_model={world_result.loaded_keys} reward_model={reward_count}",
            flush=True,
        )

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        encoder = self.observation_encoder
        if encoder is None:
            raise RuntimeError("Observation encoder is not initialized.")
        temporal_state = encoder(
            torch.cat(
                [
                    features["lagym_context_images"],
                    targets["lagym_future_images"],
                ],
                dim=1,
            ).float()
        )
        windows = self._make_windows(temporal_state, features, targets)
        context = WorldModelState(
            visual_tokens=windows["context_visual"],
        )
        prediction = self.world_model.predict_next(
            context,
            windows["action"],
        )
        return self._training_output(
            prediction,
            windows,
            temporal_state,
            targets,
        )

    def _training_output(
        self,
        prediction: WorldModelState,
        windows: Dict[str, Any],
        temporal_state: WorldModelState,
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        training = self._config.world_model_training
        visual_loss, visual_metrics = token_prediction_loss(
            prediction.visual_tokens,
            windows["target_visual"],
            beta_cosine=float(training.beta_cosine),
            token_weight=windows["window_valid_mask"][:, None].expand(
                -1,
                prediction.visual_tokens.shape[1],
            ),
        )
        (
            rollout_loss,
            dynamics_loss,
            rollout_metrics,
            rollout_enabled,
        ) = self._mixed_rollout_loss(
            temporal_state,
            targets,
            reference=visual_loss,
        )
        rollout_weight = float(training.rollout_loss_weight)
        if rollout_enabled:
            # Normalize by the sum of objective weights so enabling rollout
            # does not silently double the effective world-model loss scale.
            visual_objective = (
                visual_loss + rollout_weight * rollout_loss
            ) / (1.0 + rollout_weight)
        else:
            visual_objective = visual_loss
        dynamics_weight = (
            self._current_dynamics_loss_weight()
            if rollout_enabled
            else 0.0
        )
        weighted_dynamics_loss = dynamics_weight * dynamics_loss
        # DCL is added outside the one-step/rollout weight normalization so
        # its configured coefficient matches ReSim's lambda directly.
        visual_objective = visual_objective + weighted_dynamics_loss
        world_loss = float(training.beta_visual) * visual_objective
        curriculum = self._current_reward_curriculum()
        reward = self._reward_training_output(
            prediction,
            windows,
            reference=visual_loss,
            curriculum=curriculum,
        )
        rollout_mix = float(self._config.reward.rollout_state_mix)
        if rollout_mix > 0:
            d_loss, d_metrics = self._reward_rollout_loss(
                temporal_state, targets, windows,
                reference=visual_loss, curriculum=curriculum,
            )
            reward["metrics"]["reward/loss_original_paths"] = reward["loss"].detach()
            reward["loss"] = (1.0 - rollout_mix) * reward["loss"] + rollout_mix * d_loss
            reward["metrics"].update(d_metrics)
        weighted_reward_loss = curriculum.beta_reward * reward["loss"]
        weighted_bev_loss = (
            curriculum.beta_bev_semantic * reward["bev_loss"]
        )
        loss = world_loss + weighted_reward_loss + weighted_bev_loss

        output: Dict[str, torch.Tensor] = {
            "loss": loss,
            "loss_world": world_loss.detach(),
            "loss_visual": visual_loss.detach(),
            "loss_rollout": rollout_loss.detach(),
            "loss_dynamics": dynamics_loss.detach(),
            "loss_dynamics_weighted": weighted_dynamics_loss.detach(),
            "dynamics/weight": visual_loss.new_tensor(dynamics_weight),
            "dynamics/weighted_loss": weighted_dynamics_loss.detach(),
            "loss_reward": reward["loss"].detach(),
            "loss_reward_bev": reward["bev_loss"].detach(),
            "loss_reward_weighted": weighted_reward_loss.detach(),
            "loss_reward_bev_weighted": weighted_bev_loss.detach(),
            "reward/loss_bev_teacher": reward["bev_teacher_loss"].detach(),
            "reward/loss_bev_predicted": reward["bev_predicted_loss"].detach(),
            **{
                f"visual/{key}": value.detach()
                for key, value in visual_metrics.items()
            },
            **{
                key: value.detach()
                for key, value in rollout_metrics.items()
            },
            **{
                key: value.detach()
                for key, value in reward["metrics"].items()
            },
        }
        if self.reward_model is not None:
            output.update(
                {
                    "reward/curriculum_progress": visual_loss.new_tensor(
                        curriculum.progress
                    ),
                    "reward/curriculum_beta_reward": visual_loss.new_tensor(
                        curriculum.beta_reward
                    ),
                    "reward/curriculum_beta_bev": visual_loss.new_tensor(
                        curriculum.beta_bev_semantic
                    ),
                    "reward/curriculum_predicted_state_mix": (
                        visual_loss.new_tensor(curriculum.predicted_state_mix)
                    ),
                    "reward/curriculum_bev_predicted_mix": (
                        visual_loss.new_tensor(
                            curriculum.bev_semantic_predicted_mix
                        )
                    ),
                    "reward/bev_geometry_gradient_scale": (
                        visual_loss.new_tensor(
                            curriculum.geometry_gradient_scale
                        )
                    ),
                }
            )
        if reward["prediction"] is not None:
            output["reward/trajectory_score_pred"] = reward["prediction"][
                "trajectory_score"
            ].detach().mean()
        return output

    def _mixed_rollout_loss(
        self,
        state: WorldModelState,
        targets: Dict[str, torch.Tensor],
        *,
        reference: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
        bool,
    ]:
        """Train on contexts containing a scheduled mix of GT and predictions.

        The cached future is divided into non-overlapping K-step blocks.  Each
        block starts from a ground-truth context, while transitions inside the
        block independently choose one whole predicted or ground-truth state
        per sample.  This bounds compute and graph depth while covering the
        complete cached future horizon.
        """

        training = self._config.world_model_training
        configured_steps = int(training.rollout_steps)
        if not self._rollout_objective_enabled(
            configured_steps=configured_steps,
            rollout_loss_weight=float(training.rollout_loss_weight),
            dynamics_loss_weight=float(training.dynamics_loss_weight),
            dynamics_max_interval=int(training.dynamics_max_interval),
            rollout_start_step=int(training.rollout_start_step),
        ):
            zero = reference.new_zeros(())
            return (
                zero,
                zero,
                {
                    "rollout/self_probability": zero,
                    "rollout/self_fraction": zero,
                    "dynamics/loss": zero,
                    "dynamics/k_eff": zero,
                },
                False,
            )

        visual = state.visual_tokens
        if visual.ndim != 4:
            raise ValueError(
                "Mixed rollout expects visual state [B,T,N,D], got "
                f"{tuple(visual.shape)}."
            )
        batch, total_frames, visual_tokens, visual_dim = visual.shape
        future_frames = int(targets["lagym_future_images"].shape[1])
        if future_frames <= 0:
            raise ValueError("Mixed rollout requires at least one future frame.")
        if total_frames < self.context_frames + future_frames:
            raise ValueError(
                "Encoded visual sequence is shorter than context plus future: "
                f"{total_frames} < {self.context_frames + future_frames}."
            )

        future_valid = targets["lagym_future_valid_mask"].bool()
        expected_mask_shape = (batch, future_frames)
        if tuple(future_valid.shape) != expected_mask_shape:
            raise ValueError(
                f"Expected lagym_future_valid_mask {expected_mask_shape}, "
                f"got {tuple(future_valid.shape)}."
            )
        actions = targets["lagym_actions"]
        expected_actions = self.context_frames - 1 + future_frames
        if actions.ndim != 3 or actions.shape[0] != batch:
            raise ValueError(
                "Expected lagym_actions [B,T,A], got "
                f"{tuple(actions.shape)}."
            )
        if actions.shape[1] < expected_actions:
            raise ValueError(
                "lagym_actions is shorter than context transitions plus "
                f"future: {actions.shape[1]} < {expected_actions}."
            )

        rollout_steps = min(configured_steps, future_frames)
        block_starts = torch.arange(
            0,
            future_frames,
            rollout_steps,
            device=visual.device,
        )
        num_blocks = int(block_starts.numel())
        horizon = torch.arange(rollout_steps, device=visual.device)
        raw_future_indices = block_starts[:, None] + horizon[None, :]
        index_in_bounds = raw_future_indices < future_frames
        safe_future_indices = raw_future_indices.clamp_max(future_frames - 1)

        context_visual = torch.stack(
            [
                visual[
                    :,
                    int(start) : int(start) + self.context_frames,
                ]
                for start in block_starts.tolist()
            ],
            dim=1,
        ).reshape(
            batch * num_blocks,
            self.context_frames,
            visual_tokens,
            visual_dim,
        )
        target_visual = visual[
            :, self.context_frames + safe_future_indices
        ].reshape(
            batch * num_blocks,
            rollout_steps,
            visual_tokens,
            visual_dim,
        )
        rollout_actions = actions[
            :, self.context_frames - 1 + safe_future_indices
        ].reshape(
            batch * num_blocks,
            rollout_steps,
            actions.shape[-1],
        )
        rollout_valid = (
            future_valid[:, safe_future_indices]
            & index_in_bounds[None, :, :]
        ).reshape(batch * num_blocks, rollout_steps)

        probability = self._current_self_rollout_probability()
        detach_prediction = bool(training.detach_self_rollout)
        predictions = []
        self_used = reference.new_zeros(())
        self_eligible = reference.new_zeros(())
        context = WorldModelState(visual_tokens=context_visual)

        for step in range(rollout_steps):
            prediction = self.world_model.predict_next(
                context,
                rollout_actions[:, step],
            )
            predictions.append(prediction.visual_tokens)
            if step + 1 >= rollout_steps:
                continue

            next_valid = rollout_valid[:, step + 1]
            if probability <= 0.0:
                use_self = torch.zeros_like(next_valid)
            elif probability >= 1.0:
                use_self = next_valid
            else:
                use_self = (
                    torch.rand(
                        next_valid.shape,
                        device=next_valid.device,
                    )
                    < probability
                ) & next_valid

            predicted_input = prediction.visual_tokens
            if detach_prediction:
                predicted_input = predicted_input.detach()
            ground_truth_input = target_visual[:, step].detach()
            next_input = torch.where(
                use_self[:, None, None],
                predicted_input,
                ground_truth_input,
            )
            context = WorldModelState(
                visual_tokens=torch.cat(
                    [context.visual_tokens[:, 1:], next_input[:, None]],
                    dim=1,
                )
            )
            self_used = self_used + use_self.float().sum()
            self_eligible = self_eligible + next_valid.float().sum()

        prediction_sequence = torch.stack(predictions, dim=1)
        token_weight = rollout_valid[:, :, None].expand(
            -1,
            -1,
            visual_tokens,
        )
        rollout_loss, aggregate_metrics = token_prediction_loss(
            prediction_sequence.reshape(
                batch * num_blocks * rollout_steps,
                visual_tokens,
                visual_dim,
            ),
            target_visual.reshape(
                batch * num_blocks * rollout_steps,
                visual_tokens,
                visual_dim,
            ),
            beta_cosine=float(training.beta_cosine),
            token_weight=token_weight.reshape(
                batch * num_blocks * rollout_steps,
                visual_tokens,
            ),
        )
        if (
            float(training.dynamics_loss_weight) > 0.0
            and int(training.dynamics_max_interval) > 0
        ):
            dynamics_loss, dynamics_metrics = dynamics_consistency_loss(
                prediction_sequence,
                target_visual,
                valid_mask=rollout_valid,
                max_interval=int(training.dynamics_max_interval),
            )
        else:
            dynamics_loss = prediction_sequence.sum() * 0.0
            dynamics_metrics = {
                "loss": dynamics_loss.detach(),
                "k_eff": dynamics_loss.detach(),
            }
        metrics: Dict[str, torch.Tensor] = {
            f"rollout/{key}": value
            for key, value in aggregate_metrics.items()
        }
        metrics.update(
            {
                f"dynamics/{key}": value
                for key, value in dynamics_metrics.items()
            }
        )
        metrics.update(
            {
                "rollout/self_probability": reference.new_tensor(
                    probability
                ),
                "rollout/self_fraction": self_used
                / self_eligible.clamp_min(1.0),
                "rollout/valid_fraction": rollout_valid.float().mean(),
                "rollout/blocks": reference.new_tensor(float(num_blocks)),
                "rollout/steps": reference.new_tensor(
                    float(rollout_steps)
                ),
            }
        )
        for step in range(rollout_steps):
            step_loss, _ = token_prediction_loss(
                prediction_sequence[:, step],
                target_visual[:, step],
                beta_cosine=float(training.beta_cosine),
                token_weight=rollout_valid[:, step, None].expand(
                    -1,
                    visual_tokens,
                ),
            )
            metrics[f"rollout/loss_h{step + 1}"] = step_loss.detach()
            metrics[f"rollout/valid_fraction_h{step + 1}"] = (
                rollout_valid[:, step].float().mean()
            )
        return rollout_loss, dynamics_loss, metrics, True

    def _rollout_objective_enabled(
        self,
        *,
        configured_steps: int,
        rollout_loss_weight: float,
        dynamics_loss_weight: float,
        dynamics_max_interval: int,
        rollout_start_step: int,
    ) -> bool:
        configured = (
            configured_steps > 0
            and (
                rollout_loss_weight > 0.0
                or (
                    dynamics_loss_weight > 0.0
                    and dynamics_max_interval > 0
                )
            )
            and not self._config.world_model.freeze
        )
        if not configured:
            return False
        return not self.training or self._training_step >= rollout_start_step

    def _current_self_rollout_probability(self) -> float:
        """Return post-burn-in train probability and free-running eval probability."""

        if not self.training:
            return 1.0
        training = self._config.world_model_training
        target = float(training.self_rollout_probability)
        warmup_steps = int(training.self_rollout_warmup_steps)
        if warmup_steps <= 0:
            return target
        steps_since_rollout_start = max(
            0,
            self._training_step - int(training.rollout_start_step),
        )
        progress = min(
            1.0,
            float(steps_since_rollout_start) / float(warmup_steps),
        )
        return target * progress

    def _current_dynamics_loss_weight(self) -> float:
        """Return the linearly warmed ReSim DCL coefficient."""

        training = self._config.world_model_training
        target = float(training.dynamics_loss_weight)
        if not self.training:
            return target
        warmup_steps = int(training.dynamics_warmup_steps)
        if warmup_steps <= 0:
            return target
        steps_since_rollout_start = max(
            0,
            self._training_step - int(training.rollout_start_step),
        )
        progress = min(
            1.0,
            float(steps_since_rollout_start) / float(warmup_steps),
        )
        return target * progress

    def _reward_training_output(
        self,
        prediction: WorldModelState,
        windows: Dict[str, Any],
        *,
        reference: torch.Tensor,
        curriculum: RewardCurriculumState,
    ) -> Dict[str, Any]:
        zero = reference.new_zeros(())
        result: Dict[str, Any] = {
            "loss": zero,
            "bev_loss": zero,
            "bev_teacher_loss": zero,
            "bev_predicted_loss": zero,
            "bev_logits": None,
            "metrics": {},
            "prediction": None,
        }
        if self.reward_model is None:
            return result

        reward_state = (
            prediction.detach()
            if self._config.reward.detach_predicted_state
            else prediction
        )
        decode_semantic = self._config.reward.beta_bev_semantic > 0.0
        target_bev_shape = (
            tuple(windows["bev_target"].shape[-2:])
            if decode_semantic
            else None
        )
        current_decoded = self.reward_model.decode_state(
            windows["current_reward_visual"],
            calibration=windows["reward_calibration"],
        )
        target_decoded = self.reward_model.decode_state(
            windows["target_reward_visual"],
            calibration=windows["reward_calibration"],
            decode_semantic=decode_semantic,
            target_bev_shape=target_bev_shape,
            bev_geometry_gradient_scale=curriculum.geometry_gradient_scale,
        )
        predicted_decoded = self._decode_reward_spatial_state(
            reward_state,
            calibration=windows["target_reward_calibration"],
            decode_semantic=decode_semantic,
            target_bev_shape=target_bev_shape,
            bev_geometry_gradient_scale=curriculum.geometry_gradient_scale,
        )
        result["loss"], result["metrics"], result["prediction"] = (
            self._reward_loss(
                windows,
                current_decoded["state_tokens"],
                target_decoded["state_tokens"],
                predicted_decoded["state_tokens"],
                curriculum=curriculum,
            )
        )
        result["metrics"].update(self._reward_target_metrics(windows))
        if not decode_semantic:
            return result

        valid = windows["window_valid_mask"].bool()
        result["bev_logits"] = predicted_decoded["bev_logits"]
        if not valid.any():
            return result

        teacher_logits = target_decoded["bev_logits"].flatten(0, 1)
        teacher_coverage = target_decoded["geometry_coverage"].flatten(0, 1)
        uncovered_weight = float(self._config.reward.bev_uncovered_weight)
        class_weights = self._reward_bev_class_weights(teacher_logits)
        result["bev_teacher_loss"] = bev_semantic_loss(
            teacher_logits[valid][:, None],
            windows["bev_target"][valid][:, None],
            visibility=teacher_coverage[valid][:, None],
            uncovered_weight=uncovered_weight,
            class_weights=class_weights,
        )
        result["bev_predicted_loss"] = bev_semantic_loss(
            result["bev_logits"][valid][:, None],
            windows["bev_target"][valid][:, None],
            visibility=predicted_decoded["geometry_coverage"][valid][:, None],
            uncovered_weight=uncovered_weight,
            class_weights=class_weights,
        )
        mix = curriculum.bev_semantic_predicted_mix
        result["bev_loss"] = (
            (1.0 - mix) * result["bev_teacher_loss"]
            + mix * result["bev_predicted_loss"]
        )
        self._update_bev_diagnostics(
            teacher_logits[valid][:, None],
            result["bev_logits"][valid][:, None],
            windows["bev_target"][valid][:, None],
        )
        return result

    def _reward_rollout_loss(
        self,
        temporal_state: WorldModelState,
        targets: Dict[str, torch.Tensor],
        windows: Dict[str, Any],
        *,
        reference: torch.Tensor,
        curriculum: RewardCurriculumState,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Supervise continuous predicted-current -> predicted-next transitions.

        Only the initial real history enters the WM. Cached actions and labels
        describe the same trajectory; no new candidate trajectory is sampled.
        The GRU sees every intervening step even when loss windows are sparse.
        """
        if self.reward_model is None or not self._config.world_model.freeze:
            raise ValueError("Reward rollout supervision requires reward and a frozen WM.")
        visual = temporal_state.visual_tokens
        indices = tuple(windows["reward_future_indices"])
        future_frames = int(targets["lagym_future_images"].shape[1])
        if (not indices or indices[0] < 0 or indices[-1] >= future_frames
                or any(b <= a for a, b in zip(indices, indices[1:]))):
            raise ValueError("Reward rollout windows must be ordered cached future indices.")
        horizon = indices[-1] + 1
        action_start = self.context_frames - 1
        actions = targets["lagym_actions"][:, action_start:action_start + horizon].detach()
        if (visual.ndim != 4 or visual.shape[1] < self.context_frames
                or actions.ndim != 3 or actions.shape[:2] != (visual.shape[0], horizon)):
            raise ValueError("Reward rollout requires complete initial history and cached actions.")
        self.world_model.eval()
        # no_grad (not inference_mode): the resulting features are inputs to a
        # trainable decoder and therefore may be saved for its backward pass.
        with torch.no_grad():
            predicted = self.world_model.rollout(
                WorldModelState(visual_tokens=visual[:, :self.context_frames].detach()),
                actions,
                context_window=self.context_frames,
                detach_between_steps=True,
            ).visual_tokens
        expected_shape = (visual.shape[0], horizon, *visual.shape[-2:])
        if tuple(predicted.shape) != expected_shape:
            raise ValueError(f"Expected reward rollout {expected_shape}, got {tuple(predicted.shape)}.")
        # Decode each state once, sharing its representation between adjacent
        # transitions. Future recorded features never enter this D path.
        sequence = torch.cat(
            (visual[:, self.context_frames - 1:self.context_frames].detach(), predicted.detach()),
            dim=1,
        )
        state = self.reward_model.decode_state(
            sequence, calibration=windows["reward_calibration"], decode_semantic=False,
        )["state_tokens"]
        prediction = self.reward_model(state[:, :-1], state[:, 1:], actions)
        selected = torch.tensor(indices, device=actions.device, dtype=torch.long)
        step_prediction = {
            key: prediction[key].index_select(1, selected)
            for key in ("raw_components", "component_scores")
        }
        # Keep each label's own validity mask, including fractional TTC
        # coverage. Image validity must not suppress an available reward label.
        loss, metrics = self._single_reward_loss(step_prediction, windows)
        self._update_low_reward_diagnostics(step_prediction, windows, branch="rollout")
        mix = float(self._config.reward.rollout_state_mix)
        output = {f"reward/rollout_{key}": value for key, value in metrics.items()}
        output.update({
            "reward/loss_rollout_state": loss.detach(),
            "reward/rollout_steps": reference.new_tensor(float(horizon)),
            "reward/path_weight_a": reference.new_tensor((1.0 - mix) * (1.0 - curriculum.predicted_state_mix)),
            "reward/path_weight_b": reference.new_tensor((1.0 - mix) * curriculum.predicted_state_mix),
            "reward/path_weight_d": reference.new_tensor(mix),
        })
        return loss, output

    def _reward_bev_class_weights(self, logits: torch.Tensor) -> Optional[torch.Tensor]:
        reward = self._config.reward
        if reward.bev_vehicle_weight == 1.0 and reward.bev_pedestrian_weight == 1.0:
            return None
        classes = int(self._config.data.num_bev_classes)
        if classes != len(BEV_SEMANTIC_CLASS_NAMES):
            raise ValueError("Vehicle/pedestrian weights require the canonical seven-class BEV labels.")
        weights = logits.new_ones(classes, dtype=torch.float32)
        weights[BEV_SEMANTIC_CLASS_NAMES.index("vehicle")] = reward.bev_vehicle_weight
        weights[BEV_SEMANTIC_CLASS_NAMES.index("pedestrian")] = reward.bev_pedestrian_weight
        return weights

    def _make_windows(
        self,
        state: WorldModelState,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Dict[str, Any]:
        visual = state.visual_tokens
        batch, total_frames = visual.shape[:2]
        future_frames = int(targets["lagym_future_images"].shape[1])
        target_indices = list(
            range(
                self.context_frames,
                self.context_frames + future_frames,
                int(self._config.data.window_stride),
            )
        )
        max_windows = int(self._config.data.max_windows_per_scenario)
        if max_windows > 0:
            target_indices = target_indices[:max_windows]
        if not target_indices:
            raise ValueError("No valid NAVSIM world-model temporal windows.")
        if target_indices[-1] >= total_frames:
            raise ValueError("Future images are shorter than the selected windows.")

        windows = len(target_indices)
        context_visual = torch.stack(
            [
                visual[:, index - self.context_frames : index]
                for index in target_indices
            ],
            dim=1,
        )
        target_visual = visual[:, target_indices]
        action = targets["lagym_actions"][
            :, [index - 1 for index in target_indices]
        ]
        future_indices = [
            index - self.context_frames for index in target_indices
        ]
        future_valid_mask = targets["lagym_future_valid_mask"].bool()
        expected_mask_shape = (batch, future_frames)
        if tuple(future_valid_mask.shape) != expected_mask_shape:
            raise ValueError(
                f"Expected lagym_future_valid_mask {expected_mask_shape}, "
                f"got {tuple(future_valid_mask.shape)}."
            )
        window_valid_mask = future_valid_mask[:, future_indices]
        visual_tokens, visual_dim = target_visual.shape[-2:]
        output: Dict[str, Any] = {
            "num_windows": windows,
            "window_valid_mask": window_valid_mask.reshape(batch * windows),
            "context_visual": context_visual.reshape(
                batch * windows,
                self.context_frames,
                visual_tokens,
                visual_dim,
            ),
            "target_visual": target_visual.reshape(
                batch * windows,
                visual_tokens,
                visual_dim,
            ),
            "action": action.reshape(batch * windows, action.shape[-1]),
        }
        if "lagym_future_bev" in targets:
            bev_target = targets["lagym_future_bev"][:, future_indices]
            output["bev_target"] = bev_target.reshape(
                batch * windows,
                *bev_target.shape[-2:],
            )
        if self.reward_model is not None:
            output.update(
                self._make_reward_windows(
                    visual=visual,
                    target_visual=target_visual,
                    action=action,
                    features=features,
                    targets=targets,
                    target_indices=target_indices,
                    future_indices=future_indices,
                    windows=windows,
                )
            )
        return output

    def _make_reward_windows(
        self,
        *,
        visual: torch.Tensor,
        target_visual: torch.Tensor,
        action: torch.Tensor,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        target_indices: List[int],
        future_indices: List[int],
        windows: int,
    ) -> Dict[str, Any]:
        self._require_reward_targets(targets)
        if (
            self._config.reward.beta_bev_semantic > 0.0
            and "lagym_future_bev" not in targets
        ):
            raise KeyError(
                "Reward BEV supervision requires lagym_future_bev."
            )
        calibration = SpatialStateCalibration(
            camera_intrinsics=features["lagym_context_intrinsics"][
                :, -1
            ].float(),
            camera_to_ego=features["lagym_context_camera_to_ego"][
                :, -1
            ].float(),
        )
        output = {
            "reward_future_indices": tuple(future_indices),
            "current_reward_visual": visual[
                :, [index - 1 for index in target_indices]
            ],
            "target_reward_visual": target_visual,
            "actions": action,
            "reward_calibration": calibration,
            "target_reward_calibration": calibration.repeat_interleave(
                windows
            ),
            "reward_target": targets["lagym_reward_target"][
                :, future_indices
            ],
            "reward_mask": targets["lagym_reward_mask"][:, future_indices],
        }
        return output


    @staticmethod
    def _require_reward_targets(
        targets: Dict[str, torch.Tensor],
    ) -> None:
        present = REWARD_TARGET_KEYS.intersection(targets)
        if not present:
            raise ValueError(
                "Reward training is enabled, but the cached target does not "
                "contain reward labels. Rebuild the cache with reward.enabled=true "
                "or disable reward training."
            )
        missing = REWARD_TARGET_KEYS.difference(targets)
        if missing:
            raise KeyError(
                "Cached reward target is incomplete; missing keys: "
                + ", ".join(sorted(missing))
            )
        expected_components = len(REWARD_COMPONENTS)
        for key in REWARD_TARGET_KEYS:
            value = targets[key]
            if value.ndim < 2 or value.shape[-1] != expected_components:
                raise ValueError(
                    f"Cached {key} must end with {expected_components} "
                    f"NC/DAC/TTC components, got {tuple(value.shape)}. "
                    "Rebuild the reward cache with the current code."
                )

    def _reward_loss(
        self,
        windows: Dict[str, Any],
        current_reward_state: torch.Tensor,
        target_reward_state: torch.Tensor,
        predicted_reward_state_flat: torch.Tensor,
        *,
        curriculum: RewardCurriculumState,
    ) -> Tuple[
        torch.Tensor,
        Dict[str, torch.Tensor],
        Optional[Dict[str, torch.Tensor]],
    ]:
        if self.reward_model is None:
            raise RuntimeError("Reward model is disabled.")
        batch, steps = current_reward_state.shape[:2]
        predicted_reward_state = predicted_reward_state_flat.reshape(
            batch,
            steps,
            *predicted_reward_state_flat.shape[-2:],
        )
        mix = curriculum.predicted_state_mix

        teacher_prediction = self.reward_model(
            current_reward_state,
            target_reward_state,
            windows["actions"],
        )
        teacher_loss, teacher_metrics = self._single_reward_loss(
            teacher_prediction,
            windows,
        )
        self._update_low_reward_diagnostics(teacher_prediction, windows, branch="teacher")
        collect_predicted_metrics = (
            getattr(self, "_low_reward_diagnostics_enabled", False)
            and getattr(self, "_active_epoch_metric_stage", None) == "val"
        )
        if mix <= 0 and not collect_predicted_metrics:
            metrics = {
                "reward/loss_teacher": teacher_loss.detach(),
                **{
                    f"reward/teacher_{key}": value
                    for key, value in teacher_metrics.items()
                },
            }
            return teacher_loss, metrics, None

        predicted_prediction = self.reward_model(
            current_reward_state,
            predicted_reward_state,
            windows["actions"],
        )
        predicted_loss, predicted_metrics = self._single_reward_loss(
            predicted_prediction,
            windows,
        )
        self._update_low_reward_diagnostics(predicted_prediction, windows, branch="predicted")
        total = (1.0 - mix) * teacher_loss + mix * predicted_loss
        metrics = {
            "reward/loss_teacher": teacher_loss.detach(),
            "reward/loss_predicted_state": predicted_loss.detach(),
            **{
                f"reward/teacher_{key}": value
                for key, value in teacher_metrics.items()
            },
            **{
                f"reward/predicted_{key}": value
                for key, value in predicted_metrics.items()
            },
        }
        return total, metrics, predicted_prediction

    @staticmethod
    def _reward_target_metrics(
        windows: Dict[str, Any],
    ) -> Dict[str, torch.Tensor]:
        target = windows["reward_target"].float()
        mask = windows["reward_mask"].float()
        metrics = {}
        for index, name in enumerate(REWARD_COMPONENTS):
            valid = mask[..., index]
            denominator = valid.sum().clamp_min(1.0)
            metrics[f"reward/target_{name}_mean"] = (
                target[..., index] * valid
            ).sum().div(denominator).detach()
            metrics[f"reward/target_{name}_valid_fraction"] = (
                valid.mean().detach()
            )
        metrics["reward/target_collision_rate"] = (
            (1.0 - target[..., 0]) * mask[..., 0]
        ).sum().div(mask[..., 0].sum().clamp_min(1.0)).detach()
        metrics["reward/target_offroad_rate"] = (
            (1.0 - target[..., 1]) * mask[..., 1]
        ).sum().div(mask[..., 1].sum().clamp_min(1.0)).detach()
        metrics["reward/target_ttc_violation_rate"] = (
            (1.0 - target[..., 2]) * mask[..., 2]
        ).sum().div(mask[..., 2].sum().clamp_min(1.0)).detach()
        return metrics

    def _single_reward_loss(
        self,
        prediction: Dict[str, torch.Tensor],
        windows: Dict[str, Any],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        reward = self._config.reward
        loss, metrics = transition_reward_loss(
            prediction,
            step_target=windows["reward_target"],
            step_mask=windows["reward_mask"],
            collision_positive_weight=reward.collision_positive_weight,
            offroad_positive_weight=reward.offroad_positive_weight,
            ttc_positive_weight=reward.ttc_positive_weight,
        )
        return loss, metrics


    def score_transitions(
        self,
        current_state: torch.Tensor,
        next_state: torch.Tensor,
        actions: torch.Tensor,
        *,
        recurrent_state: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if self.reward_model is None:
            raise RuntimeError("Reward model is disabled.")
        return self.reward_model(
            current_state,
            next_state,
            actions,
            recurrent_state=recurrent_state,
        )

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        del features, targets
        return predictions

    @torch.no_grad()
    def compute_trajectory(
        self,
        agent_input: AgentInput,
        scene: Any = None,
    ) -> Trajectory:
        del agent_input, scene
        return Trajectory(
            np.zeros(
                (
                    int(self._config.data.trajectory_sampling.num_poses),
                    3,
                ),
                dtype=np.float32,
            ),
            self._config.data.trajectory_sampling,
        )

    def get_optimizers(
        self,
    ) -> Union[
        Optimizer,
        Dict[str, Union[Optimizer, LRScheduler]],
    ]:
        if self._scheduler_total_steps is None:
            raise RuntimeError(
                "World-model LR schedule total_steps is unresolved. Attach "
                "the agent to AgentLightningModule so Trainer can provide "
                "estimated_stepping_batches, or configure total_steps > 0."
            )
        groups = []
        if not self._config.world_model.freeze:
            groups.append(
                {
                    "params": list(self.world_model.parameters()),
                    "lr": self._lr,
                    "name": "world_model",
                }
            )
        if self.reward_model is not None:
            groups.append(
                {
                    "params": [p for p in self.reward_model.parameters() if p.requires_grad],
                    "lr": float(self._config.reward.lr),
                    "name": "reward_model",
                }
            )
        if not groups:
            raise ValueError("World-model agent has no trainable parameters.")

        optimizer = torch.optim.AdamW(
            groups,
            weight_decay=self._weight_decay,
        )
        scheduler = LambdaLR(
            optimizer,
            lr_lambda=self._lr_schedule,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def _lr_schedule(self, step: int) -> float:
        training = self._config.world_model_training
        warmup = int(training.warmup_steps)
        total = self._scheduler_total_steps
        if total is None:
            raise RuntimeError("LR schedule total_steps has not been resolved.")
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total - warmup))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(training.min_lr_ratio) + (
            1.0 - float(training.min_lr_ratio)
        ) * cosine

    #TODO:specify the callbacks
    def get_training_callbacks(self) -> List[pl.Callback]:
        return []
