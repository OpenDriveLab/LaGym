"""Closed-loop LaGym planning over an interchangeable world model."""

from __future__ import annotations

import math
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

import pytorch_lightning as pl
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR, LRScheduler

from navsim.agents.abstract_agent import AbstractAgent
from navsim.agents.lagym.lagym_config import LaGymSystemConfig
from navsim.agents.lagym.lagym_features import (
    LaGymFeatureBuilder,
    build_sensor_config,
)
from navsim.agents.lagym.planning.training.callback import (
    PlanningVisualizationCallback,
)
from navsim.agents.lagym.planning.rollout.geometry import (
    future_ego_status,
    sanitize_trajectory,
    trajectory_to_local_actions,
    trajectory_to_local_frame,
    transform_local_trajectory,
)
from navsim.agents.lagym.planning.training.diffusion_grpo import (
    NestedGRPORollout,
    compute_diffusion_grpo_loss,
    freeze_grpo_stage,
    grpo_reward_metrics,
)
from navsim.agents.lagym.planning.training.grpo import compute_group_advantages
from navsim.agents.lagym.planning.model.head import (
    DiffusionPlanningHead,
    trajectory_loss,
)
from navsim.agents.lagym.planning.rollout.pdm_reward_selector import PDMRewardSelector
from navsim.agents.lagym.planning.rollout.rollout import (
    CandidateRewardScores,
    ClosedLoopCandidateRollout,
    expand_candidate_tree,
    evaluate_candidate_rollouts,
)
from navsim.agents.lagym.planning.search.navsim.engine import NavsimSearchEngine
from navsim.agents.lagym.planning.search.hugsim.engine import HugSimSearchEngine
from navsim.agents.lagym.reward.model import (
    DinoRewardModel,
)
from navsim.agents.lagym.common.spatial_state import (
    SpatialStateCalibration,
    SpatialStateSpec,
)
from navsim.agents.lagym.common.checkpoint_io import (
    extract_component_state,
    load_checkpoint,
    load_component_state,
    load_world_model_checkpoint,
)
from navsim.agents.lagym.world_model.adapter import (
    WorldModelMemory,
    build_observation_encoder,
    build_world_model_adapter,
    validate_observation_contract,
)
from navsim.agents.ego_status_mlp_agent import TrajectoryTargetBuilder
from navsim.common.dataclasses import AgentInput, SensorConfig, Trajectory
from navsim.planning.training.abstract_feature_target_builder import (
    AbstractFeatureBuilder,
    AbstractTargetBuilder,
)
from navsim.agents.lagym.encoders.dino import (
    MultiCameraDinoEncoder,
    get_dino_backbone_spec,
)
from navsim.agents.lagym.world_model.state import WorldModelState
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


class LaGymClosedLoopAgent(AbstractAgent):
    """Plan a chunk, roll the world model forward, then plan again."""

    def __init__(
        self,
        config: LaGymSystemConfig,
        *,
        lr: Optional[float] = None,
        weight_decay: Optional[float] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        _expected_mode: str = "closed_loop",
    ) -> None:
        super().__init__(trajectory_sampling=config.data.trajectory_sampling)
        if config.task != "planning":
            raise ValueError(
                "LaGym planning agents require config.task='planning'."
            )
        if config.planning.mode != _expected_mode:
            raise ValueError(
                f"{self.__class__.__name__} requires planning.mode="
                f"{_expected_mode!r}, got {config.planning.mode!r}."
            )

        self._config = config
        self._agent_checkpoint_path = checkpoint_path or None
        self._world_model_checkpoint_path = (
            config.world_model.checkpoint_path
            or self._agent_checkpoint_path
            or ""
        )
        self._requested_device = device or None
        self._lr = float(config.planning.training.lr if lr is None else lr)
        self._weight_decay = float(
            config.planning.training.weight_decay
            if weight_decay is None
            else weight_decay
        )
        self.context_frames = int(config.data.context_frames)
        self.chunk_poses = int(config.planning.chunk_poses)
        self.trajectory_interval = float(
            config.data.trajectory_sampling.interval_length
        )
        self.num_eval_poses = int(
            config.data.trajectory_sampling.num_poses
        )
        if (
            _expected_mode == "closed_loop"
            and self.num_eval_poses != 2 * self.chunk_poses
        ):
            raise ValueError(
                "Closed-loop planning requires num_poses == 2 * chunk_poses, "
                f"got {self.num_eval_poses} and {self.chunk_poses}."
            )

        self.world_model = build_world_model_adapter(
            config.world_model,
            load_checkpoint=False,
            checkpoint_path=self._world_model_checkpoint_path,
        )
        reward_selection_enabled = (
            config.planning.search.navsim.enabled
            or config.planning.search.hugsim.enabled
            or config.grpo.enabled
        )
        self.reward_model: Optional[DinoRewardModel] = None
        if config.reward.enabled:
            self.reward_model = DinoRewardModel(
                config.resolved_reward_model_config(
                    dino_dim=int(self.world_model.model.d_dino)
                )
            )
            self.reward_model.requires_grad_(False)
            self.reward_model.eval()
        head_poses = (
            self.chunk_poses
            if _expected_mode == "closed_loop"
            else self.num_eval_poses
        )
        context_shape = None
        if config.planning.model.context_encoder_type == "attention":
            patch_size = get_dino_backbone_spec(config.encoder.dino_version).patch_size
            height, width = config.data.image_size
            if height % patch_size or width % patch_size:
                raise ValueError("Planning image dimensions must be divisible by the DINO patch size.")
            if self.world_model.num_state_streams != len(config.data.cameras):
                raise ValueError("Learned context readout requires one WM stream per configured camera.")
            context_shape = (
                len(config.data.cameras),
                max(self.context_frames, self.chunk_poses)
                if _expected_mode == "closed_loop" else self.context_frames,
                height // patch_size, width // patch_size,
            )
        self.planning_head = DiffusionPlanningHead(
            config.planning.model,
            trajectory_loss_weight=config.planning.training.beta_trajectory,
            scene_dim=self.world_model.planning_dim,
            num_poses=head_poses,
            context_shape=context_shape,
        )
        if config.grpo.enabled:
            self.planning_head.configure_grpo_trainable()
        if reward_selection_enabled:
            if _expected_mode != "closed_loop":
                raise ValueError(
                    "Reward selection requires closed-loop planning."
                )
            if self.reward_model is None:
                raise ValueError(
                    "Reward selection requires reward.enabled=true."
                )
        self.pdm_reward_selector: Optional[PDMRewardSelector] = None
        if reward_selection_enabled:
            self.pdm_reward_selector = self._make_pdm_reward_selector(
                config.data.trajectory_sampling
            )
        self.observation_encoder: Optional[MultiCameraDinoEncoder] = None
        self.grpo_reference_policy: Optional[DiffusionPlanningHead] = None
        self._initialized = False
        # Engines own orchestration; nn.Modules remain registered on this agent.
        self.navsim_search = NavsimSearchEngine(self)
        self.hugsim_search = HugSimSearchEngine(self)

    @property
    def last_two_stage_search_audit(self) -> Optional[Dict[str, Any]]:
        return self.hugsim_search.last_two_stage_search_audit

    def name(self) -> str:
        return self.__class__.__name__

    def _make_pdm_reward_selector(
        self, trajectory_sampling: TrajectorySampling, *, progress_weight: Optional[float] = None
    ) -> PDMRewardSelector:
        planning = self._config.planning
        return PDMRewardSelector(
            trajectory_sampling,
            progress_weight=planning.objective.progress_weight if progress_weight is None else progress_weight,
            ttc_weight=planning.objective.ttc_weight,
            comfort_weight=planning.objective.comfort_weight,
            progress_distance_threshold=planning.objective.progress_distance_threshold,
            progress_target_scale=planning.objective.progress_target_scale,
        )

    @property
    def grpo_enabled(self) -> bool:
        """Whether this planner is configured for G1 tree-GRPO training."""

        return bool(self._config.grpo.enabled)

    def get_checkpoint_metadata(self) -> Dict[str, Any]:
        dino_version = self._config.encoder.dino_version
        dino_spec = get_dino_backbone_spec(dino_version)
        metadata = {
            "dino_version": dino_version,
            "dino_model": dino_spec.model_name,
            "dino_checkpoint": dino_spec.checkpoint_path,
            "model_config": asdict(self.world_model.model.config),
            "world_model_backend": self.world_model.backend,
            "planning_context_encoder": self._planning_context_metadata(),
        }
        dino_checkpoint = Path(dino_spec.checkpoint_path)
        if dino_checkpoint.is_file():
            metadata["dino_checkpoint_size"] = dino_checkpoint.stat().st_size
        spatial_state_spec = self._reward_spatial_state_spec
        if spatial_state_spec is not None:
            metadata["spatial_state_spec"] = asdict(spatial_state_spec)
            metadata["reward_state_spec"] = (
                spatial_state_spec.reward_metadata()
            )
        if self.reward_model is not None:
            metadata["reward_model_config"] = asdict(
                self.reward_model.config
            )
        return metadata

    def _planning_context_metadata(self) -> Dict[str, Any]:
        planning = self._config.planning
        metadata: Dict[str, Any] = {"type": planning.model.context_encoder_type}
        if planning.model.context_encoder_type == "attention":
            metadata.update(
                queries_per_camera=planning.model.context_encoder_queries_per_camera,
                depth=planning.model.context_encoder_depth,
                cameras=list(self._config.data.cameras),
                context_frames=self.context_frames,
                max_context_frames=self.planning_head.context_encoder.context_shape[1],
                image_size=list(self._config.data.image_size),
                dino_version=self._config.encoder.dino_version,
            )
        return metadata

    def _validate_planning_context_metadata(self, checkpoint: Mapping[str, Any]) -> None:
        saved = checkpoint.get("planning_context_encoder")
        expected = self._planning_context_metadata()
        # Legacy average-pooling checkpoints have no context-encoder metadata.
        if saved is None and expected["type"] == "average_pool":
            return
        if saved != expected:
            raise ValueError(
                "Planning context encoder configuration does not match the checkpoint: "
                f"saved={saved}, requested={expected}. Use matching context-encoder "
                "settings, or train a new planner from WORLD_MODEL_CHECKPOINT."
            )

    def validate_checkpoint_metadata(self, checkpoint: Dict[str, Any]) -> None:
        """Check visual layout on full Lightning resume, as well as weight loading."""

        self._validate_planning_context_metadata(checkpoint)

    @property
    def _reward_spatial_state_spec(self) -> Optional[SpatialStateSpec]:
        return (
            self.reward_model.spatial_state_spec
            if self.reward_model is not None
            else None
        )

    def get_sensor_config(self) -> SensorConfig:
        return build_sensor_config(self._config, include_future=False)

    def get_feature_builders(self) -> List[AbstractFeatureBuilder]:
        return [LaGymFeatureBuilder(self._config)]

    def get_target_builders(self) -> List[AbstractTargetBuilder]:
        return [
            TrajectoryTargetBuilder(
                trajectory_sampling=self._config.data.trajectory_sampling
            )
        ]

    def initialize(self) -> None:
        if self._initialized:
            return
        self._move_to_requested_device()
        self._initialize_observation_encoder()
        self._load_component_checkpoints()
        if self.grpo_enabled:
            self.initialize_grpo_reference()
        self._initialized = True

    def initialize_grpo_reference(self) -> None:
        """Snapshot the frozen IL policy used by GRPO regularization."""

        if not self.grpo_enabled:
            raise RuntimeError("Cannot initialize a GRPO reference when disabled.")
        if self.grpo_reference_policy is None:
            self.grpo_reference_policy = (
                self.planning_head.copy_grpo_reference_policy()
            )

    def _move_to_requested_device(self) -> None:
        if self._requested_device is None:
            return
        requested_device = torch.device(self._requested_device)
        if requested_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "LaGym evaluation requested CUDA, but CUDA is unavailable."
            )
        self.to(device=requested_device)

    def _initialize_observation_encoder(self) -> None:
        device = next(self.world_model.parameters()).device
        self.observation_encoder = build_observation_encoder(
            self._config,
            device=device,
        )
        validate_observation_contract(
            self.world_model,
            self.observation_encoder,
        )

    def _load_component_checkpoints(self) -> None:
        """Load planning, world-model, and explicit reward checkpoints."""

        checkpoints: Dict[Path, Mapping[str, Any]] = {}
        agent_source: Optional[Path] = None
        if self._agent_checkpoint_path:
            agent_source = Path(self._agent_checkpoint_path).expanduser()
            checkpoints[agent_source] = load_checkpoint(agent_source)
            self._validate_planning_context_metadata(checkpoints[agent_source])

        if self._world_model_checkpoint_path:
            world_source = Path(self._world_model_checkpoint_path).expanduser()
            if world_source not in checkpoints:
                checkpoints[world_source] = load_checkpoint(world_source)
            result = load_world_model_checkpoint(
                self.world_model.model,
                checkpoints[world_source],
            )
            print(
                "[LaGym planning] loaded world model "
                f"{world_source}; loaded={result.loaded_keys} "
                f"skipped={result.skipped_keys}",
                flush=True,
            )

        if agent_source is not None:
            checkpoint = checkpoints[agent_source]
            self._load_planning_state(checkpoint, agent_source)
            if self.grpo_enabled:
                self._load_grpo_reference_state(checkpoint, agent_source)

        if self.reward_model is None:
            return
        reward_path = self._config.reward.checkpoint_path
        if not reward_path:
            raise RuntimeError(
                "Reward modeling requires an explicit "
                "reward.checkpoint_path."
            )
        reward_source = Path(reward_path).expanduser()
        if reward_source not in checkpoints:
            checkpoints[reward_source] = load_checkpoint(reward_source)
        self._load_reward_model_state(checkpoints[reward_source], reward_source)

    def train(self, mode: bool = True) -> "LaGymClosedLoopAgent":
        super().train(mode)
        if self._config.world_model.freeze:
            self.world_model.eval()
        if self.reward_model is not None:
            self.reward_model.eval()
        if self.grpo_enabled:
            # PPO replay requires deterministic network evaluation. Explicit
            # Gaussian transition noise is sampled only during collection.
            self.planning_head.eval()
        if self.grpo_reference_policy is not None:
            self.grpo_reference_policy.eval()
        encoder = self.observation_encoder
        if encoder is not None and not any(
            parameter.requires_grad for parameter in encoder.parameters()
        ):
            encoder.eval()
        return self

    def _load_planning_state(
        self,
        checkpoint: Mapping[str, Any],
        source: Path,
    ) -> None:
        try:
            planning_state = extract_component_state(checkpoint, "planning_head")
            result = load_component_state(
                self.planning_head, planning_state, component="planning head"
            )
        except ValueError as error:
            raise RuntimeError(f"Incompatible planning head in {source}: {error}") from error
        print(
            f"[LaGym planning] loaded planning head {source}; "
            f"loaded={result.loaded_keys}",
            flush=True,
        )

    def _load_grpo_reference_state(
        self,
        checkpoint: Mapping[str, Any],
        source: Path,
    ) -> bool:
        """Restore the original IL policy when resuming a GRPO checkpoint.

        Initial B0 planner checkpoints do not contain this component; in that
        case :meth:`initialize_grpo_reference` snapshots the freshly loaded
        B0 policy. A GRPO checkpoint does contain it, and restoring it keeps
        the KL reference fixed across resumed runs.
        """

        # A raw component export is the planner, not a second reference policy.
        if "state_dict" not in checkpoint:
            return False
        try:
            reference_policy_state = extract_component_state(
                checkpoint, "grpo_reference_policy", required=False
            )
            if not reference_policy_state:
                return False
            policy = self.planning_head.copy_grpo_reference_policy()
            result = load_component_state(
                policy,
                reference_policy_state,
                component="GRPO reference diffusion policy",
            )
        except ValueError as error:
            raise RuntimeError(
                f"Incompatible GRPO reference diffusion policy in {source}: {error}"
            ) from error
        policy.requires_grad_(False)
        policy.eval()
        self.grpo_reference_policy = policy
        print(
            "[LaGym planning] restored GRPO reference diffusion "
            f"policy {source}; loaded={result.loaded_keys}",
            flush=True,
        )
        return True

    def _load_reward_model_state(
        self,
        checkpoint: Mapping[str, Any],
        source: Path,
    ) -> None:
        if self.reward_model is None:
            raise RuntimeError("Cannot load reward weights without a reward model.")
        try:
            result = self.reward_model.load_reward_checkpoint(checkpoint)
        except ValueError as error:
            raise RuntimeError(f"Incompatible reward model in {source}: {error}") from error
        print(
            f"[LaGym planning] loaded reward model {source}; "
            f"loaded={result.loaded_keys}",
            flush=True,
        )

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Optional[Dict[str, torch.Tensor]] = None,
        return_visualization: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if targets is None:
            raise ValueError("Closed-loop training requires trajectory targets.")
        encoder = self.observation_encoder
        if encoder is None:
            raise RuntimeError("Observation encoder is not initialized.")
        context = encoder(features["lagym_context_images"].float())
        ego_status = features["lagym_ego_status"].float()
        trajectory_target = targets["trajectory"].float()

        (
            first_output,
            second_output,
            full_trajectory,
        ) = self._closed_loop_predict(
            context=context,
            ego_status=ego_status,
            trajectory_target=trajectory_target,
        )
        with torch.no_grad():
            _, full_metrics = trajectory_loss(
                full_trajectory,
                trajectory_target,
            )
            _, first_metrics = trajectory_loss(
                first_output["trajectory"],
                trajectory_target[:, : self.chunk_poses],
            )
            _, second_metrics = trajectory_loss(
                full_trajectory[:, self.chunk_poses :],
                trajectory_target[:, self.chunk_poses :],
            )
        first_loss = first_output["head_loss"]
        second_loss = second_output["head_loss"]
        total_loss = first_loss + second_loss
        result: Dict[str, torch.Tensor] = {
            "loss": total_loss,
            "loss_first_stage": first_loss.detach(),
            "loss_second_stage": second_loss.detach(),
            "traj/ade": full_metrics["ade"],
            "traj/fde": full_metrics["fde"],
            "traj/yaw": full_metrics["yaw"],
            "traj/first_ade": first_metrics["ade"],
            "traj/first_fde": first_metrics["fde"],
            "traj/first_yaw": first_metrics["yaw"],
            "traj/second_ade": second_metrics["ade"],
            "traj/second_fde": second_metrics["fde"],
            "traj/second_yaw": second_metrics["yaw"],
        }
        result.update(self._head_metrics("first", first_output))
        result.update(self._head_metrics("second", second_output))
        if return_visualization:
            result["trajectory"] = full_trajectory[:, None].detach()
        return result

    def _closed_loop_predict(
        self,
        *,
        context: WorldModelState,
        ego_status: torch.Tensor,
        trajectory_target: Optional[torch.Tensor],
    ) -> Tuple[
        Dict[str, torch.Tensor],
        Dict[str, torch.Tensor],
        torch.Tensor,
    ]:
        first_target = (
            trajectory_target[:, : self.chunk_poses]
            if trajectory_target is not None
            else None
        )
        first_memory = self._planning_memory(self.world_model.encode_context(context))
        if first_target is None:
            first_output = self.planning_head.sample_candidates(
                first_memory,
                ego_status=ego_status,
                num_candidates=1,
            )
        else:
            first_output = self.planning_head(
                first_memory,
                ego_status=ego_status,
                target=first_target,
            )
        first_local = first_output["trajectory"]
        rollout_trajectory = first_local.detach()
        future_actions = trajectory_to_local_actions(rollout_trajectory)
        future_state = self.world_model.rollout(
            context,
            future_actions,
            context_window=self.context_frames,
        )
        future_ego = future_ego_status(
            ego_status,
            rollout_trajectory,
            interval_length=self.trajectory_interval,
        )
        second_target = (
            trajectory_to_local_frame(
                rollout_trajectory[:, -1],
                trajectory_target[
                    :,
                    self.chunk_poses : 2 * self.chunk_poses,
                ],
            )
            if trajectory_target is not None
            else None
        )
        second_memory = self._planning_memory(
            self.world_model.encode_context(future_state)
        )
        if second_target is None:
            second_output = self.planning_head.sample_candidates(
                second_memory,
                ego_status=future_ego,
                num_candidates=1,
            )
        else:
            second_output = self.planning_head(
                second_memory,
                ego_status=future_ego,
                target=second_target,
            )
        second_global = transform_local_trajectory(
            rollout_trajectory[:, -1],
            second_output["trajectory"],
        )
        full_trajectory = sanitize_trajectory(
            torch.cat([first_local, second_global], dim=1)
        )
        return first_output, second_output, full_trajectory

    def rollout_candidates(
        self,
        *,
        context: WorldModelState,
        ego_status: torch.Tensor,
        spatial_calibration: SpatialStateCalibration,
        first_stage_candidates: int,
        second_stage_candidates: int,
        planning_head: Optional[DiffusionPlanningHead] = None,
        diffusion_stochastic: bool = False,
        diffusion_sampling_eta: float = 0.0,
        diffusion_initial_noise_scale: Optional[float] = None,
        diffusion_min_sampling_std: float = 0.0,
        diffusion_min_logprob_std: float = 1e-3,
        search_sampling: bool = False,
    ) -> ClosedLoopCandidateRollout:
        """Expand a candidate tree through the shared training/inference path."""
        return expand_candidate_tree(
            self,
            context=context,
            ego_status=ego_status,
            spatial_calibration=spatial_calibration,
            first_stage_candidates=first_stage_candidates,
            second_stage_candidates=second_stage_candidates,
            planning_head=planning_head,
            diffusion_stochastic=diffusion_stochastic,
            diffusion_sampling_eta=diffusion_sampling_eta,
            diffusion_initial_noise_scale=diffusion_initial_noise_scale,
            diffusion_min_sampling_std=diffusion_min_sampling_std,
            diffusion_min_logprob_std=diffusion_min_logprob_std,
            stage_sampler=self.navsim_search.stage_sampler if search_sampling else None,
        )

    @torch.no_grad()
    def score_candidate_rollouts(
        self,
        rollout: ClosedLoopCandidateRollout,
        *,
        reference_safe_progress: Optional[torch.Tensor] = None,
        reference_raw_progress: Optional[torch.Tensor] = None,
    ) -> CandidateRewardScores:
        """Score complete candidates with shared execution-aligned evaluation."""
        return evaluate_candidate_rollouts(
            self,
            rollout,
            reference_safe_progress=reference_safe_progress,
            reference_raw_progress=reference_raw_progress,
        )

    @torch.no_grad()
    def collect_grpo_rollout(
        self,
        features: Dict[str, torch.Tensor],
    ) -> NestedGRPORollout:
        """Sample and reward a tree for the selected GRPO advantage mode."""

        if not self.grpo_enabled:
            raise RuntimeError("GRPO rollout collection is disabled.")
        reference_policy = self.grpo_reference_policy
        if reference_policy is None:
            raise RuntimeError(
                "GRPO reference diffusion policy is not initialized."
            )
        encoder = self.observation_encoder
        if encoder is None:
            raise RuntimeError("Observation encoder is not initialized.")

        context = encoder(features["lagym_context_images"].float()).detach()
        ego_status = features["lagym_ego_status"].float()
        calibration = self._spatial_calibration(features)
        grpo = self._config.grpo

        first_memory = self._planning_memory(
            self.world_model.encode_context(context)
        ).detach()
        rollout = self.rollout_candidates(
            context=context,
            ego_status=ego_status,
            spatial_calibration=calibration,
            first_stage_candidates=int(grpo.first_stage_group_size),
            second_stage_candidates=int(grpo.second_stage_group_size),
            diffusion_stochastic=True,
            diffusion_sampling_eta=float(grpo.diffusion_sampling_eta),
            diffusion_initial_noise_scale=float(
                grpo.diffusion_initial_noise_scale
            ),
            diffusion_min_sampling_std=float(
                grpo.diffusion_min_sampling_std
            ),
            diffusion_min_logprob_std=float(
                grpo.diffusion_min_logprob_std
            ),
        )
        # A deterministic one-sample B0 rollout calibrates PDM progress and is
        # not part of the tree or flat GRPO normalization groups.
        baseline_rollout = self.rollout_candidates(
            context=context,
            ego_status=ego_status,
            spatial_calibration=calibration,
            first_stage_candidates=1,
            second_stage_candidates=1,
            planning_head=reference_policy,
        )
        baseline_scores = self.score_candidate_rollouts(baseline_rollout)
        baseline_raw_progress = baseline_scores.raw_progress_scores.float()
        baseline_safe_progress = (
            baseline_raw_progress
            * baseline_scores.safety_gate_scores
        )
        reward_scores = self.score_candidate_rollouts(
            rollout,
            reference_safe_progress=baseline_safe_progress,
            reference_raw_progress=baseline_raw_progress,
        )
        trajectory_rewards = reward_scores.trajectory_scores.detach().float()
        advantages = compute_group_advantages(
            trajectory_rewards,
            mode=getattr(grpo, "advantage_mode", "tree"),
            epsilon=float(grpo.advantage_epsilon),
        )

        batch, first_count, _ = rollout.candidate_shape
        first_local = rollout.first_output["candidate_trajectories"]
        first_local_flat = first_local.reshape(
            batch * first_count,
            first_local.shape[-2],
            first_local.shape[-1],
        )
        future_ego = future_ego_status(
            ego_status.repeat_interleave(first_count, dim=0),
            first_local_flat,
            interval_length=self.trajectory_interval,
        )
        second_memory = self._planning_memory(
            self.world_model.encode_context(rollout.proposal_states)
        ).detach()

        first = freeze_grpo_stage(
            reference_policy, grpo,
            stage="first",
            scene_memory=first_memory,
            ego_status=ego_status,
            output=rollout.first_output,
        )
        second = freeze_grpo_stage(
            reference_policy, grpo,
            stage="second",
            scene_memory=second_memory,
            ego_status=future_ego,
            output=rollout.second_output,
        )
        reward_metrics = grpo_reward_metrics(
            reward_scores,
            baseline_rewards=baseline_scores.trajectory_scores,
            baseline_raw_progress=baseline_raw_progress,
            baseline_safe_progress=baseline_safe_progress,
            progress_target_scale=self._config.planning.objective.progress_target_scale,
        )
        return NestedGRPORollout(
            first=first,
            second=second,
            trajectory_rewards=trajectory_rewards,
            advantages=advantages,
            reward_metrics={**advantages.metrics.as_dict(), **reward_metrics},
        )

    def compute_grpo_loss(
        self,
        rollout: NestedGRPORollout,
    ) -> Dict[str, torch.Tensor]:
        """Compute the selected GRPO clipped objective on a frozen rollout."""

        if not self.grpo_enabled:
            raise RuntimeError("GRPO loss requested while GRPO is disabled.")
        if self.grpo_reference_policy is None:
            raise RuntimeError("GRPO requires a frozen reference policy.")
        return compute_diffusion_grpo_loss(self.planning_head, rollout, self._config.grpo)

    @staticmethod
    def _spatial_calibration(
        features: Dict[str, torch.Tensor],
    ) -> SpatialStateCalibration:
        return SpatialStateCalibration(
            camera_intrinsics=features[
                "lagym_context_intrinsics"
            ].float(),
            camera_to_ego=features[
                "lagym_context_camera_to_ego"
            ].float(),
        ).latest()

    def _planning_memory(
        self,
        memory: WorldModelMemory,
    ) -> torch.Tensor:
        return memory.as_planning_tokens(
            self.planning_head.context_tokens_per_stream
        )

    @staticmethod
    def _candidate_limit(
        override: Optional[int],
        configured: int,
    ) -> Optional[int]:
        value = int(configured) if override is None else int(override)
        if value < 0:
            raise ValueError("Candidate count must be non-negative.")
        return value or None

    @staticmethod
    def _candidate_trajectories(
        output: Dict[str, Any],
        *,
        expected_batch: int,
    ) -> torch.Tensor:
        required = {"candidate_trajectories"}
        missing = required.difference(output)
        if missing:
            raise KeyError(
                "Planning head candidate output is missing: "
                f"{sorted(missing)}."
            )
        trajectories = output["candidate_trajectories"]
        if trajectories.ndim != 4 or trajectories.shape[-1] != 3:
            raise ValueError(
                "Candidate trajectories must have shape [B,K,H,3], got "
                f"{tuple(trajectories.shape)}."
            )
        if trajectories.shape[0] != expected_batch:
            raise ValueError(
                f"Expected candidate batch {expected_batch}, got "
                f"{trajectories.shape[0]}."
            )
        return trajectories

    @staticmethod
    def _head_metrics(
        prefix: str,
        output: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        return {
            f"{prefix}/{key}": value.detach()
            for key, value in output.items()
            if key.startswith("head/") and value.ndim == 0
        }

    def _build_inference_features(
        self,
        agent_input: AgentInput,
    ) -> Dict[str, torch.Tensor]:
        features: Dict[str, torch.Tensor] = {}
        for builder in self.get_feature_builders():
            features.update(builder.compute_features(agent_input))
        device = next(self.planning_head.parameters()).device
        return {
            key: value.unsqueeze(0).to(device=device)
            if torch.is_tensor(value)
            else value
            for key, value in features.items()
        }

    def compute_loss(
        self,
        features: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
        predictions: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        del features, targets
        return {
            key: value
            for key, value in predictions.items()
            if torch.is_tensor(value) and value.ndim == 0
        }

    @torch.no_grad()
    def compute_trajectory(
        self,
        agent_input: AgentInput,
        scene: Any = None,
    ) -> Trajectory:
        """Return a NAVSIM trajectory through the dedicated inference engine."""
        return self.navsim_search.compute_trajectory(
            agent_input,
            scene=scene,
        )

    @torch.no_grad()
    def compute_trajectory_two_stage_search(
        self,
        agent_input: AgentInput,
        *,
        observation_timestamps: Optional[Tuple[float, ...]] = None,
    ) -> Trajectory:
        """Plan 4 s for HUGSIM with optional two-stage search."""
        return self.hugsim_search.compute_trajectory_two_stage_search(
            agent_input,
            observation_timestamps=observation_timestamps,
        )

    def get_optimizers(
        self,
    ) -> Union[
        Optimizer,
        Dict[str, Union[Optimizer, LRScheduler]],
    ]:
        planning_parameters = [
            parameter
            for parameter in self.planning_head.parameters()
            if parameter.requires_grad
        ]
        if not planning_parameters:
            raise ValueError("Planning head has no trainable parameters.")
        resolved_lr = (
            float(self._config.grpo.lr)
            if self.grpo_enabled
            else self._lr
        )
        resolved_weight_decay = (
            float(self._config.grpo.weight_decay)
            if self.grpo_enabled
            else self._weight_decay
        )
        groups = [
            {
                "params": planning_parameters,
                "lr": resolved_lr,
                "name": "planning_head",
            }
        ]
        if not self._config.world_model.freeze:
            groups.append(
                {
                    "params": list(self.world_model.parameters()),
                    "lr": float(self._config.world_model_training.lr),
                    "name": "world_model",
                }
            )
        optimizer = torch.optim.AdamW(
            groups,
            lr=resolved_lr,
            weight_decay=resolved_weight_decay,
        )
        scheduler = LambdaLR(optimizer, lr_lambda=self._lr_schedule)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def _lr_schedule(self, step: int) -> float:
        training = (
            self._config.grpo
            if self.grpo_enabled
            else self._config.planning.training
        )
        warmup = int(training.warmup_steps)
        total = int(training.total_steps)
        if warmup > 0 and step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, total - warmup))
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(training.min_lr_ratio) + (
            1.0 - float(training.min_lr_ratio)
        ) * cosine

    def get_training_callbacks(self) -> List[pl.Callback]:
        if self.grpo_enabled:
            # This callback runs a supervised target-conditioned forward pass,
            # so its trajectory plot is not an RL-policy visualization.
            return []
        return [
            PlanningVisualizationCallback(
                every_n_epochs=int(
                    self._config.planning.training.visualization_every_n_epochs
                ),
            )
        ]
