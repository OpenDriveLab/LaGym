"""Shared candidate contracts, tree expansion and execution-aligned reward evaluation."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Protocol, Tuple, TYPE_CHECKING, Union

import torch

from navsim.agents.lagym.planning.rollout.geometry import (
    future_ego_status,
    sanitize_trajectory,
    trajectory_to_local_actions,
    transform_local_trajectory,
)
from navsim.agents.lagym.planning.model.head import DiffusionPlanningHead
from navsim.agents.lagym.planning.rollout.pdm_reward_selector import (
    PDMCandidateProjection,
    PDMRewardSelector,
)
from navsim.agents.lagym.reward.model import (
    DinoRewardModel,
)
from navsim.agents.lagym.common.spatial_state import SpatialStateCalibration
from navsim.agents.lagym.world_model.adapter import DinoWorldModelAdapter
from navsim.agents.lagym.world_model.state import WorldModelState


if TYPE_CHECKING:
    from navsim.agents.lagym.lagym_config import LaGymSystemConfig
    from navsim.agents.lagym.encoders.dino import MultiCameraDinoEncoder
    from navsim.agents.lagym.world_model.adapter import WorldModelMemory
    from navsim.common.dataclasses import AgentInput
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling


class SearchRuntime(Protocol):
    """Models and feature services provided by the owning planning agent."""

    _config: LaGymSystemConfig
    world_model: DinoWorldModelAdapter
    reward_model: Optional[DinoRewardModel]
    planning_head: DiffusionPlanningHead
    observation_encoder: Optional[MultiCameraDinoEncoder]
    pdm_reward_selector: Optional[PDMRewardSelector]

    @property
    def chunk_poses(self) -> int: ...

    @property
    def num_eval_poses(self) -> int: ...

    @property
    def trajectory_interval(self) -> float: ...

    @property
    def context_frames(self) -> int: ...

    def eval(self) -> Any: ...

    def _build_inference_features(self, agent_input: AgentInput) -> Dict[str, torch.Tensor]: ...

    def _spatial_calibration(self, features: Dict[str, torch.Tensor]) -> SpatialStateCalibration: ...

    def _planning_memory(self, memory: WorldModelMemory) -> torch.Tensor: ...

    def _candidate_limit(self, override: Optional[int], configured: int) -> Optional[int]: ...

    def _candidate_trajectories(
        self, output: Dict[str, Any], *, expected_batch: int,
    ) -> torch.Tensor: ...

    def _make_pdm_reward_selector(
        self, trajectory_sampling: TrajectorySampling, *, progress_weight: Optional[float] = None,
    ) -> PDMRewardSelector: ...

    def _closed_loop_predict(
        self,
        *,
        context: WorldModelState,
        ego_status: torch.Tensor,
        trajectory_target: Optional[torch.Tensor],
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], torch.Tensor]: ...


def select_candidate_indices(
    scores: torch.Tensor,
    *,
    min_reward_improvement: float = 0.0,
    baseline_index: int = 0,
) -> torch.Tensor:
    """Select from [B,K] rewards, keeping B0 unless the best clears the margin.

    A zero margin preserves the original argmax, including ties. Positive
    margins require a strictly greater improvement over the baseline reward.
    This changes selection only; candidate generation and rewards stay intact.
    """

    if not math.isfinite(min_reward_improvement) or min_reward_improvement < 0.0:
        raise ValueError("min_reward_improvement must be finite and non-negative.")
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError("Candidate scores must have nonempty shape [B,K].")
    if not 0 <= baseline_index < scores.shape[1]:
        raise ValueError("Baseline index is outside the candidate set.")
    if not torch.isfinite(scores).all():
        raise ValueError("Candidate scores must be finite.")
    best_indices = scores.argmax(dim=-1)
    if min_reward_improvement == 0.0:
        return best_indices
    # Audit promotes model scores to NumPy float64. Use identical comparison
    # precision here so inference and audit agree at the margin boundary.
    comparison_scores = scores.to(dtype=torch.float64)
    best_scores = comparison_scores.gather(1, best_indices[:, None]).squeeze(1)
    improvement = best_scores - comparison_scores[:, baseline_index]
    return torch.where(
        improvement > min_reward_improvement,
        best_indices,
        torch.full_like(best_indices, baseline_index),
    )


class _CandidateSelection:
    """Shared candidate axes and selection for one- and two-chunk rollouts."""

    trajectories: torch.Tensor

    @property
    def candidate_shape(self) -> Tuple[int, int, int]:
        return tuple(self.trajectories.shape[:3])

    def select(
        self,
        scores: Optional[torch.Tensor] = None,
        *,
        min_reward_improvement: float = 0.0,
    ) -> torch.Tensor:
        """Select one full trajectory per scene from [B,K1,K2] scores."""

        if scores is None:
            raise ValueError(
                "Pure diffusion candidates require explicit selection scores."
            )
        candidate_scores = scores
        if candidate_scores.shape != self.trajectories.shape[:3]:
            raise ValueError(
                "Candidate scores must have shape [B,K1,K2], got "
                f"{tuple(candidate_scores.shape)}."
            )
        batch = self.trajectories.shape[0]
        flat_trajectories = self.trajectories.reshape(
            batch,
            -1,
            self.trajectories.shape[-2],
            self.trajectories.shape[-1],
        )
        indices = select_candidate_indices(
            candidate_scores.reshape(batch, -1),
            min_reward_improvement=min_reward_improvement,
        )
        batch_indices = torch.arange(batch, device=indices.device)
        return flat_trajectories[batch_indices, indices]


@dataclass(frozen=True)
class ClosedLoopCandidateRollout(_CandidateSelection):
    """Two-stage proposals and the imagined context used by the second policy.

    ``proposal_states`` follows raw first-chunk proposal actions. It conditions
    continuation generation only; reward scoring must roll out PDM-executed
    actions from ``context`` instead of reusing these imagined proposal states.
    """

    context: WorldModelState
    first_output: Dict[str, Any]
    second_output: Dict[str, Any]
    first_actions: torch.Tensor
    proposal_states: WorldModelState
    ego_status: torch.Tensor
    trajectories: torch.Tensor
    spatial_calibration: Optional[SpatialStateCalibration] = None


@dataclass(frozen=True)
class ChunkCandidateRollout(_CandidateSelection):
    """One planning chunk, with singleton child axis and no imagined next stage."""

    context: WorldModelState
    first_output: Dict[str, Any]
    first_actions: torch.Tensor
    ego_status: torch.Tensor
    trajectories: torch.Tensor  # [B,K,1,H,3], sharing the reward candidate axes
    spatial_calibration: Optional[SpatialStateCalibration] = None


CandidateRollout = Union[ClosedLoopCandidateRollout, ChunkCandidateRollout]


@dataclass(frozen=True)
class RewardPrefixCache:
    """One projected/scored prefix per flat candidate batch item.

    ``states`` contains the temporal WM context at the seam. The decoded last
    state and reward GRU carry belong to the same projected prefix, and must
    be selected together when the short-horizon search chooses its parent.
    """

    states: WorldModelState
    decoded_last_state: torch.Tensor
    component_scores: torch.Tensor
    recurrent_state: Optional[torch.Tensor]
    projection: PDMCandidateProjection
    context_window: Optional[int]

    def select(self, flat_batch_indices: torch.Tensor) -> "RewardPrefixCache":
        indices = torch.as_tensor(
            flat_batch_indices, device=self.component_scores.device, dtype=torch.long,
        )
        if indices.ndim != 1 or indices.numel() == 0:
            raise ValueError("Prefix-cache indices must be a nonempty flat batch vector.")
        if bool((indices < 0).any()) or bool((indices >= self.component_scores.shape[0]).any()):
            raise ValueError("Prefix-cache index is outside the flat candidate batch.")

        def choose(value: Optional[torch.Tensor], dimension: int = 0):
            return None if value is None else value.index_select(dimension, indices.to(value.device))

        state = WorldModelState(
            visual_tokens=choose(self.states.visual_tokens),
        )
        recurrent = self.recurrent_state
        if recurrent is not None:
            # Actual GRU hidden state is [layers,batch,hidden]; lightweight
            # reward adapters may expose one carry vector [batch,hidden].
            recurrent = choose(recurrent, 1 if recurrent.ndim == 3 else 0)
        return RewardPrefixCache(
            states=state,
            decoded_last_state=choose(self.decoded_last_state),
            component_scores=choose(self.component_scores),
            recurrent_state=recurrent,
            projection=PDMCandidateProjection(
                executed_trajectories=choose(self.projection.executed_trajectories),
                executed_actions=choose(self.projection.executed_actions),
                raw_progress=choose(self.projection.raw_progress),
                comfort_scores=choose(self.projection.comfort_scores),
            ),
            context_window=self.context_window,
        )

    def repeat_interleave(self, count: int) -> "RewardPrefixCache":
        if count < 1:
            raise ValueError("Prefix-cache repeats must be positive.")
        indices = torch.arange(
            self.component_scores.shape[0], device=self.component_scores.device,
        ).repeat_interleave(count)
        return self.select(indices)


@dataclass(frozen=True)
class CandidateRewardScores:
    """PDM-aligned rewards for a [B,K1,K2] candidate tree."""

    component_scores: torch.Tensor
    trajectory_components: torch.Tensor
    routed_trajectory_components: torch.Tensor
    raw_progress_scores: torch.Tensor
    progress_scores: torch.Tensor
    comfort_scores: torch.Tensor
    safety_gate_scores: torch.Tensor
    trajectory_scores: torch.Tensor
    executed_trajectories: torch.Tensor
    executed_actions: torch.Tensor
    prefix_cache: Optional[RewardPrefixCache] = None
    prefix_cache_reused: bool = False


@dataclass(frozen=True)
class DynamicsAlignedRewardRollout:
    """Reward states recomputed from the original context using executed actions.

    PDM projects complete candidates before this rollout. These states therefore
    belong to ``projection.executed_actions``, not to the raw policy proposals;
    a proposal-context rollout cannot substitute for them during reward scoring.
    """

    projection: PDMCandidateProjection
    states: WorldModelState


@torch.no_grad()
def rollout_reward_candidates(
    rollout: CandidateRollout,
    *,
    world_model: DinoWorldModelAdapter,
    selector: PDMRewardSelector,
    projection: Optional[PDMCandidateProjection] = None,
) -> DynamicsAlignedRewardRollout:
    """Project full candidates through PDM dynamics and roll out from context."""

    batch, first_count, second_count = rollout.candidate_shape
    candidate_count = first_count * second_count
    if projection is None:
        projection = selector.project_candidates(
            rollout.trajectories,
            rollout.ego_status,
        )
    executed_actions = projection.executed_actions
    steps = executed_actions.shape[-2]
    states = world_model.rollout(
        rollout.context.repeat_interleave(candidate_count),
        executed_actions.reshape(
            batch * candidate_count,
            steps,
            executed_actions.shape[-1],
        ),
        context_window=(
            rollout.context.visual_tokens.shape[1]
            if rollout.context.is_temporal
            else None
        ),
    )
    return DynamicsAlignedRewardRollout(
        projection=projection,
        states=states,
    )


@torch.no_grad()
def score_candidate_rollouts(
    rollout: CandidateRollout,
    *,
    world_model: DinoWorldModelAdapter,
    reward_model: DinoRewardModel,
    selector: PDMRewardSelector,
    routing: str,
    threshold: float,
    reference_safe_progress: Optional[torch.Tensor] = None,
    reference_raw_progress: Optional[torch.Tensor] = None,
    retain_prefix_cache: bool = False,
    prefix_cache: Optional[RewardPrefixCache] = None,
    max_prefix_position_error_m: float = 0.25,
    comfort_scores_override: Optional[torch.Tensor] = None,
) -> CandidateRewardScores:
    """Score one or two planning chunks with one continuous GRU state."""

    batch, first_count, second_count = rollout.candidate_shape
    chunk_poses = rollout.first_actions.shape[-2]
    calibration = rollout.spatial_calibration
    if calibration is None:
        raise ValueError(
            "Candidate reward scoring requires camera calibration."
        )
    if retain_prefix_cache and not isinstance(rollout, ChunkCandidateRollout):
        raise ValueError("Retain a reward-prefix cache only for a single planning chunk.")
    if not math.isfinite(max_prefix_position_error_m) or max_prefix_position_error_m < 0:
        raise ValueError("Prefix-cache position tolerance must be finite and non-negative.")

    projection = None
    cache_reused = False
    candidate_count = first_count * second_count
    if prefix_cache is not None:
        if not isinstance(rollout, ClosedLoopCandidateRollout):
            raise ValueError("Reuse a reward-prefix cache only for a continuation rollout.")
        if prefix_cache.component_scores.shape[:2] != (batch, chunk_poses):
            raise ValueError("Select one matching reward-prefix cache per scene before continuation scoring.")
        projection = selector.project_candidates(rollout.trajectories, rollout.ego_status)
        projected_prefix = projection.executed_trajectories[..., :chunk_poses, :2].reshape(
            batch, candidate_count, chunk_poses, 2,
        )
        cached_prefix = prefix_cache.projection.executed_trajectories[..., :2]
        error = torch.linalg.vector_norm(projected_prefix - cached_prefix[:, None], dim=-1)
        cache_reused = bool((error <= max_prefix_position_error_m).all())

    if cache_reused:
        executed_actions = projection.executed_actions
    else:
        reward_rollout = rollout_reward_candidates(
            rollout,
            world_model=world_model,
            selector=selector,
            projection=projection,
        )
        projection = reward_rollout.projection
        executed_actions = projection.executed_actions
    total_poses = executed_actions.shape[-2]
    expected_chunks = 1 if isinstance(rollout, ChunkCandidateRollout) else 2
    if total_poses != expected_chunks * chunk_poses:
        raise ValueError(
            f"Reward rollout must contain {expected_chunks} planning chunks, got "
            f"{total_poses} steps for chunk_poses={chunk_poses}."
        )
    flat_actions = executed_actions.reshape(
        batch * candidate_count,
        total_poses,
        executed_actions.shape[-1],
    )

    candidate_calibration = calibration.repeat_interleave(candidate_count)
    if cache_reused:
        expanded_cache = prefix_cache.repeat_interleave(candidate_count)
        tail_states = world_model.rollout(
            expanded_cache.states,
            flat_actions[:, chunk_poses:],
            context_window=expanded_cache.context_window,
        )
        next_state = reward_model.decode_state(
            tail_states.visual_tokens, calibration=candidate_calibration,
        )["state_tokens"]
        current_state = torch.cat(
            [expanded_cache.decoded_last_state, next_state[:, :-1]], dim=1,
        )
        prefix_prediction = {"component_scores": expanded_cache.component_scores}
        recurrent = (
            {"recurrent_state": expanded_cache.recurrent_state}
            if expanded_cache.recurrent_state is not None else {}
        )
        predictions = [prefix_prediction, reward_model(
            current_state, next_state, flat_actions[:, chunk_poses:], **recurrent,
        )]
    else:
        context_state = reward_model.decode_state(
            rollout.context.visual_tokens,
            calibration=calibration,
        )["state_tokens"]
        next_state = reward_model.decode_state(
            reward_rollout.states.visual_tokens,
            calibration=candidate_calibration,
        )["state_tokens"]
        if context_state.ndim != 4:
            raise ValueError("Candidate scoring requires a temporal context state.")
        current_state = torch.cat(
            [
                context_state[:, -1:].repeat_interleave(
                    candidate_count,
                    dim=0,
                ),
                next_state[:, :-1],
            ],
            dim=1,
        )
        predictions = []
        for start in range(0, total_poses, chunk_poses):
            stop = start + chunk_poses
            recurrent = (
                {"recurrent_state": predictions[-1]["recurrent_state"]}
                if predictions else {}
            )
            predictions.append(reward_model(
                current_state[:, start:stop],
                next_state[:, start:stop],
                flat_actions[:, start:stop],
                **recurrent,
            ))

    components = torch.cat(
        [prediction["component_scores"] for prediction in predictions],
        dim=1,
    ).reshape(
        batch,
        first_count,
        second_count,
        total_poses,
        -1,
    )
    flat_components = components.reshape(
        batch * candidate_count,
        total_poses,
        components.shape[-1],
    )
    trajectory_components = reward_model.aggregate_components(
        flat_components
    ).reshape(batch, first_count, second_count, -1)
    if comfort_scores_override is not None:
        if tuple(comfort_scores_override.shape) != rollout.candidate_shape:
            raise ValueError("Comfort override must match the [B,K1,K2] candidate shape.")
        if not bool(torch.isfinite(comfort_scores_override).all()):
            raise ValueError("Comfort override must be finite.")
        projection = replace(
            projection, comfort_scores=comfort_scores_override.to(projection.comfort_scores),
        )
    pdm_scores = selector.score(
        projection,
        trajectory_components,
        routing=routing,
        threshold=threshold,
        reference_safe_progress=reference_safe_progress,
        reference_raw_progress=reference_raw_progress,
    )
    retained_cache = None
    if retain_prefix_cache:
        future_states = reward_rollout.states
        source_context = rollout.context.repeat_interleave(candidate_count)
        context_window = (
            rollout.context.visual_tokens.shape[1] if rollout.context.is_temporal else None
        )

        seam_tokens = future_states.visual_tokens
        if context_window is not None:
            seam_tokens = torch.cat(
                [source_context.visual_tokens, seam_tokens], dim=1,
            )[:, -context_window:]
        seam_states = WorldModelState(visual_tokens=seam_tokens)
        flat_batch = batch * candidate_count
        retained_cache = RewardPrefixCache(
            states=seam_states,
            decoded_last_state=next_state[:, -1:].detach(),
            component_scores=flat_components.detach(),
            recurrent_state=predictions[-1].get("recurrent_state"),
            projection=PDMCandidateProjection(
                executed_trajectories=projection.executed_trajectories.reshape(flat_batch, total_poses, -1),
                executed_actions=projection.executed_actions.reshape(flat_batch, total_poses, -1),
                raw_progress=projection.raw_progress.reshape(flat_batch),
                comfort_scores=projection.comfort_scores.reshape(flat_batch),
            ),
            context_window=context_window,
        )
    return CandidateRewardScores(
        component_scores=components,
        trajectory_components=trajectory_components,
        routed_trajectory_components=pdm_scores.routed_components,
        raw_progress_scores=projection.raw_progress.float(),
        progress_scores=pdm_scores.progress_scores,
        comfort_scores=pdm_scores.comfort_scores,
        safety_gate_scores=pdm_scores.safety_gate_scores,
        trajectory_scores=pdm_scores.trajectory_scores,
        executed_trajectories=(
            projection.executed_trajectories
        ),
        executed_actions=projection.executed_actions,
        prefix_cache=retained_cache,
        prefix_cache_reused=cache_reused,
    )


class StageSampler(Protocol):
    """Optional inference sampler. Child rows follow the flattened parent order."""

    def __call__(
        self,
        head: DiffusionPlanningHead,
        scene_memory: torch.Tensor,
        *,
        ego_status: torch.Tensor,
        num_candidates: Optional[int],
        parent_output: Optional[Dict[str, Any]],
    ) -> Dict[str, Any]: ...


def expand_candidate_tree(
    runtime: SearchRuntime,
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
    stage_sampler: Optional[StageSampler] = None,
) -> ClosedLoopCandidateRollout:
    """Expand and roll out a two-stage trajectory candidate tree.

    The first-chunk rollout is only used to condition the second planning
    stage. Complete candidates are projected and rolled out separately by
    reward search after both trajectory chunks have been generated.
    """

    resolved_head = (
        runtime.planning_head if planning_head is None else planning_head
    )
    if stage_sampler is not None and diffusion_stochastic:
        raise ValueError("Search sampling cannot collect DPPO policy chains.")

    def sample_stage(
        memory: torch.Tensor,
        *,
        ego_status: torch.Tensor,
        num_candidates: Optional[int],
        parent_output: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if stage_sampler is not None:
            return stage_sampler(
                resolved_head,
                memory,
                ego_status=ego_status,
                num_candidates=num_candidates,
                parent_output=parent_output,
            )
        return resolved_head.sample_candidates(
            memory,
            ego_status=ego_status,
            num_candidates=num_candidates,
            diffusion_stochastic=diffusion_stochastic,
            diffusion_sampling_eta=diffusion_sampling_eta,
            diffusion_initial_noise_scale=diffusion_initial_noise_scale,
            diffusion_min_sampling_std=diffusion_min_sampling_std,
            diffusion_min_logprob_std=diffusion_min_logprob_std,
        )

    first_limit = runtime._candidate_limit(
        first_stage_candidates,
        first_stage_candidates,
    )
    second_limit = runtime._candidate_limit(
        second_stage_candidates,
        second_stage_candidates,
    )
    first_output = sample_stage(
        runtime._planning_memory(runtime.world_model.encode_context(context)),
        ego_status=ego_status,
        num_candidates=first_limit,
    )
    first_local = runtime._candidate_trajectories(
        first_output,
        expected_batch=ego_status.shape[0],
    )
    batch, first_count, poses, coordinates = first_local.shape
    if poses != runtime.chunk_poses:
        raise ValueError(
            f"Expected {runtime.chunk_poses} poses per candidate, got {poses}."
        )
    first_local_flat = first_local.reshape(
        batch * first_count,
        poses,
        coordinates,
    )
    first_actions = trajectory_to_local_actions(first_local_flat).reshape(
        batch,
        first_count,
        poses,
        coordinates,
    )

    proposal_states = runtime.world_model.rollout(
        context.repeat_interleave(first_count),
        first_actions.reshape(batch * first_count, poses, coordinates),
        context_window=runtime.context_frames,
    )
    future_ego = future_ego_status(
        ego_status.repeat_interleave(first_count, dim=0),
        first_local_flat,
        interval_length=runtime.trajectory_interval,
    )
    second_output = sample_stage(
        runtime._planning_memory(runtime.world_model.encode_context(proposal_states)),
        ego_status=future_ego,
        num_candidates=second_limit,
        parent_output=first_output,
    )
    second_local_flat = runtime._candidate_trajectories(
        second_output,
        expected_batch=batch * first_count,
    )
    second_count = second_local_flat.shape[1]
    second_local = second_local_flat.reshape(
        batch,
        first_count,
        second_count,
        poses,
        coordinates,
    )
    origins = first_local[:, :, -1]
    origins = origins[:, :, None].expand(-1, -1, second_count, -1)
    second_global = transform_local_trajectory(
        origins.reshape(batch * first_count * second_count, coordinates),
        second_local.reshape(
            batch * first_count * second_count,
            poses,
            coordinates,
        ),
    ).reshape(
        batch,
        first_count,
        second_count,
        poses,
        coordinates,
    )
    first_global = first_local[:, :, None].expand(
        -1,
        -1,
        second_count,
        -1,
        -1,
    )
    trajectories = sanitize_trajectory(
        torch.cat([first_global, second_global], dim=-2)
    )

    return ClosedLoopCandidateRollout(
        context=context,
        first_output=first_output,
        second_output=second_output,
        first_actions=first_actions,
        proposal_states=proposal_states,
        ego_status=ego_status,
        trajectories=trajectories,
        spatial_calibration=spatial_calibration,
    )


@torch.no_grad()
def evaluate_candidate_rollouts(
    runtime: SearchRuntime,
    rollout: ClosedLoopCandidateRollout,
    *,
    reference_safe_progress: Optional[torch.Tensor] = None,
    reference_raw_progress: Optional[torch.Tensor] = None,
) -> CandidateRewardScores:
    """Score complete candidate trajectories for B1 search."""

    reward_model = runtime.reward_model
    if reward_model is None:
        raise RuntimeError("Reward model is disabled.")
    selector = runtime.pdm_reward_selector
    if selector is None:
        raise RuntimeError("PDM reward selector is disabled.")
    return score_candidate_rollouts(
        rollout,
        world_model=runtime.world_model,
        reward_model=reward_model,
        selector=selector,
        routing=runtime._config.planning.objective.reward_routing,
        threshold=runtime._config.planning.objective.reward_threshold,
        reference_safe_progress=reference_safe_progress,
        reference_raw_progress=reference_raw_progress,
    )


__all__ = [
    "CandidateRewardScores",
    "ChunkCandidateRollout",
    "ClosedLoopCandidateRollout",
    "DynamicsAlignedRewardRollout",
    "RewardPrefixCache",
    "SearchRuntime",
    "evaluate_candidate_rollouts",
    "expand_candidate_tree",
    "rollout_reward_candidates",
    "score_candidate_rollouts",
    "select_candidate_indices",
]
