"""HUGSIM search orchestration with its published scoring and selection rules."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING

import torch

from navsim.agents.lagym.common.spatial_state import SpatialStateCalibration
from navsim.agents.lagym.planning.rollout.geometry import (
    future_ego_status,
    sanitize_trajectory,
    trajectory_to_local_actions,
    transform_local_trajectory,
)
from navsim.agents.lagym.planning.rollout.pdm_reward_selector import PDMRewardSelector
from navsim.agents.lagym.planning.rollout.rollout import (
    ChunkCandidateRollout,
    ClosedLoopCandidateRollout,
    RewardPrefixCache,
    SearchRuntime,
    expand_candidate_tree,
    score_candidate_rollouts,
    select_candidate_indices,
)
from navsim.agents.lagym.planning.search.hugsim.maneuvers import BRANCH_NAMES, DISTANCE_SCALES, LATERAL_SCALES
from navsim.agents.lagym.planning.search.hugsim.sampling import (
    sample_continuation_candidates,
    sample_maneuver_candidates,
)
from navsim.agents.lagym.planning.search.hugsim.tail_selection import (
    reference_trajectory_comfort,
    select_continuation,
)
from navsim.agents.lagym.world_model.state import WorldModelState
from navsim.common.dataclasses import AgentInput, Trajectory
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

if TYPE_CHECKING:
    from navsim.agents.lagym.planning.search.hugsim.observation_cache import FrozenDinoContextCache


@dataclass(frozen=True)
class _FirstStage:
    trajectory: torch.Tensor
    executed: torch.Tensor
    output: Dict[str, Any]
    audit: Dict[str, Any]
    prefix_cache: Optional[RewardPrefixCache]


class HugSimSearchEngine:
    """Own HUGSIM search state while using the agent's explicit runtime services.

    The runtime owns models and feature construction. This ordinary Python
    object owns inference caches, HUGSIM selectors, and search audit records.
    """

    def __init__(self, runtime: SearchRuntime) -> None:
        self.runtime = runtime
        self._chunk_pdm_reward_selector: Optional[PDMRewardSelector] = None
        self._continuation_pdm_reward_selector: Optional[PDMRewardSelector] = None
        self._inference_observation_cache: Optional[FrozenDinoContextCache] = None
        self.last_two_stage_search_audit: Optional[Dict[str, Any]] = None

    @torch.no_grad()
    def compute_trajectory_two_stage_search(
        self,
        agent_input: AgentInput,
        *,
        observation_timestamps: Optional[Tuple[float, ...]] = None,
    ) -> Trajectory:
        """Plan 4 s in two learned stages, optionally with reward-guided search.

        Without search the policy produces one trajectory conditioned on the
        imagined state. Search selects a distance6 prefix with progress enabled
        and scores continuations with zero progress weight.
        """

        planning = self.runtime._config.planning
        sampling = self.runtime._config.data.trajectory_sampling
        if (
            planning.mode != "closed_loop"
            or self.runtime.chunk_poses != 4
            or self.runtime.num_eval_poses != 8
            or not math.isclose(float(sampling.time_horizon), 4.0)
            or not math.isclose(self.runtime.trajectory_interval, 0.5)
        ):
            raise ValueError("Two-stage HUGSIM search requires two learned 2 s chunks.")
        self.last_two_stage_search_audit = None
        enable_search = planning.search.hugsim.enabled
        if enable_search and self.runtime.reward_model is None:
            raise RuntimeError("Two-stage HUGSIM search requires a reward model.")
        started = time.perf_counter()
        self.runtime.eval()
        features = self.runtime._build_inference_features(agent_input)
        encoder = self.runtime.observation_encoder
        if encoder is None:
            raise RuntimeError("Observation encoder is not initialized.")
        if enable_search and planning.search.hugsim.tail.cache_observations:
            from navsim.agents.lagym.planning.search.hugsim.observation_cache import FrozenDinoContextCache

            if self._inference_observation_cache is None:
                self._inference_observation_cache = FrozenDinoContextCache()
            context = self._inference_observation_cache.encode(
                encoder, features["lagym_context_images"].float(), observation_timestamps,
            )
        else:
            context = encoder(features["lagym_context_images"].float())
        ego_status = features["lagym_ego_status"].float()
        calibration = self.runtime._spatial_calibration(features)
        if not enable_search:
            rollout = expand_candidate_tree(
                self.runtime,
                context=context,
                ego_status=ego_status,
                spatial_calibration=calibration,
                first_stage_candidates=1,
                second_stage_candidates=1,
            )
            if rollout.trajectories.shape[1:] != (1, 1, self.runtime.num_eval_poses, 3):
                raise ValueError("Expected a single 4 s HUGSIM policy trajectory.")
            return Trajectory(rollout.trajectories[0, 0, 0].cpu().numpy(), sampling)

        encoded_at = time.perf_counter()
        prefix = self._plan_first_chunk(context=context, ego_status=ego_status, calibration=calibration)
        first = prefix.trajectory
        first_done_at = time.perf_counter()
        actions = trajectory_to_local_actions(first)
        future_state = self.runtime.world_model.rollout(
            context, actions, context_window=self.runtime.context_frames,
        )
        future_ego = future_ego_status(
            ego_status, first, interval_length=self.runtime.trajectory_interval,
        )
        imagined_at = time.perf_counter()
        second_output = sample_continuation_candidates(
            self.runtime.planning_head,
            self.runtime._planning_memory(self.runtime.world_model.encode_context(future_state)),
            ego_status=future_ego,
            first_trajectory=first,
            interval_length=self.runtime.trajectory_interval,
            tail=planning.search.hugsim.tail,
        )
        second = self.runtime._candidate_trajectories(second_output, expected_batch=first.shape[0])
        batch, count, poses, _ = second.shape
        if poses != self.runtime.chunk_poses:
            raise ValueError("Learned continuations must contain four future poses.")
        target_count = len(planning.search.hugsim.tail.guidance_braking_rates_mps2)
        if count != 1 + target_count:
            raise ValueError("Expected baseline plus one continuation per guidance target.")
        origins = first[:, -1:, :].expand(-1, count, -1)
        second_global = sanitize_trajectory(transform_local_trajectory(
            origins.reshape(batch * count, 3),
            second.reshape(batch * count, poses, 3),
        )).reshape(batch, count, poses, 3)
        candidates = torch.cat([
            first[:, None].expand(-1, count, -1, -1), second_global,
        ], dim=-2)
        continuation_at = time.perf_counter()
        rollout = ClosedLoopCandidateRollout(
            context=context,
            first_output=prefix.output,
            second_output=second_output,
            first_actions=actions[:, None],
            proposal_states=future_state,
            ego_status=ego_status,
            trajectories=candidates[:, None],
            spatial_calibration=calibration,
        )
        if self._continuation_pdm_reward_selector is None:
            self._continuation_pdm_reward_selector = self.runtime._make_pdm_reward_selector(
                sampling, progress_weight=0.0,
            )
        rewards = score_candidate_rollouts(
            rollout,
            world_model=self.runtime.world_model,
            reward_model=self.runtime.reward_model,
            selector=self._continuation_pdm_reward_selector,
            routing=planning.objective.reward_routing,
            threshold=planning.objective.reward_threshold,
            prefix_cache=prefix.prefix_cache,
            max_prefix_position_error_m=planning.search.hugsim.tail.cache_max_prefix_position_error_m,
            comfort_scores_override=(
                reference_trajectory_comfort(candidates, self.runtime.trajectory_interval)[:, None]
            ),
        )
        scores = rewards.trajectory_scores[:, 0]
        executed = rewards.executed_trajectories[:, 0]
        choice = select_continuation(
            scores, rewards.routed_trajectory_components[:, 0],
            executed, prefix.executed,
            interval_length=self.runtime.trajectory_interval,
            safety_threshold=planning.objective.reward_threshold,
            score_tolerance=planning.search.hugsim.tail.search_score_tolerance,
            max_position_error_m=planning.search.hugsim.tail.search_max_prefix_position_error_m,
            max_speed_error_mps=planning.search.hugsim.tail.search_max_prefix_speed_error_mps,
            max_heading_error_rad=planning.search.hugsim.tail.search_max_prefix_heading_error_rad,
        )
        indices = choice.indices
        trajectory = candidates[torch.arange(batch, device=indices.device), indices]
        names = list(second_output["candidate_guidance_branch_names"])
        selected = int(indices[0].item())
        components = rewards.component_scores[:, 0]
        tail_components = self.runtime.reward_model.aggregate_components(
            components[:, :, self.runtime.chunk_poses:].reshape(batch * count, poses, 3),
        ).reshape(batch, count, 3)
        tail_xy = candidates[..., self.runtime.chunk_poses:, :2]
        tail_start = first[:, None, -1:, :2].expand(-1, count, -1, -1)
        tail_lengths = torch.linalg.vector_norm(
            tail_xy - torch.cat([tail_start, tail_xy[..., :-1, :]], dim=-2), dim=-1,
        ).sum(dim=-1)
        guidance_active = second_output.get("candidate_guidance_active")
        self.last_two_stage_search_audit = {
            "search_strategy": "two_stage",
            "candidate_generation": "fixed_distance6_prefix_then_guided_diffusion",
            "baseline_generation": "two_learned_chunks_with_selected_first_stage_context",
            "time_horizon": float(sampling.time_horizon),
            "first_stage": prefix.audit,
            "first_stage_reward_weights": {
                "progress": planning.objective.progress_weight,
                "ttc": planning.objective.ttc_weight,
                "comfort": planning.objective.comfort_weight,
            },
            "branch_names": names,
            "selected_index": selected,
            "selected_branch": names[selected],
            "candidate_trajectories": candidates[0].cpu().tolist(),
            "projected_trajectories": executed[0].cpu().tolist(),
            "reference_prefix_projection": prefix.executed[0].cpu().tolist(),
            "scores": scores[0].cpu().tolist(),
            "reward_component_names": ["nc", "dac", "ttc"],
            "reward_components": rewards.trajectory_components[0, 0].cpu().tolist(),
            "step_reward_components": components[0].cpu().tolist(),
            "tail_reward_components": tail_components[0].cpu().tolist(),
            "raw_progress_scores": rewards.raw_progress_scores[0, 0].cpu().tolist(),
            "progress_scores": rewards.progress_scores[0, 0].cpu().tolist(),
            "tail_forward_progress_m": rewards.executed_actions[
                0, 0, :, self.runtime.chunk_poses:, 0
            ].sum(dim=-1).clamp_min(0).cpu().tolist(),
            "comfort_scores": rewards.comfort_scores[0, 0].cpu().tolist(),
            "safety_gate_scores": rewards.safety_gate_scores[0, 0].cpu().tolist(),
            "reward_weights": {
                "progress": 0.0, "ttc": planning.objective.ttc_weight,
                "comfort": planning.objective.comfort_weight,
            },
            "guidance_target_distance_reductions_m": (
                second_output["candidate_guidance_distance_reductions_m"][0].cpu().tolist()
            ),
            "guidance_active": guidance_active[0].cpu().tolist() if guidance_active is not None else None,
            "guidance_denoising_steps": planning.search.hugsim.tail.guidance_denoising_steps,
            "guidance_mode": "adaptive",
            "tail_denoising_passes": second_output.get("tail_denoising_passes", 2),
            "prefix_reward_cache_reused": getattr(rewards, "prefix_cache_reused", False),
            "observation_cache": (
                self._inference_observation_cache.metadata
                if planning.search.hugsim.tail.cache_observations else None
            ),
            "comfort_source": "hugsim_reference",
            "candidate_search_shape": f"{len(BRANCH_NAMES)}_plus_{count}",
            "tail_path_length_m": tail_lengths[0].cpu().tolist(),
            "tail_path_length_reduction_m": (tail_lengths[0, :1] - tail_lengths[0]).cpu().tolist(),
            "selection": {
                "execution_proxy": "pdm_projection",
                "position_error_m": choice.position_error_m[0].cpu().tolist(),
                "speed_error_mps": choice.speed_error_mps[0].cpu().tolist(),
                "heading_error_rad": choice.heading_error_rad[0].cpu().tolist(),
                "prefix_cost": choice.prefix_cost[0].cpu().tolist(),
                "safe": choice.safe[0].cpu().tolist(),
                "prefix_valid": choice.prefix_valid[0].cpu().tolist(),
                "eligible": choice.eligible[0].cpu().tolist(),
                "near_best": choice.near_best[0].cpu().tolist(),
                "fallback": ["none", "prefix_constraint_relaxed", "no_safe_tail"][int(choice.fallback[0])],
                "score_tolerance": planning.search.hugsim.tail.search_score_tolerance,
                "safety_threshold": planning.objective.reward_threshold,
                "max_position_error_m": planning.search.hugsim.tail.search_max_prefix_position_error_m,
                "max_speed_error_mps": planning.search.hugsim.tail.search_max_prefix_speed_error_mps,
                "max_heading_error_rad": planning.search.hugsim.tail.search_max_prefix_heading_error_rad,
            },
            "timing_seconds": {
                "encode": encoded_at - started,
                "first_stage": first_done_at - encoded_at,
                "imagine_selected_prefix": imagined_at - first_done_at,
                "continuation_generate": continuation_at - imagined_at,
                "continuation_score_select": time.perf_counter() - continuation_at,
                "total": time.perf_counter() - started,
            },
        }
        return Trajectory(trajectory[0].cpu().numpy(), sampling)

    def _plan_first_chunk(
        self,
        *,
        context: WorldModelState,
        ego_status: torch.Tensor,
        calibration: SpatialStateCalibration,
    ) -> _FirstStage:
        """Score the six first-stage trajectories and retain the selected projection."""
        search = self.runtime._config.planning.search.hugsim
        memory = self.runtime._planning_memory(self.runtime.world_model.encode_context(context))
        sampling = TrajectorySampling(
            num_poses=self.runtime.chunk_poses, interval_length=self.runtime.trajectory_interval
        )
        candidate_count = len(BRANCH_NAMES)
        output = sample_maneuver_candidates(
            self.runtime.planning_head,
            memory,
            guidance=search.guidance,
            ego_status=ego_status,
        )
        candidates = self.runtime._candidate_trajectories(
            output, expected_batch=ego_status.shape[0]
        )
        if candidates.shape[1:] != (candidate_count, self.runtime.chunk_poses, 3):
            raise ValueError(
                f"HUGSIM requires {candidate_count} first-stage trajectories."
            )
        batch = candidates.shape[0]
        rollout = ChunkCandidateRollout(
            context=context,
            first_output=output,
            first_actions=trajectory_to_local_actions(
                candidates.reshape(batch * candidate_count, self.runtime.chunk_poses, 3)
            ).reshape(batch, candidate_count, self.runtime.chunk_poses, 3),
            ego_status=ego_status,
            trajectories=sanitize_trajectory(candidates[:, :, None]),
            spatial_calibration=calibration,
        )
        if self._chunk_pdm_reward_selector is None:
            self._chunk_pdm_reward_selector = self.runtime._make_pdm_reward_selector(sampling)
        rewards = score_candidate_rollouts(
            rollout,
            world_model=self.runtime.world_model,
            reward_model=self.runtime.reward_model,
            selector=self._chunk_pdm_reward_selector,
            routing=self.runtime._config.planning.objective.reward_routing,
            threshold=self.runtime._config.planning.objective.reward_threshold,
            retain_prefix_cache=search.tail.reuse_prefix_reward,
        )
        scores = rewards.trajectory_scores.reshape(batch, candidate_count)
        indices = select_candidate_indices(
            scores,
            min_reward_improvement=search.min_reward_improvement,
        )
        prefix_cache = None
        if search.tail.reuse_prefix_reward and rewards.prefix_cache is not None:
            flat_indices = torch.arange(batch, device=indices.device) * candidate_count + indices
            prefix_cache = rewards.prefix_cache.select(flat_indices)
        trajectory = rollout.trajectories[
            torch.arange(batch, device=indices.device), indices, 0
        ]
        executed = rewards.executed_trajectories[
            torch.arange(batch, device=indices.device), indices, 0
        ]
        selected = int(indices[0].item())
        audit = {
            "maneuver_bank": "distance6",
            "candidate_generation": "distance_geometry",
            "branch_names": list(BRANCH_NAMES),
            "lateral_scales": list(LATERAL_SCALES),
            "distance_scales": list(DISTANCE_SCALES),
            "scores": scores[0].cpu().tolist(),
            "selected_index": selected,
            "selected_branch": BRANCH_NAMES[selected],
            "time_horizon": float(sampling.time_horizon),
            # Keep scored dynamics projections distinct from the actual
            # reference plans sent to HUGSIM; neither is a simulator rollout.
            "candidate_trajectories": rollout.trajectories[0, :, 0].cpu().tolist(),
            "projected_trajectories": rewards.executed_trajectories[0, :, 0].cpu().tolist(),
            "reward_component_names": ["nc", "dac", "ttc"],
            "reward_components": rewards.trajectory_components[0, :, 0].cpu().tolist(),
            "raw_progress_scores": rewards.raw_progress_scores[0, :, 0].cpu().tolist(),
            "progress_scores": rewards.progress_scores[0, :, 0].cpu().tolist(),
            "comfort_scores": rewards.comfort_scores[0, :, 0].cpu().tolist(),
            "safety_gate_scores": rewards.safety_gate_scores[0, :, 0].cpu().tolist(),
        }
        return _FirstStage(trajectory, executed, output, audit, prefix_cache)
