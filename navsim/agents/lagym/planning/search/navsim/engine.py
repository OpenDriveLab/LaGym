"""NAVSIM candidate generation, proxy scoring, and inference selection."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Tuple

import torch

from navsim.agents.lagym.common.spatial_state import SpatialStateCalibration
from navsim.agents.lagym.planning.rollout.rollout import (
    CandidateRewardScores,
    ClosedLoopCandidateRollout,
    SearchRuntime,
    StageSampler,
    evaluate_candidate_rollouts,
    expand_candidate_tree,
)
from navsim.agents.lagym.planning.search.config import NavsimSearchConfig
from navsim.agents.lagym.planning.search.navsim.sampling import sample_stage
from navsim.agents.lagym.world_model.state import WorldModelState
from navsim.common.dataclasses import AgentInput, Trajectory


@dataclass(frozen=True)
class NavsimRanking:
    """Flat scores [B, K1*K2] and one required improvement over B0 per scene."""

    scores: torch.Tensor
    margins: torch.Tensor

    @property
    def indices(self) -> torch.Tensor:
        if not torch.isfinite(self.scores).all():
            raise ValueError("NAVSIM selection scores must be finite.")
        best, indices = self.scores.max(dim=1)
        return torch.where(best - self.scores[:, 0] > self.margins, indices, 0)


class NavsimSearchEngine:
    """Run NAVSIM inference; GRPO uses the shared rollout/scoring helpers directly."""

    def __init__(self, runtime: SearchRuntime) -> None:
        self.runtime = runtime

    @property
    def config(self) -> NavsimSearchConfig:
        """Reflect current settings without caching mutable training configuration."""
        return self.runtime._config.planning.search.navsim

    @property
    def stage_sampler(self) -> StageSampler:
        """Bind current guidance settings for both search and benchmark rollouts."""
        return partial(sample_stage, guidance=self.config.guidance)

    @staticmethod
    def _require_inference_candidates(rollout: ClosedLoopCandidateRollout) -> None:
        if any("diffusion_chain" in output for output in (rollout.first_output, rollout.second_output)):
            raise ValueError(
                "NAVSIM inference search does not accept GRPO/DPPO diffusion chains; "
                "use the shared rollout and reward-scoring helpers for training."
            )

    def generate_candidates(
        self,
        *,
        context: WorldModelState,
        ego_status: torch.Tensor,
        spatial_calibration: SpatialStateCalibration,
    ) -> ClosedLoopCandidateRollout:
        """Generate guided inference proposals, or unguided proposals for ablation.

        All branches share one reproducible initial noise tensor; guidance and
        the resulting imagined contexts create candidate differences. Disabling
        guidance is a shared-noise control, without stochastic denoising. B0
        inference generates one fixed-noise proposal without this search path.
        """
        config = self.config
        rollout = expand_candidate_tree(
            self.runtime,
            context=context,
            ego_status=ego_status,
            spatial_calibration=spatial_calibration,
            first_stage_candidates=config.first_stage_candidates,
            second_stage_candidates=config.second_stage_candidates,
            stage_sampler=self.stage_sampler,
        )
        self._require_inference_candidates(rollout)
        return rollout

    def score_candidates(self, rollout: ClosedLoopCandidateRollout) -> CandidateRewardScores:
        """Score PDM-executed actions with the learned-safety proxy objective."""
        self._require_inference_candidates(rollout)
        return evaluate_candidate_rollouts(self.runtime, rollout)

    @torch.no_grad()
    def rank_candidates(
        self, rollout: ClosedLoopCandidateRollout, rewards: CandidateRewardScores,
    ) -> NavsimRanking:
        """Rerank the tree without changing the reward model's predictions."""
        self._require_inference_candidates(rollout)
        config = self.config
        rule = config.selection
        # Use the same precision and parent-major order as saved-bank replay.
        reward = rewards.trajectory_scores.flatten(1, 2).double()
        if not rule.enabled:
            return NavsimRanking(reward, torch.full_like(reward[:, 0], config.min_reward_improvement))

        raw = rollout.trajectories.flatten(1, 2).double()
        executed = rewards.executed_trajectories.flatten(1, 2).double()
        progress = rewards.raw_progress_scores.flatten(1, 2).double()
        ttc = rewards.trajectory_components[..., 2].flatten(1, 2).double()
        quality = (reward + ttc) / 2
        # Compare the first chunk (2 s) to the original, unprojected B0 plan.
        first = raw[:, :, :self.runtime.chunk_poses, :2]
        baseline = first[:, :1]
        p0 = progress[:, :1]

        # Ordinary travel: avoid drifting away from B0 or losing forward progress.
        ade = torch.linalg.vector_norm(first - baseline, dim=-1).mean(-1)
        shortfall = (p0 - progress).clamp_min(0) / p0.clamp_min(5.0)
        ordinary_score = quality - (rule.near_cost * ade + shortfall)

        # Similar progress: penalize only extra heading variation over all poses.
        delta = raw[..., 2].diff(dim=-1)
        turn = torch.atan2(delta.sin(), delta.cos()).abs().sum(-1)
        close_score = quality - (turn - turn[:, :1]).clamp_min(0)

        # Long travel takes priority. Penalize peak tracking error and guidance changes.
        projected = executed[:, :, :self.runtime.chunk_poses, :2]
        peak = torch.linalg.vector_norm(projected - baseline, dim=-1).amax(-1)
        parent = rollout.first_output.get("candidate_guidance_lateral_offset_m")
        child = rollout.second_output.get("candidate_guidance_lateral_offset_m")
        if (parent is None) != (child is None):
            raise ValueError("NAVSIM guidance offsets must be provided for both stages or neither.")
        offset_change = 0.0
        if parent is not None:
            # One parent offset per root, one child offset per full trajectory.
            child = child.double().reshape(rollout.candidate_shape)
            offset_change = (parent.double().unsqueeze(-1) - child).abs().flatten(1)
        far_score = reward - rule.tracking_cost * (peak + 0.5 * offset_change)

        far = p0[:, 0] > rule.far_m
        close = progress.std(dim=1, unbiased=False) <= rule.spread_m
        scores = torch.where(far[:, None], far_score, torch.where(close[:, None], close_score, ordinary_score))
        margins = torch.full_like(p0[:, 0], rule.margin).masked_fill(far, rule.far_margin)
        return NavsimRanking(scores, margins)

    def select_candidate(
        self, rollout: ClosedLoopCandidateRollout, rewards: CandidateRewardScores,
    ) -> torch.Tensor:
        """Return the selected raw proposal, keeping B0 on ties and at the margin."""
        indices = self.rank_candidates(rollout, rewards).indices
        batch = torch.arange(len(indices), device=indices.device)
        return rollout.trajectories.flatten(1, 2)[batch, indices]

    def search_candidates(
        self,
        *,
        context: WorldModelState,
        ego_status: torch.Tensor,
        spatial_calibration: SpatialStateCalibration,
    ) -> Tuple[
        ClosedLoopCandidateRollout,
        CandidateRewardScores,
        torch.Tensor,
    ]:
        """Generate, score, and select while preserving the public tuple contract."""
        rollout = self.generate_candidates(
            context=context,
            ego_status=ego_status,
            spatial_calibration=spatial_calibration,
        )
        rewards = self.score_candidates(rollout)
        return rollout, rewards, self.select_candidate(rollout, rewards)

    @torch.no_grad()
    def compute_trajectory(
        self,
        agent_input: AgentInput,
        scene: Any = None,
    ) -> Trajectory:
        del scene
        self.runtime.eval()
        features = self.runtime._build_inference_features(agent_input)
        encoder = self.runtime.observation_encoder
        if encoder is None:
            raise RuntimeError("Observation encoder is not initialized.")
        context = encoder(features["lagym_context_images"].float())
        ego_status = features["lagym_ego_status"].float()
        if self.runtime._config.planning.search.navsim.enabled:
            _, _, trajectory = self.search_candidates(
                context=context,
                ego_status=ego_status,
                spatial_calibration=self.runtime._spatial_calibration(features),
            )
        else:
            _, _, trajectory = self.runtime._closed_loop_predict(
                context=context,
                ego_status=ego_status,
                trajectory_target=None,
            )
        return Trajectory(
            trajectory[0, : self.runtime.num_eval_poses].cpu().numpy(),
            self.runtime._config.data.trajectory_sampling,
        )
