"""Freeze diffusion rollouts and evaluate the two-stage GRPO objective."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Mapping

import torch

from navsim.agents.lagym.planning.model.diffusion_head import (
    DiffusionPolicyChain,
    DiffusionPolicyEvaluation,
)
from navsim.agents.lagym.planning.training.grpo import (
    NestedGroupAdvantages,
    expand_denoising_advantages,
    fixed_std_gaussian_kl,
    ppo_clipped_surrogate,
)

if TYPE_CHECKING:
    from navsim.agents.lagym.lagym_config import GRPOTrainingConfig
    from navsim.agents.lagym.planning.model.head import DiffusionPlanningHead
    from navsim.agents.lagym.planning.rollout.rollout import CandidateRewardScores


@dataclass(frozen=True)
class GRPOStageSupport:
    """Stored diffusion-policy rollout support."""

    scene_memory: torch.Tensor
    ego_status: torch.Tensor
    diffusion_chain: DiffusionPolicyChain
    reference_diffusion_means: torch.Tensor


@dataclass(frozen=True)
class NestedGRPORollout:
    """One frozen two-stage rollout reused by repeated PPO updates."""

    first: GRPOStageSupport
    second: GRPOStageSupport
    trajectory_rewards: torch.Tensor
    advantages: NestedGroupAdvantages
    reward_metrics: Dict[str, torch.Tensor]


def _evaluate_chain(
    policy: DiffusionPlanningHead,
    grpo: GRPOTrainingConfig,
    scene_memory: torch.Tensor,
    ego_status: torch.Tensor,
    chain: DiffusionPolicyChain,
) -> DiffusionPolicyEvaluation:
    return policy.evaluate_diffusion_policy(
        scene_memory,
        ego_status=ego_status,
        chain=chain,
        sampling_eta=float(grpo.diffusion_sampling_eta),
        min_sampling_std=float(grpo.diffusion_min_sampling_std),
        min_logprob_std=float(grpo.diffusion_min_logprob_std),
    )


@torch.no_grad()
def freeze_grpo_stage(
    reference_policy: DiffusionPlanningHead,
    grpo: GRPOTrainingConfig,
    *,
    stage: str,
    scene_memory: torch.Tensor,
    ego_status: torch.Tensor,
    output: Mapping[str, Any],
) -> GRPOStageSupport:
    """Cache the sampled chain and frozen policy means for KL regularization."""
    chain = output.get("diffusion_chain")
    if not isinstance(chain, DiffusionPolicyChain):
        raise RuntimeError(
            f"{stage.capitalize()}-stage continuous GRPO rollout did not "
            "return a diffusion policy chain."
        )
    chain = chain.detached()
    reference = _evaluate_chain(reference_policy, grpo, scene_memory, ego_status, chain)
    return GRPOStageSupport(
        scene_memory=scene_memory.detach(),
        ego_status=ego_status.detach(),
        diffusion_chain=chain,
        reference_diffusion_means=reference.transition_means.detach(),
    )


@torch.no_grad()
def grpo_reward_metrics(
    scores: CandidateRewardScores,
    *,
    baseline_rewards: torch.Tensor,
    baseline_raw_progress: torch.Tensor,
    baseline_safe_progress: torch.Tensor,
    progress_target_scale: float,
) -> Dict[str, torch.Tensor]:
    """Compare the sampled tree with the deterministic reference trajectory."""
    rewards = scores.trajectory_scores.float()
    raw = scores.raw_progress_scores.float()
    safe = raw * scores.safety_gate_scores.float()
    target = baseline_raw_progress * float(progress_target_scale)
    components = scores.routed_trajectory_components
    baseline_reward = baseline_rewards.mean()
    return {
        "grpo/reward_min": rewards.amin(),
        "grpo/reward_max": rewards.amax(),
        "grpo/safety_gate_mean": scores.safety_gate_scores.mean(),
        "grpo/progress_mean": scores.progress_scores.mean(),
        "grpo/raw_progress_mean": raw.mean(),
        "grpo/safe_progress_mean": safe.mean(),
        "grpo/b0_reference_raw_progress": baseline_raw_progress.mean(),
        "grpo/b0_reference_reward": baseline_reward,
        "grpo/reward_gain_vs_b0": rewards.mean() - baseline_reward,
        "grpo/b0_reference_safe_progress": baseline_safe_progress.mean(),
        "grpo/progress_target": target.mean(),
        "grpo/raw_progress_delta_vs_b0": (raw - baseline_raw_progress).mean(),
        "grpo/safe_progress_delta_vs_b0": (safe - baseline_safe_progress).mean(),
        "grpo/progress_above_b0_fraction": (raw > baseline_raw_progress).float().mean(),
        "grpo/safe_progress_above_target_fraction": (safe >= target).float().mean(),
        "grpo/comfort_mean": scores.comfort_scores.mean(),
        "grpo/nc_mean": components[..., 0].mean(),
        "grpo/dac_mean": components[..., 1].mean(),
        "grpo/ttc_mean": components[..., 2].mean(),
    }


def compute_diffusion_grpo_loss(
    policy: DiffusionPlanningHead,
    rollout: NestedGRPORollout,
    grpo: GRPOTrainingConfig,
) -> Dict[str, torch.Tensor]:
    """Compute clipped tree or flat GRPO over diffusion transitions."""
    first_chain = rollout.first.diffusion_chain
    second_chain = rollout.second.diffusion_chain
    first_reference_means = rollout.first.reference_diffusion_means
    second_reference_means = rollout.second.reference_diffusion_means

    first_current = _evaluate_chain(
        policy, grpo, rollout.first.scene_memory, rollout.first.ego_status, first_chain,
    )
    second_current = _evaluate_chain(
        policy, grpo, rollout.second.scene_memory, rollout.second.ego_status, second_chain,
    )
    first_steps = first_current.transition_log_probs.shape[-1]
    second_steps = second_current.transition_log_probs.shape[-1]
    if first_steps != second_steps:
        raise ValueError(
            "First and second diffusion stages must use the same number "
            "of denoising transitions."
        )
    train_steps = int(grpo.diffusion_train_denoising_steps)
    transition_slice = slice(first_steps - train_steps, first_steps)

    first_advantages = expand_denoising_advantages(
        rollout.advantages.first_advantages,
        num_denoising_steps=first_steps,
        train_denoising_steps=train_steps,
        discount=float(grpo.diffusion_denoising_discount),
    )
    first_log_probs = first_current.transition_log_probs[
        ..., transition_slice
    ]
    first_old_log_probs = first_chain.evaluation.transition_log_probs[
        ..., transition_slice
    ]
    if rollout.advantages.first_advantages.ndim == 3:
        # Flat GRPO: each complete trajectory updates both decisions.
        # Repeat the shared prefix's probability for every child before
        # PPO clipping: averaging mixed-sign advantages first changes
        # the clipped objective. The final leaf mean keeps loss scale
        # unchanged; this does not add optimizer steps or a K2 factor.
        first_log_probs = first_log_probs.unsqueeze(-2).expand_as(
            first_advantages
        )
        first_old_log_probs = first_old_log_probs.unsqueeze(-2).expand_as(
            first_advantages
        )
    first_policy = ppo_clipped_surrogate(
        first_log_probs,
        first_old_log_probs,
        first_advantages,
        clip_epsilon=float(grpo.diffusion_clip_epsilon),
    )

    second_base_advantages = rollout.advantages.second_advantages.reshape(
        second_current.transition_log_probs.shape[:-1]
    )
    second_advantages = expand_denoising_advantages(
        second_base_advantages,
        num_denoising_steps=second_steps,
        train_denoising_steps=train_steps,
        discount=float(grpo.diffusion_denoising_discount),
    )
    second_policy = ppo_clipped_surrogate(
        second_current.transition_log_probs[..., transition_slice],
        second_chain.evaluation.transition_log_probs[
            ..., transition_slice
        ],
        second_advantages,
        clip_epsilon=float(grpo.diffusion_clip_epsilon),
    )

    first_kl = fixed_std_gaussian_kl(
        first_current.transition_means[..., transition_slice, :, :],
        first_reference_means[..., transition_slice, :, :],
        first_current.logprob_stds[transition_slice],
    )
    second_kl = fixed_std_gaussian_kl(
        second_current.transition_means[..., transition_slice, :, :],
        second_reference_means[..., transition_slice, :, :],
        second_current.logprob_stds[transition_slice],
    )
    reference_kl = 0.5 * (first_kl + second_kl)
    logprob_stds = torch.cat(
        [
            first_current.logprob_stds[transition_slice],
            second_current.logprob_stds[transition_slice],
        ]
    ).float()
    entropy = (
        0.5
        * torch.log(
            2.0 * math.pi * math.e * logprob_stds.square()
        )
    ).mean()

    loss = (
        float(grpo.first_stage_weight) * first_policy.loss
        + float(grpo.second_stage_weight) * second_policy.loss
        + float(grpo.reference_kl_weight) * reference_kl
    )
    return {
        "loss": loss,
        "grpo/flat_advantages": loss.new_tensor(
            float(rollout.advantages.first_advantages.ndim == 3)
        ),
        "grpo/trajectories_per_scene": loss.new_tensor(
            float(
                rollout.trajectory_rewards.shape[1]
                * rollout.trajectory_rewards.shape[2]
            )
        ),
        "loss_policy_first": first_policy.loss.detach(),
        "loss_policy_second": second_policy.loss.detach(),
        "grpo/reference_kl": reference_kl.detach(),
        "grpo/reference_kl_first": first_kl.detach(),
        "grpo/reference_kl_second": second_kl.detach(),
        "grpo/entropy": entropy.detach(),
        "grpo/diffusion_sampling_std": torch.cat(
            [
                first_current.sampling_stds[transition_slice],
                second_current.sampling_stds[transition_slice],
            ]
        ).float().mean().detach(),
        "grpo/diffusion_logprob_std": (
            logprob_stds.mean().detach()
        ),
        "grpo/diffusion_train_steps": loss.new_tensor(
            float(train_steps)
        ),
        **rollout.reward_metrics,
        **first_policy.metrics(prefix="grpo/diffusion_first"),
        **second_policy.metrics(prefix="grpo/diffusion_second"),
    }
