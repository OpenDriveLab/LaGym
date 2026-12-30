"""Pure PyTorch objectives for two-stage tree and flat GRPO training.

The G1 objective uses one complete-trajectory reward for both decisions.  A
first-stage action is valued by the mean reward of its second-stage children,
while each second-stage action is compared only with siblings that share the
same first-stage parent. The flat ablation normalizes all complete trajectories
within each scene and assigns each leaf's advantage to both decisions.
This module intentionally contains no rollout or
optimizer logic so that the same math can be tested independently and reused
by different training loops.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch


def _population_std(values: torch.Tensor) -> torch.Tensor:
    """Return a scalar population standard deviation without singleton NaNs."""

    centered = values - values.mean()
    return centered.square().mean().sqrt()


def _validate_floating_tensor(
    values: torch.Tensor,
    *,
    name: str,
) -> None:
    if not values.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor.")
    if not bool(torch.isfinite(values.detach()).all()):
        raise FloatingPointError(f"{name} contains non-finite values.")


@dataclass(frozen=True)
class NestedGroupMetrics:
    """Detached scalar diagnostics for the selected group normalization."""

    reward_mean: torch.Tensor
    reward_std: torch.Tensor
    first_value_mean: torch.Tensor
    first_value_std: torch.Tensor
    first_advantage_mean: torch.Tensor
    first_advantage_std: torch.Tensor
    second_advantage_mean: torch.Tensor
    second_advantage_std: torch.Tensor
    first_degenerate_fraction: torch.Tensor
    second_degenerate_fraction: torch.Tensor

    def as_dict(self, prefix: str = "grpo") -> Dict[str, torch.Tensor]:
        """Return logging-ready scalar tensors."""

        key = f"{prefix}/" if prefix else ""
        return {
            f"{key}reward_mean": self.reward_mean,
            f"{key}reward_std": self.reward_std,
            f"{key}first_value_mean": self.first_value_mean,
            f"{key}first_value_std": self.first_value_std,
            f"{key}first_advantage_mean": self.first_advantage_mean,
            f"{key}first_advantage_std": self.first_advantage_std,
            f"{key}second_advantage_mean": self.second_advantage_mean,
            f"{key}second_advantage_std": self.second_advantage_std,
            f"{key}first_degenerate_fraction": (
                self.first_degenerate_fraction
            ),
            f"{key}second_degenerate_fraction": (
                self.second_degenerate_fraction
            ),
        }


@dataclass(frozen=True)
class NestedGroupAdvantages:
    """Values and advantages attached to a ``[B, K1, K2]`` reward tree.

    Tree mode has ``[B,K1]`` first advantages and ``[B,K1,K2]`` second
    advantages. Flat mode has identical ``[B,K1,K2]`` advantages for both
    stages; first-stage log probabilities must be repeated per leaf before
    clipping, without averaging these advantages first.
    ``first_non_degenerate`` has shape ``[B]`` and
    ``second_non_degenerate`` has shape ``[B, K1]``. Flat mode repeats the
    scene validity mask across parents. Degenerate groups have
    exactly zero advantage, so they cannot create policy-gradient updates.
    """

    first_values: torch.Tensor
    first_advantages: torch.Tensor
    second_advantages: torch.Tensor
    first_non_degenerate: torch.Tensor
    second_non_degenerate: torch.Tensor
    metrics: NestedGroupMetrics


def _normalize_groups(
    values: torch.Tensor,
    *,
    dim: int,
    epsilon: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    mean = values.mean(dim=dim, keepdim=True)
    centered = values - mean
    std = centered.square().mean(dim=dim, keepdim=True).sqrt()
    non_degenerate = std > epsilon
    normalized = centered / (std + epsilon)
    normalized = torch.where(
        non_degenerate.expand_as(normalized),
        normalized,
        torch.zeros_like(normalized),
    )
    return normalized, non_degenerate.squeeze(dim)


def compute_group_advantages(
    trajectory_rewards: torch.Tensor,
    *,
    mode: str = "tree",
    epsilon: float = 1e-6,
) -> NestedGroupAdvantages:
    """Compute tree or flat first- and second-stage advantages.

    Args:
        trajectory_rewards: Complete 4-second rewards with shape
            ``[batch, first_candidates, second_candidates]``.
        mode: ``tree`` uses parent continuation values and sibling groups;
            ``flat`` normalizes all ``K1*K2`` leaves per scene, never across
            scenes, and shares each trajectory advantage across both stages.
        epsilon: A group with population standard deviation no greater than
            this value is treated as degenerate and receives zero advantage.

    Returns:
        Detached continuation values, normalized advantages, validity masks,
        and scalar diagnostics.  The first-stage continuation value is
        ``trajectory_rewards.mean(dim=-1)``.  First-stage advantages are
        normalized over first candidates, and second-stage advantages are
        normalized over siblings under each first-stage parent in tree mode.
        In flat mode both stages retain the full per-leaf advantage tensor.
    """

    if mode not in {"tree", "flat"}:
        raise ValueError("mode must be 'tree' or 'flat'.")
    if trajectory_rewards.ndim != 3:
        raise ValueError(
            "trajectory_rewards must have shape [B,K1,K2], got "
            f"{tuple(trajectory_rewards.shape)}."
        )
    if any(size <= 0 for size in trajectory_rewards.shape):
        raise ValueError("trajectory_rewards dimensions must all be positive.")
    if epsilon <= 0.0:
        raise ValueError("epsilon must be positive.")
    _validate_floating_tensor(
        trajectory_rewards,
        name="trajectory_rewards",
    )

    rewards = trajectory_rewards.detach()
    first_values = rewards.mean(dim=-1)
    if mode == "tree":
        first_advantages, first_non_degenerate = _normalize_groups(
            first_values,
            dim=-1,
            epsilon=float(epsilon),
        )
        second_advantages, second_non_degenerate = _normalize_groups(
            rewards,
            dim=-1,
            epsilon=float(epsilon),
        )
    else:
        flat_advantages, first_non_degenerate = _normalize_groups(
            rewards.flatten(start_dim=1),
            dim=-1,
            epsilon=float(epsilon),
        )
        first_advantages = flat_advantages.reshape_as(rewards)
        second_advantages = first_advantages
        second_non_degenerate = first_non_degenerate.unsqueeze(-1).expand_as(
            first_values
        )

    metrics = NestedGroupMetrics(
        reward_mean=rewards.mean().detach(),
        reward_std=_population_std(rewards).detach(),
        first_value_mean=first_values.mean().detach(),
        first_value_std=_population_std(first_values).detach(),
        first_advantage_mean=first_advantages.mean().detach(),
        first_advantage_std=_population_std(first_advantages).detach(),
        second_advantage_mean=second_advantages.mean().detach(),
        second_advantage_std=_population_std(second_advantages).detach(),
        first_degenerate_fraction=(
            (~first_non_degenerate).to(dtype=rewards.dtype).mean().detach()
        ),
        second_degenerate_fraction=(
            (~second_non_degenerate).to(dtype=rewards.dtype).mean().detach()
        ),
    )
    return NestedGroupAdvantages(
        first_values=first_values,
        first_advantages=first_advantages,
        second_advantages=second_advantages,
        first_non_degenerate=first_non_degenerate,
        second_non_degenerate=second_non_degenerate,
        metrics=metrics,
    )


@dataclass(frozen=True)
class ClippedSurrogateOutput:
    """PPO clipped-surrogate loss and logging diagnostics."""

    loss: torch.Tensor
    objective: torch.Tensor
    ratio: torch.Tensor
    surrogate: torch.Tensor
    unclipped_surrogate: torch.Tensor
    clipped_surrogate: torch.Tensor
    clip_fraction: torch.Tensor
    approx_kl: torch.Tensor
    ratio_mean: torch.Tensor
    ratio_std: torch.Tensor

    def metrics(self, prefix: str = "grpo") -> Dict[str, torch.Tensor]:
        """Return detached scalar tensors suitable for trainer logging."""

        key = f"{prefix}/" if prefix else ""
        return {
            f"{key}loss": self.loss.detach(),
            f"{key}objective": self.objective.detach(),
            f"{key}ratio_mean": self.ratio_mean,
            f"{key}ratio_std": self.ratio_std,
            f"{key}clip_fraction": self.clip_fraction,
            f"{key}approx_kl": self.approx_kl,
        }


def ppo_clipped_surrogate(
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    *,
    clip_epsilon: float = 0.2,
) -> ClippedSurrogateOutput:
    """Compute the PPO clipped surrogate used by each G1 policy stage.

    ``old_log_probs`` and ``advantages`` are detached inside this function.
    All three inputs must have the same shape; for G1 these are normally
    ``[B,K1]`` for stage one and ``[B,K1,K2]`` for stage two.
    """

    if current_log_probs.shape != old_log_probs.shape:
        raise ValueError(
            "current_log_probs and old_log_probs must have the same shape, "
            f"got {tuple(current_log_probs.shape)} and "
            f"{tuple(old_log_probs.shape)}."
        )
    if current_log_probs.shape != advantages.shape:
        raise ValueError(
            "log probabilities and advantages must have the same shape, got "
            f"{tuple(current_log_probs.shape)} and {tuple(advantages.shape)}."
        )
    if current_log_probs.numel() == 0:
        raise ValueError("PPO inputs must be non-empty.")
    if clip_epsilon <= 0.0:
        raise ValueError("clip_epsilon must be positive.")
    _validate_floating_tensor(
        current_log_probs,
        name="current_log_probs",
    )
    _validate_floating_tensor(old_log_probs, name="old_log_probs")
    _validate_floating_tensor(advantages, name="advantages")

    old = old_log_probs.detach()
    advantage = advantages.detach()
    log_ratio = current_log_probs - old
    ratio = log_ratio.exp()
    clipped_ratio = ratio.clamp(
        1.0 - float(clip_epsilon),
        1.0 + float(clip_epsilon),
    )
    unclipped_surrogate = ratio * advantage
    clipped_surrogate = clipped_ratio * advantage
    surrogate = torch.minimum(unclipped_surrogate, clipped_surrogate)
    objective = surrogate.mean()
    loss = -objective

    outside_clip = (ratio - 1.0).abs() > float(clip_epsilon)
    approx_kl = ((ratio - 1.0) - log_ratio).mean().detach()
    return ClippedSurrogateOutput(
        loss=loss,
        objective=objective,
        ratio=ratio,
        surrogate=surrogate,
        unclipped_surrogate=unclipped_surrogate,
        clipped_surrogate=clipped_surrogate,
        clip_fraction=outside_clip.to(dtype=ratio.dtype).mean().detach(),
        approx_kl=approx_kl,
        ratio_mean=ratio.mean().detach(),
        ratio_std=_population_std(ratio).detach(),
    )


def expand_denoising_advantages(
    advantages: torch.Tensor,
    *,
    num_denoising_steps: int,
    train_denoising_steps: int,
    discount: float,
) -> torch.Tensor:
    """Broadcast action advantages over the optimized denoising transitions.

    The final reverse-diffusion transition receives unit weight. Earlier
    transitions are discounted by their distance from the final action.
    """

    if advantages.numel() == 0:
        raise ValueError("advantages must be non-empty.")
    _validate_floating_tensor(advantages, name="advantages")
    if num_denoising_steps <= 0:
        raise ValueError("num_denoising_steps must be positive.")
    if not 0 < train_denoising_steps <= num_denoising_steps:
        raise ValueError(
            "train_denoising_steps must be in [1, num_denoising_steps]."
        )
    if not 0.0 < discount <= 1.0:
        raise ValueError("discount must be in (0, 1].")

    exponents = torch.arange(
        num_denoising_steps - 1,
        -1,
        -1,
        device=advantages.device,
        dtype=advantages.dtype,
    )
    weights = advantages.new_tensor(float(discount)).pow(exponents)
    weights = weights[-train_denoising_steps:]
    return advantages.detach().unsqueeze(-1) * weights


def fixed_std_gaussian_kl(
    current_means: torch.Tensor,
    reference_means: torch.Tensor,
    logprob_stds: torch.Tensor,
) -> torch.Tensor:
    """Return mean ``KL(current || reference)`` for equal diagonal stds.

    Means have shape ``[..., S, H, D]`` and ``logprob_stds`` has shape
    ``[S]``. The result is averaged over transitions and action dimensions.
    """

    if current_means.shape != reference_means.shape:
        raise ValueError(
            "Current and reference means must have the same shape, got "
            f"{tuple(current_means.shape)} and "
            f"{tuple(reference_means.shape)}."
        )
    if current_means.ndim < 3:
        raise ValueError("Diffusion means must include [S,H,D] dimensions.")
    if logprob_stds.shape != (current_means.shape[-3],):
        raise ValueError(
            "logprob_stds must have one value per denoising transition."
        )
    _validate_floating_tensor(current_means, name="current_means")
    _validate_floating_tensor(reference_means, name="reference_means")
    _validate_floating_tensor(logprob_stds, name="logprob_stds")
    if bool((logprob_stds.detach() <= 0.0).any()):
        raise ValueError("logprob_stds must be positive.")

    means = current_means.float()
    reference = reference_means.detach().float()
    view_shape = [1] * means.ndim
    view_shape[-3] = logprob_stds.shape[0]
    std = logprob_stds.detach().float().view(view_shape)
    return (0.5 * ((means - reference) / std).square()).mean()


__all__ = [
    "ClippedSurrogateOutput",
    "NestedGroupAdvantages",
    "NestedGroupMetrics",
    "compute_group_advantages",
    "expand_denoising_advantages",
    "fixed_std_gaussian_kl",
    "ppo_clipped_surrogate",
]
