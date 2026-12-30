"""Pure conditional diffusion policy for trajectory planning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrajectoryGuidance(Protocol):
    """Inference-only corrections to physical denoiser predictions."""

    denoising_steps: int

    @property
    def active_branches(self) -> torch.Tensor: ...

    def apply(
        self, physical: torch.Tensor, *, step: int, total_steps: int
    ) -> torch.Tensor: ...


def _wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


@dataclass(frozen=True)
class DiffusionPolicyEvaluation:
    """Policy statistics evaluated on a stored reverse-diffusion chain.

    Transition tensors use ``[B, K, S, H, 3]`` while log-probabilities use
    ``[B, K, S]``. ``K`` is the number of Gaussian trajectory samples and
    ``S`` is the number of reverse-diffusion transitions.
    """

    transition_means: torch.Tensor
    transition_log_probs: torch.Tensor
    sampling_stds: torch.Tensor
    logprob_stds: torch.Tensor


@dataclass(frozen=True)
class DiffusionPolicyChain:
    """A sampled reverse-diffusion trajectory with replay information."""

    states: torch.Tensor
    timesteps: torch.Tensor
    next_timesteps: torch.Tensor
    evaluation: DiffusionPolicyEvaluation

    def detached(self) -> "DiffusionPolicyChain":
        """Detach all rollout tensors before repeated PPO updates."""

        return DiffusionPolicyChain(
            states=self.states.detach(),
            timesteps=self.timesteps.detach(),
            next_timesteps=self.next_timesteps.detach(),
            evaluation=DiffusionPolicyEvaluation(
                transition_means=self.evaluation.transition_means.detach(),
                transition_log_probs=(
                    self.evaluation.transition_log_probs.detach()
                ),
                sampling_stds=self.evaluation.sampling_stds.detach(),
                logprob_stds=self.evaluation.logprob_stds.detach(),
            ),
        )


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        if half == 0:
            return timesteps.float().unsqueeze(-1)
        frequency = torch.exp(
            -math.log(10000.0)
            * torch.arange(
                half,
                device=timesteps.device,
                dtype=torch.float32,
            )
            / max(half - 1, 1)
        )
        phase = timesteps.float().unsqueeze(-1) * frequency.unsqueeze(0)
        embedding = torch.cat([phase.sin(), phase.cos()], dim=-1)
        if embedding.shape[-1] < self.dim:
            embedding = F.pad(
                embedding,
                (0, self.dim - embedding.shape[-1]),
            )
        return embedding


class PureDiffusionTrajectoryModel(nn.Module):
    """Generate trajectories directly from Gaussian noise and scene context."""

    def __init__(
        self,
        *,
        scene_dim: int,
        num_poses: int,
        d_model: int,
        num_heads: int,
        depth: int,
        mlp_ratio: float,
        dropout: float,
        trajectory_scale: Tuple[float, float, float],
        diffusion_train_timesteps: int,
        diffusion_inference_steps: int,
        inference_noise_scale: float,
        deterministic_noise_seed: int,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                "diffusion_d_model must be divisible by num_heads."
            )
        if diffusion_train_timesteps <= 1:
            raise ValueError(
                "diffusion_train_timesteps must be greater than one."
            )
        if not 1 <= diffusion_inference_steps <= diffusion_train_timesteps:
            raise ValueError(
                "diffusion_inference_steps must be in "
                "[1, diffusion_train_timesteps]."
            )
        if not math.isfinite(inference_noise_scale) or inference_noise_scale <= 0:
            raise ValueError("inference_noise_scale must be positive.")
        if deterministic_noise_seed < 0:
            raise ValueError("deterministic_noise_seed must be non-negative.")

        self.num_poses = int(num_poses)
        self.d_model = int(d_model)
        self.diffusion_train_timesteps = int(diffusion_train_timesteps)
        self.diffusion_inference_steps = int(diffusion_inference_steps)
        self.inference_noise_scale = float(inference_noise_scale)
        self.deterministic_noise_seed = int(deterministic_noise_seed)

        scale = torch.tensor(trajectory_scale, dtype=torch.float32)
        if scale.shape != (3,) or bool((scale <= 0).any()):
            raise ValueError(
                "trajectory_scale must contain three positive values."
            )
        self.register_buffer("trajectory_scale", scale, persistent=True)

        beta_start = 1e-4
        beta_end = 2e-2
        betas = torch.linspace(
            math.sqrt(beta_start),
            math.sqrt(beta_end),
            self.diffusion_train_timesteps,
            dtype=torch.float32,
        ).square()
        alpha_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer(
            "alpha_cumprod",
            alpha_cumprod,
            persistent=True,
        )

        self.scene_proj = nn.Sequential(
            nn.LayerNorm(int(scene_dim)),
            nn.Linear(int(scene_dim), self.d_model),
        )
        self.status_proj = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.trajectory_proj = nn.Linear(3, self.d_model)
        self.pose_embedding = nn.Parameter(
            torch.empty(self.num_poses, self.d_model)
        )
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(self.d_model),
            nn.Linear(self.d_model, self.d_model * 4),
            nn.SiLU(),
            nn.Linear(self.d_model * 4, self.d_model),
        )

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=self.d_model,
            nhead=int(num_heads),
            dim_feedforward=int(self.d_model * float(mlp_ratio)),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=int(depth),
            norm=nn.LayerNorm(self.d_model),
        )
        self.trajectory_output = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, 3),
        )

        nn.init.normal_(self.pose_embedding, std=0.02)
        nn.init.zeros_(self.trajectory_output[-1].weight)
        nn.init.zeros_(self.trajectory_output[-1].bias)

    def normalize_trajectory(self, trajectory: torch.Tensor) -> torch.Tensor:
        scale = self.trajectory_scale.to(
            device=trajectory.device,
            dtype=trajectory.dtype,
        )
        return torch.cat(
            [
                trajectory[..., :2] / scale[:2],
                _wrap_angle(trajectory[..., 2:3]) / scale[2],
            ],
            dim=-1,
        )

    def denormalize_trajectory(self, trajectory: torch.Tensor) -> torch.Tensor:
        scale = self.trajectory_scale.to(
            device=trajectory.device,
            dtype=trajectory.dtype,
        )
        return torch.cat(
            [
                trajectory[..., :2] * scale[:2],
                _wrap_angle(trajectory[..., 2:3] * scale[2]),
            ],
            dim=-1,
        )

    def training_forward(
        self,
        scene_memory: torch.Tensor,
        ego_status: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Denoise a forward-diffused ground-truth trajectory."""

        if target.shape[1:] != (self.num_poses, 3):
            raise ValueError(
                f"Expected target [B,{self.num_poses},3], got "
                f"{tuple(target.shape)}."
            )
        target_normalized = self.normalize_trajectory(target)
        timestep = torch.randint(
            low=0,
            high=self.diffusion_train_timesteps,
            size=(target.shape[0],),
            device=target.device,
        )
        alpha = self.alpha_cumprod[timestep].to(dtype=target.dtype)
        noise = torch.randn_like(target_normalized)
        noisy_target = (
            alpha.sqrt()[:, None, None] * target_normalized
            + (1.0 - alpha).sqrt()[:, None, None] * noise
        )
        prediction = self._denoise(
            noisy_target[:, None],
            timestep,
            scene_memory,
            ego_status,
        )
        predicted_normalized = prediction[:, 0]
        predicted = self.denormalize_trajectory(predicted_normalized)
        return {
            "trajectory": predicted,
            "trajectory_normalized": predicted_normalized,
            "target_normalized": target_normalized,
            "diffusion_timestep": timestep,
        }

    def shared_initial_noise(self, memory: torch.Tensor, count: int) -> torch.Tensor:
        """Broadcast a single deterministic draw. Only sample() applies noise scaling."""
        return self._initial_noise(
            batch=memory.shape[0],
            count=1,
            device=memory.device,
            dtype=memory.dtype,
            initial_noise=None,
            random=False,
        ).expand(-1, count, -1, -1)

    def sample(
        self,
        scene_memory: torch.Tensor,
        ego_status: torch.Tensor,
        *,
        num_candidates: int = 1,
        noise_scale: Optional[float] = None,
        initial_noise: Optional[torch.Tensor] = None,
        random_initial_noise: bool = False,
        stochastic: bool = False,
        sampling_eta: float = 0.0,
        min_sampling_std: float = 0.0,
        min_logprob_std: float = 1e-3,
        return_chain: bool = False,
        search_guidance: Optional[TrajectoryGuidance] = None,
    ) -> Dict[str, Any]:
        """Sample ``K`` trajectories from the conditional diffusion policy."""

        batch = scene_memory.shape[0]
        count = int(num_candidates)
        if count <= 0:
            raise ValueError("num_candidates must be positive.")
        if search_guidance is not None and (stochastic or return_chain):
            raise ValueError("Search guidance must not be used with DPPO sampling/replay.")
        if not math.isfinite(float(sampling_eta)) or sampling_eta < 0.0:
            raise ValueError("sampling_eta must be finite and non-negative.")
        if (
            not math.isfinite(float(min_sampling_std))
            or min_sampling_std < 0.0
        ):
            raise ValueError("min_sampling_std must be non-negative.")
        if (
            not math.isfinite(float(min_logprob_std))
            or min_logprob_std <= 0.0
        ):
            raise ValueError("min_logprob_std must be positive.")
        if min_logprob_std < min_sampling_std:
            raise ValueError(
                "min_logprob_std must be at least min_sampling_std."
            )

        resolved_noise_scale = (
            self.inference_noise_scale
            if noise_scale is None
            else float(noise_scale)
        )
        if (
            not math.isfinite(resolved_noise_scale)
            or resolved_noise_scale <= 0.0
        ):
            raise ValueError("noise_scale must be finite and positive.")
        sample = self._initial_noise(
            batch=batch,
            count=count,
            device=scene_memory.device,
            dtype=scene_memory.dtype,
            initial_noise=initial_noise,
            random=bool(random_initial_noise),
        )
        sample = sample * resolved_noise_scale

        timesteps = self._sampling_timesteps(scene_memory.device)
        next_timesteps = torch.cat(
            [timesteps[1:], timesteps.new_tensor([-1])],
            dim=0,
        )
        chain_states = [sample] if return_chain else []
        transition_means = []
        transition_log_probs = []
        sampling_stds = []
        logprob_stds = []
        for step, (timestep_value, next_timestep) in enumerate(
            zip(timesteps, next_timesteps)
        ):
            timestep = timestep_value.expand(batch)
            predicted_x0 = self._denoise(
                sample,
                timestep,
                scene_memory,
                ego_status,
            )
            if (
                search_guidance is not None
                and step >= len(timesteps) - search_guidance.denoising_steps
            ):
                guided = search_guidance.apply(
                    self.denormalize_trajectory(predicted_x0),
                    step=step,
                    total_steps=len(timesteps),
                )
                normalized = self.normalize_trajectory(guided)
                active = search_guidance.active_branches[..., None, None]
                predicted_x0 = torch.where(active, normalized, predicted_x0)
            transition_mean, ddim_std = self._ddim_transition(
                sample,
                predicted_x0,
                timestep=timestep_value,
                next_timestep=next_timestep,
                eta=float(sampling_eta) if stochastic else 0.0,
            )
            sampling_std = torch.maximum(
                ddim_std,
                ddim_std.new_tensor(
                    float(min_sampling_std) if stochastic else 0.0
                ),
            )
            next_sample = transition_mean
            if stochastic:
                next_sample = (
                    transition_mean
                    + sampling_std * torch.randn_like(transition_mean)
                )
            if return_chain:
                logprob_std = torch.maximum(
                    sampling_std,
                    sampling_std.new_tensor(float(min_logprob_std)),
                )
                transition_means.append(transition_mean)
                transition_log_probs.append(
                    self._transition_log_prob(
                        next_sample,
                        transition_mean,
                        logprob_std,
                    )
                )
                sampling_stds.append(sampling_std)
                logprob_stds.append(logprob_std)
            sample = next_sample
            if return_chain:
                chain_states.append(sample)

        candidates = self.denormalize_trajectory(sample)
        output: Dict[str, Any] = {
            "trajectory": candidates[:, 0],
            "candidate_trajectories": candidates,
        }
        if return_chain:
            output["diffusion_chain"] = DiffusionPolicyChain(
                states=torch.stack(chain_states, dim=2),
                timesteps=timesteps,
                next_timesteps=next_timesteps,
                evaluation=DiffusionPolicyEvaluation(
                    transition_means=torch.stack(
                        transition_means,
                        dim=2,
                    ),
                    transition_log_probs=torch.stack(
                        transition_log_probs,
                        dim=2,
                    ),
                    sampling_stds=torch.stack(sampling_stds),
                    logprob_stds=torch.stack(logprob_stds),
                ),
            )
        return output

    def evaluate_diffusion_chain(
        self,
        scene_memory: torch.Tensor,
        ego_status: torch.Tensor,
        chain: DiffusionPolicyChain,
        *,
        sampling_eta: float,
        min_sampling_std: float,
        min_logprob_std: float,
    ) -> DiffusionPolicyEvaluation:
        """Recompute transition likelihoods on a frozen sampled chain."""

        states = chain.states
        if states.ndim != 5 or states.shape[-2:] != (self.num_poses, 3):
            raise ValueError(
                "Diffusion chain states must have shape [B,K,S+1,H,3], "
                f"got {tuple(states.shape)}."
            )
        batch, _, state_count = states.shape[:3]
        transition_count = state_count - 1
        if transition_count <= 0:
            raise ValueError("Diffusion chain must contain a transition.")
        if scene_memory.shape[0] != batch or ego_status.shape[0] != batch:
            raise ValueError(
                "Diffusion chain, scene memory, and ego status batch sizes "
                "must match."
            )
        if chain.timesteps.shape != (transition_count,):
            raise ValueError("Diffusion chain timesteps have the wrong shape.")
        if chain.next_timesteps.shape != (transition_count,):
            raise ValueError(
                "Diffusion chain next_timesteps have the wrong shape."
            )

        transition_means = []
        transition_log_probs = []
        sampling_stds = []
        logprob_stds = []
        for index in range(transition_count):
            current_state = states[:, :, index]
            next_state = states[:, :, index + 1]
            timestep_value = chain.timesteps[index]
            next_timestep = chain.next_timesteps[index]
            predicted_x0 = self._denoise(
                current_state,
                timestep_value.expand(batch),
                scene_memory,
                ego_status,
            )
            transition_mean, ddim_std = self._ddim_transition(
                current_state,
                predicted_x0,
                timestep=timestep_value,
                next_timestep=next_timestep,
                eta=float(sampling_eta),
            )
            sampling_std = torch.maximum(
                ddim_std,
                ddim_std.new_tensor(float(min_sampling_std)),
            )
            logprob_std = torch.maximum(
                sampling_std,
                sampling_std.new_tensor(float(min_logprob_std)),
            )
            transition_means.append(transition_mean)
            transition_log_probs.append(
                self._transition_log_prob(
                    next_state,
                    transition_mean,
                    logprob_std,
                )
            )
            sampling_stds.append(sampling_std)
            logprob_stds.append(logprob_std)

        return DiffusionPolicyEvaluation(
            transition_means=torch.stack(transition_means, dim=2),
            transition_log_probs=torch.stack(
                transition_log_probs,
                dim=2,
            ),
            sampling_stds=torch.stack(sampling_stds),
            logprob_stds=torch.stack(logprob_stds),
        )

    def _initial_noise(
        self,
        *,
        batch: int,
        count: int,
        device: torch.device,
        dtype: torch.dtype,
        initial_noise: Optional[torch.Tensor],
        random: bool,
    ) -> torch.Tensor:
        expected = (batch, count, self.num_poses, 3)
        if initial_noise is not None:
            if tuple(initial_noise.shape) != expected:
                raise ValueError(
                    f"Expected initial_noise {expected}, got "
                    f"{tuple(initial_noise.shape)}."
                )
            return initial_noise.to(device=device, dtype=dtype)
        if random:
            return torch.randn(expected, device=device, dtype=dtype)

        noise_bank = []
        for candidate_index in range(count):
            generator = torch.Generator(device="cpu")
            generator.manual_seed(
                self.deterministic_noise_seed + candidate_index
            )
            noise_bank.append(
                torch.randn(
                    (self.num_poses, 3),
                    generator=generator,
                    dtype=torch.float32,
                )
            )
        noise_bank = torch.stack(noise_bank)
        return noise_bank.to(device=device, dtype=dtype)[None].expand(
            batch,
            -1,
            -1,
            -1,
        ).clone()

    def _sampling_timesteps(self, device: torch.device) -> torch.Tensor:
        timesteps = torch.linspace(
            self.diffusion_train_timesteps - 1,
            0,
            steps=self.diffusion_inference_steps,
            device=device,
        ).round().long()
        return torch.unique_consecutive(timesteps)

    def _ddim_transition(
        self,
        current_state: torch.Tensor,
        predicted_x0: torch.Tensor,
        *,
        timestep: torch.Tensor,
        next_timestep: torch.Tensor,
        eta: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the DDIM transition mean and scalar sampling deviation."""

        if int(next_timestep.item()) < 0:
            return predicted_x0, current_state.new_zeros(())

        alpha_t = self.alpha_cumprod[timestep].to(
            device=current_state.device,
            dtype=current_state.dtype,
        )
        alpha_next = self.alpha_cumprod[next_timestep].to(
            device=current_state.device,
            dtype=current_state.dtype,
        )
        epsilon = (
            current_state - alpha_t.sqrt() * predicted_x0
        ) / (1.0 - alpha_t).clamp_min(1e-8).sqrt()
        variance = (
            (1.0 - alpha_next)
            / (1.0 - alpha_t).clamp_min(1e-8)
            * (1.0 - alpha_t / alpha_next.clamp_min(1e-8))
        ).clamp_min(0.0)
        sampling_std = variance.sqrt() * float(eta)
        direction_scale = (
            1.0 - alpha_next - sampling_std.square()
        ).clamp_min(0.0).sqrt()
        mean = (
            alpha_next.sqrt() * predicted_x0
            + direction_scale * epsilon
        )
        return mean, sampling_std

    @staticmethod
    def _transition_log_prob(
        sample: torch.Tensor,
        mean: torch.Tensor,
        std: torch.Tensor,
    ) -> torch.Tensor:
        """Return a stable normalized Gaussian transition log-likelihood."""

        sample_fp32 = sample.float()
        mean_fp32 = mean.float()
        std_fp32 = std.float().clamp_min(torch.finfo(torch.float32).tiny)
        log_prob = -0.5 * (
            ((sample_fp32 - mean_fp32) / std_fp32).square()
            + 2.0 * std_fp32.log()
            + math.log(2.0 * math.pi)
        )
        return log_prob.clamp(min=-5.0, max=2.0).mean(dim=(-2, -1))

    def _denoise(
        self,
        noisy_trajectory: torch.Tensor,
        timestep: torch.Tensor,
        scene_memory: torch.Tensor,
        ego_status: torch.Tensor,
    ) -> torch.Tensor:
        batch, samples, poses, _ = noisy_trajectory.shape
        if poses != self.num_poses:
            raise ValueError(
                f"Expected {self.num_poses} poses, got {poses}."
            )
        scene = self.scene_proj(scene_memory)
        status = self.status_proj(ego_status.float()).to(dtype=scene.dtype)
        scene = torch.cat([scene, status[:, None]], dim=1)
        scene = scene[:, None].expand(-1, samples, -1, -1).reshape(
            batch * samples,
            scene.shape[1],
            self.d_model,
        )
        time_feature = self.time_embedding(timestep).to(dtype=scene.dtype)
        time_feature = time_feature[:, None].expand(-1, samples, -1)

        query = self.trajectory_proj(
            noisy_trajectory.to(dtype=scene.dtype)
        )
        query = (
            query
            + self.pose_embedding[None, None].to(dtype=query.dtype)
            + time_feature[:, :, None]
        )
        query = query.reshape(
            batch * samples,
            poses,
            self.d_model,
        )
        decoded = self.decoder(query, scene)
        # Pure diffusion predicts x_0 directly from x_t and its context.
        predicted_x0 = self.trajectory_output(decoded).reshape(
            batch,
            samples,
            poses,
            3,
        )
        predicted_x0 = predicted_x0.to(dtype=noisy_trajectory.dtype)
        heading = _wrap_angle(
            predicted_x0[..., 2:3] * self.trajectory_scale[2]
        ) / self.trajectory_scale[2]
        return torch.cat([predicted_x0[..., :2], heading], dim=-1)


__all__ = [
    "DiffusionPolicyChain",
    "DiffusionPolicyEvaluation",
    "PureDiffusionTrajectoryModel",
]
