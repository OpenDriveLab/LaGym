import copy
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.lagym.planning.model.context_encoder import PlanningContextEncoder
from navsim.agents.lagym.planning.model.diffusion_head import (
    DiffusionPolicyChain,
    DiffusionPolicyEvaluation,
    PureDiffusionTrajectoryModel,
)
from navsim.agents.lagym.planning.model.config import PlanningModelConfig


def trajectory_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    smooth_l1: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    if target.shape[1] < pred.shape[1]:
        raise ValueError(f"Target horizon {target.shape[1]} is shorter than pred horizon {pred.shape[1]}.")
    target = target[:, : pred.shape[1]].to(device=pred.device, dtype=pred.dtype)

    if mask is None:
        mask = pred.new_ones(pred.shape[:2])
    else:
        mask = mask[:, : pred.shape[1]].to(device=pred.device, dtype=pred.dtype)

    if smooth_l1:
        per = F.smooth_l1_loss(pred, target.detach(), reduction="none")
    else:
        per = F.l1_loss(pred, target.detach(), reduction="none")
    loss = (per * mask.unsqueeze(-1)).sum() / (mask.sum() * pred.shape[-1]).clamp_min(1.0)

    pos_err = torch.norm(pred[..., :2] - target[..., :2], dim=-1)
    yaw_err = torch.atan2(
        torch.sin(pred[..., 2] - target[..., 2]),
        torch.cos(pred[..., 2] - target[..., 2]),
    ).abs()
    ade = (pos_err * mask).sum() / mask.sum().clamp_min(1.0)
    fde = (pos_err[:, -1] * mask[:, -1]).sum() / mask[:, -1].sum().clamp_min(1.0)
    yaw = (yaw_err * mask).sum() / mask.sum().clamp_min(1.0)

    return loss, {
        "ade": ade.detach(),
        "fde": fde.detach(),
        "yaw": yaw.detach(),
    }


class DiffusionPlanningHead(nn.Module):
    def __init__(
        self,
        config: PlanningModelConfig,
        *,
        trajectory_loss_weight: float,
        scene_dim: int,
        num_poses: int,
        context_shape: Optional[Tuple[int, int, int, int]] = None,
    ) -> None:
        super().__init__()
        self.num_poses = int(num_poses)
        self.context_tokens_per_stream = (
            None if config.context_encoder_type == "attention"
            else int(config.context_tokens_per_stream)
        )
        self._config = config
        self._trajectory_loss_weight = float(trajectory_loss_weight)
        self.model = PureDiffusionTrajectoryModel(
            scene_dim=int(scene_dim),
            num_poses=int(num_poses),
            d_model=int(config.diffusion_d_model),
            num_heads=int(config.num_heads),
            depth=int(config.depth),
            mlp_ratio=float(config.diffusion_mlp_ratio),
            dropout=float(config.dropout),
            trajectory_scale=tuple(config.trajectory_scale),
            diffusion_train_timesteps=int(
                config.diffusion_train_timesteps
            ),
            diffusion_inference_steps=int(config.diffusion_inference_steps),
            inference_noise_scale=float(config.inference_noise_scale),
            deterministic_noise_seed=int(config.diffusion_noise_seed),
        )
        # Construct after the unchanged decoder so a fixed seed keeps its
        # initialization identical to the average-pooling baseline.
        self.context_encoder: Optional[PlanningContextEncoder] = None
        if config.context_encoder_type == "attention":
            if context_shape is None:
                raise ValueError("The learned context encoder requires the visual context shape.")
            self.context_encoder = PlanningContextEncoder(
                dim=int(scene_dim),
                context_shape=context_shape,
                queries_per_camera=int(config.context_encoder_queries_per_camera),
                depth=int(config.context_encoder_depth),
                num_heads=int(config.num_heads),
                dropout=float(config.dropout),
            )

    def prepare_conditioning(
        self, scene_memory: torch.Tensor, ego_status: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode the scene once and pair it with the most recent ego state."""
        if self.context_encoder is not None:
            scene_memory = self.context_encoder(scene_memory)
        current_status = ego_status[:, -1] if ego_status.ndim == 3 else ego_status
        return scene_memory, current_status

    def forward(
        self,
        scene_memory: torch.Tensor,
        *,
        ego_status: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        scene_memory, current_status = self.prepare_conditioning(scene_memory, ego_status)
        prediction = self.model.training_forward(
            scene_memory,
            current_status,
            target[:, : self.num_poses],
        )
        prediction.update(self._training_losses(prediction, target))
        return prediction

    def sample_candidates(
        self,
        scene_memory: torch.Tensor,
        *,
        ego_status: torch.Tensor,
        num_candidates: Optional[int] = None,
        diffusion_stochastic: bool = False,
        diffusion_sampling_eta: float = 0.0,
        diffusion_initial_noise_scale: Optional[float] = None,
        diffusion_min_sampling_std: float = 0.0,
        diffusion_min_logprob_std: float = 1e-3,
    ) -> Dict[str, Any]:
        requested = 1 if num_candidates is None else int(num_candidates)
        if requested <= 0:
            raise ValueError("num_candidates must be positive.")
        scene_memory, current_status = self.prepare_conditioning(scene_memory, ego_status)
        return self.model.sample(
            scene_memory,
            current_status,
            num_candidates=requested,
            noise_scale=diffusion_initial_noise_scale,
            random_initial_noise=diffusion_stochastic,
            stochastic=diffusion_stochastic,
            sampling_eta=float(diffusion_sampling_eta),
            min_sampling_std=float(diffusion_min_sampling_std),
            min_logprob_std=float(diffusion_min_logprob_std),
            return_chain=diffusion_stochastic,
        )

    def evaluate_diffusion_policy(
        self,
        scene_memory: torch.Tensor,
        *,
        ego_status: torch.Tensor,
        chain: DiffusionPolicyChain,
        sampling_eta: float,
        min_sampling_std: float,
        min_logprob_std: float,
    ) -> DiffusionPolicyEvaluation:
        """Recompute continuous policy likelihoods on a stored chain."""

        scene_memory, current_status = self.prepare_conditioning(scene_memory, ego_status)
        return self.model.evaluate_diffusion_chain(
            scene_memory,
            current_status,
            chain,
            sampling_eta=float(sampling_eta),
            min_sampling_std=float(min_sampling_std),
            min_logprob_std=float(min_logprob_std),
        )

    def configure_grpo_trainable(self) -> None:
        """Train the continuous denoising policy and its context encoder."""

        self.requires_grad_(False)
        self.model.requires_grad_(True)
        if self.context_encoder is not None:
            self.context_encoder.requires_grad_(True)
        self.eval()

    def copy_grpo_reference_policy(self) -> "DiffusionPlanningHead":
        """Snapshot the complete IL diffusion policy for KL and B0 rollout."""

        policy = copy.deepcopy(self)
        policy.requires_grad_(False)
        policy.eval()
        return policy

    def _training_losses(
        self,
        prediction: Dict[str, torch.Tensor],
        target: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        target_normalized = prediction["target_normalized"]
        loss, metrics = self._trajectory_layer_loss(
            predicted=prediction["trajectory"],
            predicted_normalized=prediction["trajectory_normalized"],
            target=target,
            target_normalized=target_normalized,
        )
        return {
            "head_loss": loss,
            "head/diffusion_timestep": prediction[
                "diffusion_timestep"
            ].float().mean().detach(),
            **{
                f"head/{key}": value.detach()
                for key, value in metrics.items()
            },
        }


    def _trajectory_layer_loss(
        self,
        *,
        predicted: torch.Tensor,
        predicted_normalized: torch.Tensor,
        target: torch.Tensor,
        target_normalized: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        target = target[:, : self.num_poses]
        xy_error = (
            predicted_normalized[..., :2]
            - target_normalized[..., :2]
        ).abs()
        heading_error = torch.atan2(
            torch.sin(predicted[..., 2] - target[:, : self.num_poses, 2]),
            torch.cos(predicted[..., 2] - target[:, : self.num_poses, 2]),
        ).abs() / math.pi
        trajectory_value = torch.cat(
            [xy_error, heading_error[..., None]],
            dim=-1,
        ).mean()
        position_error = torch.linalg.vector_norm(
            predicted[..., :2] - target[..., :2],
            dim=-1,
        )
        loss = self._trajectory_loss_weight * trajectory_value
        return loss, {
            "loss_trajectory": trajectory_value,
            "ade": position_error.mean(),
            "fde": position_error[:, -1].mean(),
            "yaw": heading_error.mean() * math.pi,
        }


__all__ = ["DiffusionPlanningHead", "trajectory_loss"]
