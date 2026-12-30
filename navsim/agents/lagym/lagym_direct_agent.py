"""Direct four-second planning over an interchangeable world model."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch

from navsim.agents.lagym.lagym_agent import LaGymClosedLoopAgent
from navsim.agents.lagym.lagym_config import LaGymSystemConfig
from navsim.agents.lagym.planning.model.head import trajectory_loss
from navsim.agents.lagym.planning.rollout.geometry import sanitize_trajectory
from navsim.common.dataclasses import AgentInput, Trajectory


class LaGymDirectTrajectoryAgent(LaGymClosedLoopAgent):
    """Predict the full evaluation trajectory in one planning-head call."""

    def __init__(
        self,
        config: LaGymSystemConfig,
        *,
        lr: Optional[float] = None,
        weight_decay: Optional[float] = None,
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
    ) -> None:
        super().__init__(
            config,
            lr=lr,
            weight_decay=weight_decay,
            checkpoint_path=checkpoint_path,
            device=device,
            _expected_mode="direct",
        )

    def forward(
        self,
        features: Dict[str, torch.Tensor],
        targets: Optional[Dict[str, torch.Tensor]] = None,
        return_visualization: bool = False,
    ) -> Dict[str, torch.Tensor]:
        if targets is None:
            raise ValueError("Direct planning training requires targets.")
        trajectory_target = targets["trajectory"].float()
        prediction = self._direct_predict(
            features,
            trajectory_target=trajectory_target,
        )
        trajectory = prediction["trajectory"]
        loss, metrics = trajectory_loss(trajectory, trajectory_target)
        head_loss = prediction["head_loss"]
        result: Dict[str, torch.Tensor] = {
            "loss": head_loss,
            "loss_trajectory": loss.detach(),
            "traj/ade": metrics["ade"],
            "traj/fde": metrics["fde"],
            "traj/yaw": metrics["yaw"],
            **{
                key: value.detach()
                for key, value in prediction.items()
                if key.startswith("head/")
                and torch.is_tensor(value)
                and value.ndim == 0
            },
        }
        if return_visualization:
            result["trajectory"] = trajectory[:, None].detach()
        return result

    def _direct_predict(
        self,
        features: Dict[str, torch.Tensor],
        *,
        trajectory_target: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        encoder = self.observation_encoder
        if encoder is None:
            raise RuntimeError("Observation encoder is not initialized.")
        context = encoder(features["lagym_context_images"].float())
        memory = self._planning_memory(
            self.world_model.encode_context(context)
        )
        ego_status = features["lagym_ego_status"].float()
        if trajectory_target is None:
            prediction = self.planning_head.sample_candidates(
                memory,
                ego_status=ego_status,
                num_candidates=1,
            )
        else:
            prediction = self.planning_head(
                memory,
                ego_status=ego_status,
                target=trajectory_target,
            )
        prediction["trajectory"] = sanitize_trajectory(
            prediction["trajectory"]
        )
        return prediction

    @torch.no_grad()
    def compute_trajectory(
        self,
        agent_input: AgentInput,
        scene: Any = None,
    ) -> Trajectory:
        del scene
        self.eval()
        features: Dict[str, torch.Tensor] = {}
        for builder in self.get_feature_builders():
            features.update(builder.compute_features(agent_input))
        device = next(self.planning_head.parameters()).device
        features = {
            key: value.unsqueeze(0).to(device=device)
            if torch.is_tensor(value)
            else value
            for key, value in features.items()
        }
        prediction = self._direct_predict(
            features,
            trajectory_target=None,
        )
        return Trajectory(
            prediction["trajectory"][0].cpu().numpy(),
            self._config.data.trajectory_sampling,
        )
