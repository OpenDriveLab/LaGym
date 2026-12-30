"""Visualization callback for supervised LaGym planning."""

from __future__ import annotations

from typing import Any, Dict

import pytorch_lightning as pl
import torch


class PlanningVisualizationCallback(pl.Callback):
    """Periodically compare predicted and expert validation trajectories."""

    def __init__(
        self,
        *,
        max_items: int = 4,
        every_n_epochs: int = 10,
    ) -> None:
        self._max_items = int(max_items)
        self._every_n_epochs = int(every_n_epochs)

    def on_validation_epoch_end(
        self,
        trainer: pl.Trainer,
        lightning_module: pl.LightningModule,
    ) -> None:
        if not self._should_run(trainer):
            return
        experiment = getattr(trainer.logger, "experiment", None)
        if experiment is None or not hasattr(experiment, "log"):
            return

        loader = trainer.val_dataloaders
        if isinstance(loader, (list, tuple)):
            loader = loader[0]
        if loader is None:
            return
        try:
            batch = next(iter(loader))
        except StopIteration:
            return

        features, targets = batch[:2]
        device = lightning_module.device
        features = _to_device(features, device)
        targets = _to_device(targets, device)
        with torch.no_grad():
            predictions = lightning_module.agent.forward(
                features,
                targets,
                return_visualization=True,
            )

        import matplotlib.pyplot as plt
        import wandb

        figure = self._plot_trajectories(predictions, targets)
        image = wandb.Image(figure)
        plt.close(figure)
        experiment.log(
            {"val/trajectory_visualization": image},
            step=trainer.global_step,
        )

    def _should_run(self, trainer: pl.Trainer) -> bool:
        if not trainer.is_global_zero or trainer.sanity_checking:
            return False
        if self._every_n_epochs <= 0:
            return False
        return (
            trainer.current_epoch == 0
            or (trainer.current_epoch + 1) % self._every_n_epochs == 0
        )

    def _plot_trajectories(
        self,
        predictions: Dict[str, torch.Tensor],
        targets: Dict[str, torch.Tensor],
    ) -> Any:
        import matplotlib.pyplot as plt

        predicted = predictions["trajectory"].detach().float().cpu()
        target = targets["trajectory"].detach().float().cpu()
        if predicted.ndim == 4:
            if predicted.shape[1] != 1:
                raise ValueError(
                    "Planning visualization expects one selected trajectory, "
                    f"got {tuple(predicted.shape)}."
                )
            predicted = predicted[:, 0]
        if predicted.ndim != 3 or target.ndim != 3:
            raise ValueError(
                "Planning trajectories must have shape [B,H,3], got "
                f"{tuple(predicted.shape)} and {tuple(target.shape)}."
            )

        batch = min(predicted.shape[0], target.shape[0], self._max_items)
        horizon = min(predicted.shape[1], target.shape[1])
        predicted = predicted[:batch, :horizon]
        target = target[:batch, :horizon]
        position_error = torch.linalg.vector_norm(
            predicted[..., :2] - target[..., :2],
            dim=-1,
        )

        figure, axes = plt.subplots(
            1,
            batch,
            figsize=(3.2 * batch, 3.2),
            squeeze=False,
        )
        for index in range(batch):
            axis = axes[0, index]
            gt_xy = target[index, :, :2].numpy()
            pred_xy = predicted[index, :, :2].numpy()
            axis.plot(
                gt_xy[:, 1],
                gt_xy[:, 0],
                color="#2563eb",
                linewidth=2,
                label="Expert",
            )
            axis.plot(
                pred_xy[:, 1],
                pred_xy[:, 0],
                color="#f97316",
                linewidth=2,
                label="Prediction",
            )
            axis.scatter([0], [0], color="black", s=12)
            axis.set_aspect("equal", adjustable="box")
            axis.grid(True, linewidth=0.3, alpha=0.4)
            axis.set_xlabel("lateral [m]")
            axis.set_ylabel("forward [m]")
            axis.set_title(
                f"ADE {position_error[index].mean():.2f} m | "
                f"FDE {position_error[index, -1]:.2f} m",
                fontsize=9,
            )
            if index == 0:
                axis.legend(fontsize=7)
        figure.tight_layout()
        return figure


def _to_device(data: Any, device: torch.device) -> Any:
    if torch.is_tensor(data):
        return data.to(device)
    if isinstance(data, dict):
        return {key: _to_device(value, device) for key, value in data.items()}
    if isinstance(data, list):
        return [_to_device(value, device) for value in data]
    if isinstance(data, tuple):
        return tuple(_to_device(value, device) for value in data)
    return data


__all__ = ["PlanningVisualizationCallback"]
