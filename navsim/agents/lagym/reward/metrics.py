"""Additive BEV confusion and boundary diagnostics."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F


def bev_confusion_matrix(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    num_classes: int,
) -> torch.Tensor:
    prediction = logits.detach().argmax(dim=2).reshape(-1)
    target_flat = target.detach().long().reshape(-1)
    valid = (target_flat >= 0) & (target_flat < int(num_classes))
    encoded = target_flat[valid] * int(num_classes) + prediction[valid]
    return torch.bincount(
        encoded,
        minlength=int(num_classes) ** 2,
    ).reshape(int(num_classes), int(num_classes))


def bev_target_histogram(
    target: torch.Tensor,
    *,
    num_classes: int,
) -> torch.Tensor:
    """Count valid target cells for each BEV semantic class."""

    target_flat = target.detach().long().reshape(-1)
    valid = (target_flat >= 0) & (target_flat < int(num_classes))
    return torch.bincount(
        target_flat[valid],
        minlength=int(num_classes),
    )


def _binary_inner_boundary(mask: torch.Tensor) -> torch.Tensor:
    """Return the one-cell inner boundary of binary masks ``[N,H,W]``."""

    if mask.ndim != 3:
        raise ValueError(f"Expected binary masks [N,H,W], got {tuple(mask.shape)}.")
    value = mask[:, None].float()
    # Replicate padding avoids treating the cropped BEV extent as a semantic
    # boundary when a class touches the edge of the raster.
    padded = F.pad(value, (1, 1, 1, 1), mode="replicate")
    eroded = 1.0 - F.max_pool2d(1.0 - padded, kernel_size=3, stride=1)
    return mask & (eroded[:, 0] < 0.5)


def bev_boundary_counts(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    num_classes: int,
    tolerances: Sequence[int] = (1, 2),
) -> torch.Tensor:
    """Return additive class-aware boundary matching counts.

    The output has shape ``[R,C,4]`` for ``R`` tolerance radii and stores
    ``matched_prediction, prediction_total, matched_target, target_total``.
    Counts can be summed over batches and distributed workers before deriving
    precision, recall, and F1.
    """

    if logits.ndim != 5 or target.ndim != 4:
        raise ValueError(
            f"Expected logits [B,T,C,H,W] and target [B,T,H,W], got "
            f"{tuple(logits.shape)} and {tuple(target.shape)}."
        )
    if logits.shape[:2] != target.shape[:2] or logits.shape[-2:] != target.shape[-2:]:
        raise ValueError("BEV logits and targets have incompatible shapes.")
    if logits.shape[2] != int(num_classes):
        raise ValueError(
            f"Expected {num_classes} BEV classes, got {logits.shape[2]}."
        )
    radii = tuple(int(value) for value in tolerances)
    if not radii or any(value < 0 for value in radii):
        raise ValueError("Boundary tolerances must contain non-negative radii.")

    prediction = logits.detach().argmax(dim=2).reshape(
        -1, *target.shape[-2:]
    )
    target_flat = target.detach().long().reshape(-1, *target.shape[-2:])
    counts = torch.zeros(
        len(radii),
        int(num_classes),
        4,
        dtype=torch.long,
        device=logits.device,
    )
    for class_index in range(int(num_classes)):
        predicted_boundary = _binary_inner_boundary(
            prediction == class_index
        )
        target_boundary = _binary_inner_boundary(
            target_flat == class_index
        )
        predicted_total = predicted_boundary.sum(dtype=torch.long)
        target_total = target_boundary.sum(dtype=torch.long)
        for tolerance_index, radius in enumerate(radii):
            if radius == 0:
                target_neighborhood = target_boundary
                predicted_neighborhood = predicted_boundary
            else:
                kernel = 2 * radius + 1
                target_neighborhood = F.max_pool2d(
                    target_boundary[:, None].float(),
                    kernel_size=kernel,
                    stride=1,
                    padding=radius,
                )[:, 0] > 0
                predicted_neighborhood = F.max_pool2d(
                    predicted_boundary[:, None].float(),
                    kernel_size=kernel,
                    stride=1,
                    padding=radius,
                )[:, 0] > 0
            counts[tolerance_index, class_index, 0] = (
                predicted_boundary & target_neighborhood
            ).sum(dtype=torch.long)
            counts[tolerance_index, class_index, 1] = predicted_total
            counts[tolerance_index, class_index, 2] = (
                target_boundary & predicted_neighborhood
            ).sum(dtype=torch.long)
            counts[tolerance_index, class_index, 3] = target_total
    return counts


def _confusion_metric_tensors(
    confusion: torch.Tensor,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
    """Derive aggregate metrics, per-class IoU, and validity from counts."""

    value = confusion.double()
    true_positive = value.diag()
    union = value.sum(dim=0) + value.sum(dim=1) - true_positive
    valid = union > 0
    iou = true_positive / union.clamp_min(1.0)
    foreground_valid = valid.clone()
    if foreground_valid.numel() > 0:
        foreground_valid[0] = False
    total = value.sum().clamp_min(1.0)
    zero = value.new_zeros(())
    metrics = {
        "bev_pixel_acc": true_positive.sum().div(total),
        "bev_miou": iou[valid].mean() if valid.any() else zero,
        "bev_foreground_miou": (
            iou[foreground_valid].mean()
            if foreground_valid.any()
            else zero
        ),
    }
    return metrics, iou, valid


def bev_diagnostic_metrics(
    confusion: torch.Tensor,
    boundary_counts: torch.Tensor,
    *,
    class_names: Optional[Sequence[str]] = None,
    tolerances: Sequence[int] = (1, 2),
) -> Dict[str, torch.Tensor]:
    """Compute epoch-level BEV diagnostics from globally additive counts."""

    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError(
            f"Expected square confusion matrix, got {tuple(confusion.shape)}."
        )
    num_classes = int(confusion.shape[0])
    radii = tuple(int(value) for value in tolerances)
    expected_boundary_shape = (len(radii), num_classes, 4)
    if tuple(boundary_counts.shape) != expected_boundary_shape:
        raise ValueError(
            f"Expected boundary counts {expected_boundary_shape}, got "
            f"{tuple(boundary_counts.shape)}."
        )
    names = (
        tuple(str(value) for value in class_names)
        if class_names is not None
        else tuple(f"class_{index}" for index in range(num_classes))
    )
    if len(names) != num_classes:
        raise ValueError(
            f"Expected {num_classes} class names, got {len(names)}."
        )

    metrics, iou, iou_valid = _confusion_metric_tensors(confusion)
    target_count = confusion.double().sum(dim=1)
    target_fraction = target_count / target_count.sum().clamp_min(1.0)
    for class_index, name in enumerate(names):
        if iou_valid[class_index]:
            metrics[f"bev_iou/{name}"] = iou[class_index]
        metrics[f"bev_target_fraction/{name}"] = target_fraction[class_index]

    counts = boundary_counts.double()
    for tolerance_index, radius in enumerate(radii):
        matched_prediction = counts[tolerance_index, :, 0]
        prediction_total = counts[tolerance_index, :, 1]
        matched_target = counts[tolerance_index, :, 2]
        target_total = counts[tolerance_index, :, 3]
        valid = (prediction_total + target_total) > 0
        precision = torch.where(
            prediction_total > 0,
            matched_prediction / prediction_total.clamp_min(1.0),
            torch.zeros_like(prediction_total),
        )
        recall = torch.where(
            target_total > 0,
            matched_target / target_total.clamp_min(1.0),
            torch.zeros_like(target_total),
        )
        f1 = torch.where(
            precision + recall > 0,
            2.0 * precision * recall / (precision + recall).clamp_min(1e-12),
            torch.zeros_like(precision),
        )
        foreground_valid = valid.clone()
        if foreground_valid.numel() > 0:
            foreground_valid[0] = False
        suffix = f"{radius}px"
        zero = counts.new_zeros(())
        metrics[f"bev_boundary_precision_{suffix}"] = (
            precision[foreground_valid].mean()
            if foreground_valid.any()
            else zero
        )
        metrics[f"bev_boundary_recall_{suffix}"] = (
            recall[foreground_valid].mean()
            if foreground_valid.any()
            else zero
        )
        metrics[f"bev_boundary_f1_{suffix}"] = (
            f1[foreground_valid].mean()
            if foreground_valid.any()
            else zero
        )
        for class_index, name in enumerate(names):
            if valid[class_index]:
                metrics[f"bev_boundary_f1_{suffix}/{name}"] = f1[class_index]
    return metrics


class BEVDiagnosticAccumulator:
    """Accumulate exact BEV confusion and boundary counts over an epoch."""

    def __init__(
        self,
        num_classes: int,
        *,
        tolerances: Sequence[int] = (1, 2),
    ) -> None:
        self.num_classes = int(num_classes)
        self.tolerances = tuple(int(value) for value in tolerances)
        if self.num_classes <= 1:
            raise ValueError("BEV diagnostics require at least two classes.")
        if not self.tolerances or any(value < 0 for value in self.tolerances):
            raise ValueError("Boundary tolerances must be non-negative.")
        self.confusion = torch.zeros(
            self.num_classes,
            self.num_classes,
            dtype=torch.long,
        )
        self.boundary_counts = torch.zeros(
            len(self.tolerances),
            self.num_classes,
            4,
            dtype=torch.long,
        )

    def to(self, device: torch.device) -> "BEVDiagnosticAccumulator":
        """Move local counters without registering DDP-broadcast buffers."""

        self.confusion = self.confusion.to(device=device)
        self.boundary_counts = self.boundary_counts.to(device=device)
        return self

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor) -> None:
        self.confusion.add_(
            bev_confusion_matrix(
                logits,
                target,
                num_classes=self.num_classes,
            )
        )
        self.boundary_counts.add_(
            bev_boundary_counts(
                logits,
                target,
                num_classes=self.num_classes,
                tolerances=self.tolerances,
            )
        )

    @torch.no_grad()
    def reset(self) -> None:
        self.confusion.zero_()
        self.boundary_counts.zero_()

    @staticmethod
    def _distributed_sum(value: torch.Tensor) -> torch.Tensor:
        result = value.detach().clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(result, op=dist.ReduceOp.SUM)
        return result

    @torch.no_grad()
    def compute(
        self,
        *,
        class_names: Optional[Sequence[str]] = None,
        sync_dist: bool = True,
    ) -> Dict[str, torch.Tensor]:
        confusion = (
            self._distributed_sum(self.confusion)
            if sync_dist
            else self.confusion.detach().clone()
        )
        boundary_counts = (
            self._distributed_sum(self.boundary_counts)
            if sync_dist
            else self.boundary_counts.detach().clone()
        )
        return bev_diagnostic_metrics(
            confusion,
            boundary_counts,
            class_names=class_names,
            tolerances=self.tolerances,
        )


def metrics_from_confusion(confusion: torch.Tensor) -> Dict[str, float]:
    metrics, _, _ = _confusion_metric_tensors(confusion)
    return {
        key: float(value.item()) for key, value in metrics.items()
    }
