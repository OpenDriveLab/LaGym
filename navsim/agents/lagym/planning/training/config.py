"""Supervised trajectory loss, optimizer, and visualization settings."""

from dataclasses import dataclass


@dataclass
class PlanningTrainingConfig:
    beta_trajectory: float = 8.0
    lr: float = 2e-4
    weight_decay: float = 1e-4
    warmup_steps: int = 1000
    total_steps: int = 62500
    min_lr_ratio: float = 0.1
    visualization_every_n_epochs: int = 5
