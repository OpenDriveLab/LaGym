"""Planning composition; model, supervised training, objective, and searches."""

from dataclasses import dataclass, field
from typing import Literal

from navsim.agents.lagym.planning.model.config import PlanningModelConfig
from navsim.agents.lagym.planning.training.config import PlanningTrainingConfig
from navsim.agents.lagym.planning.rollout.config import RolloutObjectiveConfig
from navsim.agents.lagym.planning.search.config import PlanningSearchConfig


PlanningMode = Literal["closed_loop", "direct"]


@dataclass
class PlanningConfig:
    mode: PlanningMode = "closed_loop"
    chunk_poses: int = 4
    model: PlanningModelConfig = field(default_factory=PlanningModelConfig)
    training: PlanningTrainingConfig = field(default_factory=PlanningTrainingConfig)
    objective: RolloutObjectiveConfig = field(default_factory=RolloutObjectiveConfig)
    search: PlanningSearchConfig = field(default_factory=PlanningSearchConfig)

    def __post_init__(self) -> None:
        if self.mode not in ("closed_loop", "direct"):
            raise ValueError(f"Unsupported planning mode {self.mode!r}; expected 'closed_loop' or 'direct'.")
        if self.chunk_poses <= 0:
            raise ValueError("chunk_poses must be positive.")
