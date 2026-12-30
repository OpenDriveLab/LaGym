"""Export LaGym trajectories in the NAVSIM v1.1 submission format."""

import logging
import pickle
from pathlib import Path

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig
from tqdm import tqdm

from navsim.agents.abstract_agent import AbstractAgent
from navsim.common.dataclasses import Trajectory
from navsim.common.dataloader import SceneLoader

logger = logging.getLogger(__name__)


def predict_trajectories(agent: AbstractAgent, loader: SceneLoader) -> dict[str, Trajectory]:
    """Predict every selected scene before writing the submission."""
    tokens = loader.tokens_stage_one
    if not tokens:
        raise ValueError("No scenes matched the split. Check OPENSCENE_DATA_ROOT and the scene filter.")

    agent.initialize()
    predictions = {}
    for token in tqdm(tokens, desc="Predicting NAVSIM trajectories"):
        try:
            agent_input = loader.get_agent_input_from_token(token)
            trajectory = agent.compute_trajectory(agent_input)
        except Exception as exc:
            raise RuntimeError(f"Failed to predict a trajectory for scene {token}") from exc
        if not isinstance(trajectory, Trajectory):
            raise TypeError(f"Expected a Trajectory for scene {token}, got {type(trajectory).__name__}")
        predictions[token] = trajectory
    return predictions


@hydra.main(
    config_path="pkg://navsim.planning.script.config.pdm_scoring",
    config_name="default_run_create_submission_pickle",
    version_base=None,
)
def main(cfg: DictConfig) -> None:
    agent = instantiate(cfg.agent)
    if agent.requires_scene:
        raise ValueError("Submission agents must predict from AgentInput without scene annotations.")

    loader = SceneLoader(
        data_path=Path(cfg.navsim_log_path),
        original_sensor_path=Path(cfg.original_sensor_path),
        scene_filter=instantiate(cfg.train_test_split.scene_filter),
        sensor_config=agent.get_sensor_config(),
    )
    predictions = predict_trajectories(agent, loader)
    submission = {
        "team_name": cfg.team_name,
        "authors": cfg.authors,
        "email": cfg.email,
        "institution": cfg.institution,
        "country / region": cfg.country,
        "predictions": [predictions],
    }
    output_path = Path(cfg.output_dir) / "submission.pkl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(pickle.dumps(submission))
    logger.info("Saved %d NAVSIM v1.1 predictions to %s", len(predictions), output_path)


if __name__ == "__main__":
    main()
