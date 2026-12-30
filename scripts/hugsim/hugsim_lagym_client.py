"""HUGSIM FIFO adapter for the LaGym NAVSIM inference interface.

Only consume trusted, locally generated pickle payloads. This module deliberately
does not import HUGSIM or change its controller, dynamics, or scoring code.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import math
import os
import pickle
import select
import stat
import time
import traceback
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from navsim.agents.lagym.planning.search.hugsim.maneuvers import BRANCH_NAMES, DISTANCE_SCALES


REPO_ROOT = Path(__file__).resolve().parents[2]
LAGYM_AGENT_CONFIG = REPO_ROOT / "navsim/planning/script/config/common/agent/lagym_agent.yaml"
HUGSIM_CHUNK_POSES = 4
HUGSIM_PLAN_POSES = 2 * HUGSIM_CHUNK_POSES
HUGSIM_PLAN_INTERVAL = 0.5
HUGSIM_PLAN_HORIZON = HUGSIM_PLAN_POSES * HUGSIM_PLAN_INTERVAL
CAMERA_MAP = {
    "cam_l0": "CAM_FRONT_LEFT",
    "cam_f0": "CAM_FRONT",
    "cam_r0": "CAM_FRONT_RIGHT",
}
COMMAND_MAP = (2, 0, 1)  # HUGSIM right/left/straight -> NAVSIM left/straight/right.
# HUGSIM's local rendering axes: right/down/forward. Model: forward/left/up.
RENDER_TO_MODEL = np.array(
    [[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]],
    dtype=np.float64,
)


def scalar(value: Any, name: str) -> float:
    array = np.asarray(value, dtype=np.float64)
    if array.size != 1 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be one finite scalar, got {value!r}")
    return float(array.reshape(-1)[0])


def command_onehot(value: Any) -> np.ndarray:
    raw = scalar(value, "command")
    if raw != int(raw) or not 0 <= raw < len(COMMAND_MAP):
        raise ValueError(f"Unsupported HUGSIM command: {raw}")
    return np.eye(4, dtype=np.float32)[COMMAND_MAP[int(raw)]]


def relative_poses(poses: np.ndarray) -> np.ndarray:
    """Match NAVSIM AgentInput: all history poses relative to the latest pose."""
    poses = np.asarray(poses, dtype=np.float64)
    result = poses - poses[-1]
    c, s = np.cos(poses[-1, 2]), np.sin(poses[-1, 2])
    result[:, :2] = result[:, :2] @ np.array([[c, -s], [s, c]])
    result[:, 2] = np.arctan2(np.sin(result[:, 2]), np.cos(result[:, 2]))
    return result


def to_hugsim_plan(poses: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses)
    if poses.shape != (HUGSIM_PLAN_POSES, 3) or not np.isfinite(poses).all():
        raise ValueError(f"Expected finite [{HUGSIM_PLAN_POSES},3] NAVSIM poses, got {poses.shape}")
    # No extra origin, resampling, clipping, or heading smoothing.
    return np.stack((-poses[:, 1], poses[:, 0]), axis=-1).astype(np.float32)


def transform(rotation: Any, translation: Any) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler("XYZ", rotation, degrees=True).as_matrix()
    result[:3, 3] = translation
    return result


class CameraCalibration:
    """Reproduce the transforms used by HUGSIM _get_obs, including cam_rect."""

    def __init__(self, path: Path):
        import yaml

        self.path = path.resolve()
        self.raw = yaml.safe_load(path.read_text())
        rect = self.raw.get("cam_rect", {"rot": [0, 0, 0], "trans": [0, 0, 0]})
        self.rect = transform(rect["rot"], rect["trans"])
        self.v2c = {
            name: transform(cam["extrinsics"]["v2c_rot"], cam["extrinsics"]["v2c_trans"])
            for name, cam in self.raw["cams"].items()
        }

    def camera(self, name: str, image: np.ndarray, params: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return K and camera-to-model-ego, with the simulator trajectory origin."""
        intrinsic = params[name]["intrinsic"]
        if image.dtype != np.uint8 or image.shape != (int(intrinsic["H"]), int(intrinsic["W"]), 3):
            raise ValueError(f"{name}: expected uint8 HWC RGB matching simulator intrinsics")
        for checked in ("CAM_FRONT", name):
            if not np.allclose(params[checked]["v2c"], self.v2c[checked], atol=1e-6, rtol=1e-6):
                raise ValueError(f"{checked}: --camera-path does not match info['cam_params']")
        source = self.raw["cams"][name]["intrinsics"]
        for key in ("H", "W", "cx", "cy", "fovx", "fovy"):
            expected = np.deg2rad(source[key]) if key.startswith("fov") else source[key]
            if not np.isclose(intrinsic[key], expected, atol=1e-6, rtol=1e-6):
                raise ValueError(f"{name}: camera YAML and observed {key} disagree")
        k = np.eye(3, dtype=np.float32)
        for axis, fov_key, pixels_key in ((0, "fovx", "W"), (1, "fovy", "H")):
            fov = float(intrinsic[fov_key])  # HUGSIM has already converted to radians.
            if not 0 < fov < np.pi:
                raise ValueError(f"Invalid {name} {fov_key}: {fov}")
            k[axis, axis] = intrinsic[pixels_key] / (2 * math.tan(fov / 2))
        k[0, 2], k[1, 2] = intrinsic["cx"], intrinsic["cy"]
        c2ego = (
            RENDER_TO_MODEL
            @ np.asarray(params["CAM_FRONT"]["v2c"])
            @ np.linalg.inv(params[name]["v2c"])
            @ self.rect
        )
        if not np.isfinite(c2ego).all():
            raise ValueError(f"Nonfinite calibration for {name}")
        return k, c2ego


@dataclass
class Frame:
    timestamp: float
    cameras: Any
    pose: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    command: np.ndarray


class ObservationAdapter:
    def __init__(
        self, data_config: Any, calibration: CameraCalibration, sim_dt: float = 0.25,
    ):
        self.data = data_config
        self.calibration = calibration
        self.sim_dt = sim_dt
        self.interval = float(data_config.trajectory_sampling.interval_length)
        if not np.isfinite(sim_dt) or sim_dt <= 0:
            raise ValueError("sim_dt must be positive and finite")
        self.stride = round(self.interval / sim_dt)
        if self.stride < 1 or not np.isclose(self.stride * sim_dt, self.interval):
            raise ValueError("Model history interval must be an integer multiple of sim_dt")
        unknown = set(data_config.cameras) - set(CAMERA_MAP)
        if unknown:
            raise ValueError(f"Unmapped cameras: {sorted(unknown)}; this adapter supports the front three")
        self.context_frames = int(data_config.context_frames)
        if self.context_frames < 1:
            raise ValueError("context_frames must be positive")
        self.frames: deque[Frame] = deque(maxlen=(self.context_frames - 1) * self.stride + 1)

    def make_frame(self, obs: dict, info: dict) -> Frame:
        from dataclasses import fields
        from navsim.common.dataclasses import Camera, Cameras

        cameras = {field.name: Camera() for field in fields(Cameras)}
        # The existing feature builder adds lidar_to_ego_translation. Subtract it
        # here so its resulting transform is exactly the simulator-derived c2ego.
        offset = np.asarray(self.data.lidar_to_ego_translation, dtype=np.float64)
        for slot in self.data.cameras:
            name = CAMERA_MAP[slot]
            image = np.asarray(obs["rgb"][name])
            k, c2ego = self.calibration.camera(name, image, info["cam_params"])
            cameras[slot] = Camera(
                image=image,
                intrinsics=k,
                sensor2lidar_rotation=c2ego[:3, :3].astype(np.float32),
                sensor2lidar_translation=(c2ego[:3, 3] - offset).astype(np.float32),
            )
        box = np.asarray(info["ego_box"], dtype=np.float64)
        if box.shape != (7,) or not np.isfinite(box).all():
            raise ValueError("ego_box must contain seven finite ego-state values")
        return Frame(
            timestamp=scalar(info["timestamp"], "timestamp"),
            cameras=Cameras(**cameras),
            pose=box[[0, 1, 6]].copy(),
            velocity=np.array([scalar(info["ego_velo"], "ego_velo"), 0], dtype=np.float32),
            # Upstream reports longitudinal acceleration only. No synthetic lateral estimate.
            acceleration=np.array([scalar(info["accelerate"], "accelerate"), 0], dtype=np.float32),
            command=command_onehot(info["command"]),
        )

    def append(self, frame: Frame) -> tuple[list[Frame], dict]:
        if self.frames and not np.isclose(frame.timestamp - self.frames[-1].timestamp, self.sim_dt, atol=1e-5):
            raise ValueError("Simulator timestamps do not match --sim-dt; refusing wrong-rate history")
        self.frames.append(frame)
        last = len(self.frames) - 1
        raw_indices = [last - age * self.stride for age in reversed(range(self.context_frames))]
        selected = [self.frames[max(0, index)] for index in raw_indices]
        return selected, {
            "timestamp": frame.timestamp,
            "history_timestamps": [item.timestamp for item in selected],
            "padded_frames": sum(index < 0 for index in raw_indices),
            "navsim_command": int(np.argmax(frame.command)),
        }

    def convert(self, obs: dict, info: dict) -> tuple[Any, dict]:
        from navsim.common.dataclasses import AgentInput, EgoStatus, Lidar

        selected, audit = self.append(self.make_frame(obs, info))
        poses = relative_poses(np.stack([frame.pose for frame in selected]))
        statuses = [
            EgoStatus(
                ego_pose=pose,
                ego_velocity=frame.velocity,
                ego_acceleration=frame.acceleration,
                driving_command=frame.command,
                in_global_frame=False,
            )
            for frame, pose in zip(selected, poses)
        ]
        return AgentInput(statuses, [frame.cameras for frame in selected], [Lidar() for _ in selected]), audit


def as_bool(value: str) -> bool:
    if value.lower() not in ("true", "false"):
        raise ValueError(f"Expected true or false, got {value!r}")
    return value.lower() == "true"


def _reject_navsim_search_override(key: str, value: Any) -> None:
    """Reject NAVSIM-only overrides, including inside parent dictionaries."""
    prefix = "agent.config.planning.search.navsim"
    if key == prefix or key.startswith(prefix + "."):
        raise ValueError("NAVSIM search controls are not used by HUGSIM; configure planning.search.hugsim.")
    parts = prefix.split(".")
    key_parts = key.split(".")
    if parts[:len(key_parts)] != key_parts:
        return
    for part in parts[len(key_parts):]:
        if not isinstance(value, Mapping) or part not in value:
            return
        value = value[part]
    raise ValueError("NAVSIM search controls are not used by HUGSIM; configure planning.search.hugsim.")


def agent_config(overrides: list[str], *, environ: Any = None) -> Any:
    """Configure the 4 s two-stage HUGSIM planner."""
    from omegaconf import OmegaConf

    env = os.environ if environ is None else environ
    enable_search = as_bool(env.get("ENABLE_SEARCH", "true"))
    cfg = OmegaConf.create({"agent": OmegaConf.load(LAGYM_AGENT_CONFIG)})
    OmegaConf.set_struct(cfg, True)
    agent = cfg.agent
    agent.checkpoint_path = env.get("PLANNER_CHECKPOINT", "")
    agent.device = env.get("DEVICE", "cuda")

    model = agent.config
    model.world_model.checkpoint_path = env.get("WORLD_MODEL_CHECKPOINT", "")
    model.planning.model.context_encoder_type = "attention"

    search = model.planning.search.hugsim
    search.enabled = enable_search
    search.guidance.enabled = enable_search
    model.reward.enabled = enable_search
    if enable_search:
        # Resolve the shared checkpoint after any explicit world model override.
        model.reward.checkpoint_path = "${..world_model.checkpoint_path}"
        search.tail.reuse_prefix_reward = as_bool(env.get("HUGSIM_SEARCH_TAIL_REUSE_PREFIX_REWARD", "true"))
        search.tail.cache_observations = as_bool(env.get("HUGSIM_SEARCH_TAIL_CACHE_OBSERVATIONS", "true"))

    for override in overrides:
        key, separator, value = override.partition("=")
        if not separator or not key.startswith("agent."):
            raise ValueError(f"Only agent.*=value overrides are accepted, got {override!r}")
        parsed = OmegaConf.from_dotlist([f"value={value}"]).value
        _reject_navsim_search_override(key, parsed)
        OmegaConf.update(cfg, key, parsed, merge=True)
    if not agent.checkpoint_path:
        raise ValueError("Set PLANNER_CHECKPOINT to the trained planner checkpoint")
    if not agent.config.world_model.checkpoint_path:
        raise ValueError("Set WORLD_MODEL_CHECKPOINT to the joint world model and reward checkpoint")
    if enable_search and not agent.config.reward.checkpoint_path:
        raise ValueError("HUGSIM search requires a reward checkpoint")
    sampling = agent.config.data.trajectory_sampling
    if not np.isclose(sampling.interval_length, HUGSIM_PLAN_INTERVAL) or not np.isclose(
        sampling.time_horizon, HUGSIM_PLAN_HORIZON
    ):
        raise ValueError("HUGSIM requires a 4 s trajectory sampled every 0.5 s")
    planning = agent.config.planning
    if planning.mode != "closed_loop" or planning.chunk_poses != HUGSIM_CHUNK_POSES:
        raise ValueError("HUGSIM requires closed-loop diffusion with a 4-pose / 2 s planning chunk")
    if planning.search.navsim.enabled:
        raise ValueError("Disable NAVSIM search for HUGSIM evaluation")
    search = planning.search.hugsim
    if any(flag != enable_search for flag in (search.enabled, search.guidance.enabled, agent.config.reward.enabled)):
        raise ValueError("Use ENABLE_SEARCH to switch HUGSIM search, guidance and reward scoring together")
    return agent


def ensure_fifo(path: Path) -> None:
    try:
        os.mkfifo(path, mode=0o600)
    except FileExistsError:
        pass
    if not stat.S_ISFIFO(path.lstat().st_mode):
        raise RuntimeError(f"{path} exists but is not a FIFO (symlinks are not accepted)")


def read_payload(path: Path, timeout: float) -> Any:
    """Read one FIFO message until the writer closes the pipe."""
    deadline = time.monotonic() + timeout
    chunks = bytearray()
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    try:
        while time.monotonic() < deadline:
            if not select.select([fd], [], [], 0.05)[0]:
                continue
            try:
                chunk = os.read(fd, 1024 * 1024)
            except BlockingIOError:
                continue
            if chunk:
                chunks.extend(chunk)
                if len(chunks) > 512 * 1024 * 1024:
                    raise ValueError("Observation payload exceeds 512 MiB")
            elif chunks:
                return pickle.loads(chunks)
            else:
                time.sleep(0.01)
        raise TimeoutError(f"Timed out reading {path}")
    finally:
        os.close(fd)


def write_payload(path: Path, payload: Any, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    fd = None
    try:
        while time.monotonic() < deadline:
            try:
                fd = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
                break
            except OSError as error:
                if error.errno != errno.ENXIO:
                    raise
                time.sleep(0.01)
        if fd is None:
            raise TimeoutError(f"No reader opened {path}")
        data = memoryview(pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL))
        while data and time.monotonic() < deadline:
            if select.select([], [fd], [], 0.05)[1]:
                try:
                    data = data[os.write(fd, data):]
                except BlockingIOError:
                    continue
        if data:
            raise TimeoutError(f"Timed out writing {path}")
    finally:
        if fd is not None:
            os.close(fd)


def run(args: argparse.Namespace, overrides: list[str]) -> None:
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    args.output.mkdir(parents=True, exist_ok=True)
    prefix = args.output / f"lagym_{time.time_ns()}_{os.getpid()}"
    status_path = Path(f"{prefix}.status.json")
    status = {"state": "initializing", "plans_sent": 0, "model_inferences": 0,
              "warmup_steps": 0, "fallback_count": 0}

    def save_status() -> None:
        status_path.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")

    pending_plan = False
    save_status()
    try:
        cfg = agent_config(overrides)
        OmegaConf.save(cfg, f"{prefix}.agent.yaml", resolve=True)
        checkpoints = dict.fromkeys(
            path for path in (cfg.checkpoint_path, cfg.config.world_model.checkpoint_path, cfg.config.reward.checkpoint_path)
            if path
        )
        for path in checkpoints:
            if not Path(path).is_file():
                raise FileNotFoundError(f"Checkpoint not found: {path}")
        calibration = CameraCalibration(args.camera_path)
        # Archive the actual camera YAML, including cam_rect, next to this run.
        Path(f"{prefix}.camera.yaml").write_text(args.camera_path.read_text())
        print(f"[LaGym] audit prefix: {prefix}", flush=True)
        print(OmegaConf.to_yaml(cfg, resolve=True), flush=True)
        agent = instantiate(cfg)
        if agent.requires_scene:
            raise ValueError("HUGSIM inference must not require annotated scenes")
        agent.initialize()
        agent.eval()
        adapter = ObservationAdapter(agent._config.data, calibration, args.sim_dt)
        from navsim.agents.lagym.encoders.dino import get_dino_backbone_spec

        dino_spec = get_dino_backbone_spec(cfg.config.encoder.dino_version)
        tail = cfg.config.planning.search.hugsim.tail
        enable_search = cfg.config.planning.search.hugsim.enabled
        metadata = {
            "sim_dt": args.sim_dt,
            "history_stride": adapter.stride,
            "history_padding": "repeat_earliest_observation",
            "camera_map": CAMERA_MAP,
            "command_map": COMMAND_MAP,
            "output_coordinates": "right=-model_y, forward=model_x",
            "planning_entrypoint": "compute_trajectory_two_stage_search",
            "planning_horizon_seconds": HUGSIM_PLAN_HORIZON,
            "planning_interval_seconds": HUGSIM_PLAN_INTERVAL,
            "planning_num_poses": HUGSIM_PLAN_POSES,
            "search_enabled": enable_search,
            "ego_lateral_velocity": 0.0,
            "ego_lateral_acceleration": 0.0,
            "camera_path": str(calibration.path),
            "autocast": False,
            "dino_repo": dino_spec.repo,
            "dino_checkpoint": dino_spec.checkpoint_path,
            "client_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "camera_yaml_sha256": hashlib.sha256(args.camera_path.read_bytes()).hexdigest(),
            "checkpoints": {
                str(path): {"size_bytes": Path(path).stat().st_size, "mtime_ns": Path(path).stat().st_mtime_ns}
                for path in checkpoints
            },
        }
        if enable_search:
            objective = cfg.config.planning.objective
            first_weights = {
                "ep": objective.progress_weight,
                "ttc": objective.ttc_weight,
                "comfort": objective.comfort_weight,
            }
            metadata.update({
                "search_strategy": "two_stage",
                "search_branch_bank": "distance6",
                "search_branches": list(BRANCH_NAMES),
                "search_candidate_generation": "two_stage",
                "search_stage_candidate_generation": {
                    "first_stage": "distance_geometry",
                    "second_stage": "guided_diffusion",
                },
                "search_distance_scales": list(DISTANCE_SCALES),
                "search_reward_weights": first_weights,
                "search_stage_reward_weights": {
                    "first_stage": first_weights,
                    "second_stage": {**first_weights, "ep": 0.0},
                },
                "tail_guidance_mode": "adaptive",
                "tail_reuse_prefix_reward": bool(tail.reuse_prefix_reward),
                "tail_cache_observations": bool(tail.cache_observations),
            })
        Path(f"{prefix}.adapter.json").write_text(json.dumps(metadata, indent=2) + "\n")
        status["state"] = "model_loaded" if args.check_only else "ready"
        save_status()
        if args.check_only:
            print("[LaGym] model load preflight passed; no inference or simulation was run", flush=True)
            return
        obs_pipe, plan_pipe = args.output / "obs_pipe", args.output / "plan_pipe"
        ensure_fifo(obs_pipe)
        ensure_fifo(plan_pipe)
        print("[LaGym] ready for simulator observations", flush=True)
        with Path(f"{prefix}.steps.jsonl").open("x") as log:
            while True:
                payload = read_payload(obs_pipe, args.pipe_timeout)
                if isinstance(payload, str) and payload == "Done":
                    if status["plans_sent"] == 0:
                        raise RuntimeError("Received Done without any model predictions")
                    status["state"] = "completed"
                    save_status()
                    print(f"[LaGym] completed: {status}", flush=True)
                    return
                pending_plan = True
                obs, info = payload
                started = time.monotonic()
                agent_input, audit = adapter.convert(obs, info)
                inference_started = time.monotonic()
                trajectory = agent.compute_trajectory_two_stage_search(
                    agent_input,
                    observation_timestamps=tuple(audit["history_timestamps"]) if tail.cache_observations else None,
                )
                inference_seconds = time.monotonic() - inference_started
                if (
                    not np.isclose(trajectory.trajectory_sampling.interval_length, HUGSIM_PLAN_INTERVAL)
                    or not np.isclose(trajectory.trajectory_sampling.time_horizon, HUGSIM_PLAN_HORIZON)
                ):
                    raise ValueError("Model must return a 4 s trajectory at 0.5 s intervals")
                poses = np.asarray(trajectory.poses)
                status["model_inferences"] += 1
                if enable_search:
                    audit["search"] = agent.last_two_stage_search_audit
                plan = to_hugsim_plan(poses)
                audit.update({
                    "step": status["plans_sent"],
                    "planning_seconds": time.monotonic() - started,
                    "inference_seconds": inference_seconds,
                    "model_inference_index": status["model_inferences"] - 1,
                    "navsim_poses": poses.tolist(),
                    "hugsim_plan": plan.tolist(),
                    "ego_speed": float(agent_input.ego_statuses[-1].ego_velocity[0]),
                })
                write_payload(plan_pipe, plan, args.pipe_timeout)
                pending_plan = False
                status["state"] = "running"
                status["plans_sent"] += 1
                status["warmup_steps"] += int(audit["padded_frames"] > 0)
                log.write(json.dumps(audit, allow_nan=False) + "\n")
                log.flush()
                save_status()
                print(f"[LaGym] step={audit['step']} t={audit['timestamp']:.2f} "
                      f"padded={audit['padded_frames']} plan_last={plan[-1].tolist()}", flush=True)
    except BaseException as error:
        status.update(state="failed", error=f"{type(error).__name__}: {error}")
        save_status()
        # None is the upstream AD-failure sentinel, not a brake/straight fallback.
        # Some upstream revisions error after receiving it; the failed status file
        # is authoritative, regardless of the simulator's process return code.
        if pending_plan:
            try:
                write_payload(args.output / "plan_pipe", None, min(args.pipe_timeout, 5.0))
            except Exception:
                traceback.print_exc()
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--camera-path", type=Path, required=True,
                        help="Exactly the same camera YAML passed to HUGSIM --camera_path")
    parser.add_argument("--sim-dt", type=float, default=0.25,
                        help="Simulator observation interval; does not change simulator dynamics")
    parser.add_argument("--pipe-timeout", type=float, default=os.environ.get("HUGSIM_PIPE_TIMEOUT") or 600.0)
    parser.add_argument("--check-only", action="store_true", help="Load model only, without opening FIFOs")
    args, overrides = parser.parse_known_args()
    if not np.isfinite(args.pipe_timeout) or args.pipe_timeout <= 0:
        parser.error("--pipe-timeout must be positive and finite")
    run(args, overrides)


if __name__ == "__main__":
    main()
