"""Shared checkpoint IO, exact component extraction, and validated tensor loading."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Type, TypeVar, get_args, get_origin, get_type_hints
import zipfile

import torch
from torch import nn


_COMPONENT_PREFIXES = {
    "world_model": "agent.world_model.model.",
    "reward_model": "agent.reward_model.",
    "planning_head": "agent.planning_head.",
    "grpo_reference_policy": "agent.grpo_reference_policy.",
}
CheckpointSource = str | Path | Mapping[str, Any]
ConfigT = TypeVar("ConfigT")


@dataclass(frozen=True)
class CheckpointLoadResult:
    path: str
    loaded_keys: int
    skipped_keys: int = 0
    missing_keys: Tuple[str, ...] = ()
    unexpected_keys: Tuple[str, ...] = ()


def load_checkpoint(path: CheckpointSource) -> Mapping[str, Any]:
    """Read a checkpoint safely on CPU, or reuse an already loaded mapping."""
    if isinstance(path, Mapping):
        return path
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    checkpoint = torch.load(source, map_location="cpu", weights_only=True,
                            mmap=zipfile.is_zipfile(source))
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Expected a checkpoint mapping at {source}, got {type(checkpoint).__name__}.")
    return checkpoint


def checkpoint_state_dict(checkpoint: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    """Return the current Lightning state_dict or an unwrapped tensor export."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError("Checkpoint must be a mapping.")
    state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, Mapping) or not state or not all(
        isinstance(key, str) and key and torch.is_tensor(value) for key, value in state.items()
    ):
        raise ValueError("Checkpoint state must be a nonempty string-to-tensor mapping.")
    return dict(state)


def extract_component_state(
    checkpoint: Mapping[str, Any], component: str, *, required: bool = True,
) -> Dict[str, torch.Tensor]:
    """Extract an exact Lightning component, or accept a raw component export.

    Missing optional components return an empty dict only for wrapped checkpoints.
    Other wrappers, inferred prefixes, and partial shape filtering are unsupported.
    """
    if component not in _COMPONENT_PREFIXES:
        raise ValueError(f"Unsupported checkpoint component: {component!r}.")
    state = checkpoint_state_dict(checkpoint)
    if "state_dict" not in checkpoint:
        return state
    prefix = _COMPONENT_PREFIXES[component]
    selected = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
    if not selected and required:
        raise ValueError(f"Checkpoint state_dict has no {component} tensors under {prefix!r}.")
    return selected


def load_component_state(
    model: nn.Module, state: Mapping[str, torch.Tensor], *, component: str,
    strict: bool = True,
) -> CheckpointLoadResult:
    """Validate tensors before copying; non-strict mode serves DINO backbones.

    WM, reward, planner, and reference-policy callers use strict loading. DINO's
    existing non-strict mode reports missing/unexpected keys but still rejects
    every shape mismatch before copying any tensor.
    """
    state = checkpoint_state_dict(state)
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    unexpected = sorted(set(state) - set(expected))
    mismatched = {key: {"saved": tuple(state[key].shape), "expected": tuple(expected[key].shape)}
                  for key in set(state) & set(expected)
                  if tuple(state[key].shape) != tuple(expected[key].shape)}
    if mismatched or (strict and (missing or unexpected)):
        raise ValueError(f"{component} checkpoint mismatch: missing={missing}, "
                         f"unexpected={unexpected}, shapes={mismatched}.")
    model.load_state_dict(state, strict=strict)
    return CheckpointLoadResult(
        path="<in-memory>", loaded_keys=len(set(state) & set(expected)),
        skipped_keys=len(unexpected), missing_keys=tuple(missing),
        unexpected_keys=tuple(unexpected),
    )


def load_world_model_checkpoint(
    model: nn.Module, path: CheckpointSource,
) -> CheckpointLoadResult:
    """Restore every WM tensor; partial/shape-filtered loading is unsupported."""
    checkpoint = load_checkpoint(path)
    backend = checkpoint.get("world_model_backend", "dino")
    if backend != "dino":
        raise ValueError(f"Expected a DINO checkpoint, got world_model_backend={backend!r}.")
    config = checkpoint.get("model_config")
    if config is not None and not isinstance(config, Mapping):
        raise ValueError("Checkpoint model_config must be a mapping.")
    result = load_component_state(
        model, extract_component_state(checkpoint, "world_model"), component="world_model",
    )
    source = "<in-memory>" if isinstance(path, Mapping) else str(Path(path).expanduser())
    return replace(result, path=source)


def model_config_from_checkpoint(
    path: CheckpointSource, config_type: Type[ConfigT], fallback: Optional[ConfigT] = None,
) -> ConfigT:
    """Parse WM architecture metadata, optionally overlaying caller defaults.

    Metadata-driven evaluation requires model_config. An explicit fallback lets
    training construct a fresh model or load a raw tensor component export.
    """
    if not path and not isinstance(path, Mapping):
        if fallback is not None:
            return fallback
        raise ValueError("A checkpoint with model_config metadata is required.")
    checkpoint = load_checkpoint(path)
    if checkpoint.get("world_model_backend", "dino") != "dino":
        raise ValueError("World-model configuration requires a DINO checkpoint.")
    raw = checkpoint.get("model_config")
    if raw is None and fallback is not None:
        return fallback
    if not isinstance(raw, Mapping) or (not raw and fallback is None):
        raise ValueError("Checkpoint requires nonempty model_config metadata.")
    base = fallback if fallback is not None else config_type()
    defaults = {item.name: getattr(base, item.name) for item in fields(config_type)}
    unknown = sorted(set(raw) - set(defaults))
    if unknown:
        raise ValueError(f"Unknown {config_type.__name__} checkpoint fields: {unknown}.")
    merged = {**defaults, **raw}
    annotations = get_type_hints(config_type)
    for name, default in defaults.items():
        annotation = annotations.get(name)
        tuple_field = isinstance(default, tuple) or any(
            item is tuple or get_origin(item) is tuple
            for item in (annotation, *get_args(annotation))
        )
        if tuple_field and isinstance(merged[name], list):
            merged[name] = tuple(merged[name])
    try:
        return config_type(**merged)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid checkpoint model_config: {error}") from error
