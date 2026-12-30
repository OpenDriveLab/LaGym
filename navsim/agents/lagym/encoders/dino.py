from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence, Tuple

import torch
import torch.nn as nn

import navsim
from navsim.agents.lagym.common.checkpoint_io import (
    checkpoint_state_dict,
    load_checkpoint,
    load_component_state,
)
from navsim.agents.lagym.world_model.state import WorldModelState

DinoVersion = Literal["dino2"]

# The vendored Torch Hub source sits alongside navsim in both checkouts and wheels.
DINO2_REPO = str(Path(navsim.__file__).resolve().parent.parent / "third_party" / "dinov2")
DINO2_CKPT = "./ckpts/dinov2_vitb14_reg4_pretrain.pth"
DINO2_MODEL = "dinov2_vitb14_reg"

@dataclass(frozen=True)
class DinoBackboneSpec:
    repo: str
    model_name: str
    checkpoint_path: str
    patch_size: int
    feature_dim: int = 768
    micro_batch_size: int = 32


_DINO_BACKBONES = {
    "dino2": DinoBackboneSpec(
        repo=DINO2_REPO,
        model_name=DINO2_MODEL,
        checkpoint_path=DINO2_CKPT,
        patch_size=14,
    ),
}


def get_dino_backbone_spec(version: DinoVersion) -> DinoBackboneSpec:
    try:
        return _DINO_BACKBONES[version]
    except KeyError as error:
        raise ValueError(f"Unsupported DINO version {version!r}; expected 'dino2'.") from error


def build_dino_backbone(
    version: DinoVersion,
    *,
    trainable: bool = False,
    strict: bool = False,
    repo_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
) -> torch.nn.Module:
    spec = get_dino_backbone_spec(version)
    repo = Path(spec.repo if repo_path is None else repo_path).expanduser()
    checkpoint = Path(spec.checkpoint_path if checkpoint_path is None else checkpoint_path).expanduser()
    if not repo.is_dir():
        raise FileNotFoundError(f"DINO repository not found: {repo}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DINO checkpoint not found: {checkpoint}")
    model = torch.hub.load(
        str(repo),
        spec.model_name,
        source="local",
        pretrained=False,
    )

    state = checkpoint_state_dict(load_checkpoint(checkpoint))
    try:
        result = load_component_state(model, state, component="DINO backbone", strict=strict)
    except ValueError as error:
        raise RuntimeError(f"Incompatible DINO backbone in {checkpoint}: {error}") from error

    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)
    if missing:
        print(f"[DINO] missing keys ({len(missing)}): {missing[:10]}")
    if unexpected:
        print(f"[DINO] unexpected keys ({len(unexpected)}): {unexpected[:10]}")

    model.train(mode=trainable)
    model.requires_grad_(trainable)
    return model


class MultiCameraDinoEncoder(nn.Module):
    """Encode synchronized cameras with one shared vanilla DINO backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        cameras: Sequence[str],
        image_size: Tuple[int, int],
        patch_size: int,
        dino_dim: int,
        micro_batch_size: int,
    ) -> None:
        super().__init__()
        backbone.requires_grad_(False)
        backbone.eval()
        object.__setattr__(self, "_backbone", backbone)
        self.cameras = tuple(str(name).upper() for name in cameras)
        self.image_size = tuple(int(value) for value in image_size)
        self.patch_size = int(patch_size)
        self.dino_dim = int(dino_dim)
        self.micro_batch_size = int(micro_batch_size)
        if not self.cameras:
            raise ValueError("At least one DINO camera stream is required.")
        if self.patch_size <= 0 or self.micro_batch_size <= 0:
            raise ValueError("Patch and micro-batch sizes must be positive.")
        if any(size % self.patch_size for size in self.image_size):
            raise ValueError(
                f"DINO image size {self.image_size} must be divisible by "
                f"patch_size={self.patch_size}."
            )

    @property
    def backbone(self) -> nn.Module:
        return object.__getattribute__(self, "_backbone")

    def _apply(
        self,
        fn,
        recurse: bool = True,
    ) -> "MultiCameraDinoEncoder":
        super()._apply(fn, recurse=recurse)
        self.backbone._apply(fn, recurse=recurse)
        return self

    @property
    def num_streams(self) -> int:
        return len(self.cameras)

    @property
    def state_dim(self) -> int:
        return self.dino_dim

    @property
    def patch_grid_shape(self) -> Tuple[int, int]:
        return tuple(size // self.patch_size for size in self.image_size)

    @property
    def tokens_per_stream(self) -> int:
        height, width = self.patch_grid_shape
        return int(height) * int(width)

    @property
    def device(self) -> torch.device:
        return next(self.backbone.parameters()).device

    def train(self, mode: bool = True) -> "MultiCameraDinoEncoder":
        super().train(False)
        self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> WorldModelState:
        if images.ndim != 6:
            raise ValueError(
                "Expected vanilla-DINO images [B,T,C,3,H,W], got "
                f"{tuple(images.shape)}."
            )
        batch, frames, cameras = images.shape[:3]
        if cameras != self.num_streams:
            raise ValueError(
                f"Expected {self.num_streams} DINO cameras, got {cameras}."
            )
        if tuple(images.shape[-2:]) != self.image_size:
            raise ValueError(
                f"Expected DINO image size {self.image_size}, got "
                f"{tuple(images.shape[-2:])}."
            )

        flat = images.reshape(batch * frames * cameras, *images.shape[3:])
        outputs = []
        with torch.no_grad():
            for start in range(0, flat.shape[0], self.micro_batch_size):
                result = self.backbone.forward_features(
                    flat[start : start + self.micro_batch_size]
                )
                patches = (
                    result["x_norm_patchtokens"]
                    if isinstance(result, Mapping)
                    else result
                )
                if patches.ndim != 3:
                    raise ValueError(
                        "DINO must return patch tokens [B,N,D], got "
                        f"{tuple(patches.shape)}."
                    )
                outputs.append(patches.float())
        encoded = torch.cat(outputs, dim=0)
        if encoded.shape[-2] != self.tokens_per_stream:
            raise ValueError(
                f"Expected {self.tokens_per_stream} DINO patches per camera, "
                f"got {encoded.shape[-2]}."
            )
        if encoded.shape[-1] != self.state_dim:
            raise ValueError(
                f"Expected DINO dim={self.state_dim}, got {encoded.shape[-1]}."
            )
        return WorldModelState(
            visual_tokens=encoded.reshape(
                batch,
                frames,
                cameras * self.tokens_per_stream,
                self.state_dim,
            )
        )
