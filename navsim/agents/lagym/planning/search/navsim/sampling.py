"""Shared-noise NAVSIM proposals for a root or child stage."""

from typing import Any, Dict, Optional

import torch

from navsim.agents.lagym.planning.model.head import DiffusionPlanningHead
from navsim.agents.lagym.planning.search.config import NavsimLateralGuidanceConfig
from navsim.agents.lagym.planning.search.navsim.lateral_guidance import (
    LateralGuidance,
    build_child_scales,
    build_lateral_scales,
    waypoint_profile,
)


def _stage_scales(
    memory: torch.Tensor,
    count: int,
    guidance: NavsimLateralGuidanceConfig,
    parent_output: Optional[Dict[str, Any]],
) -> torch.Tensor:
    """Zero-offset parents branch like roots. Others continue or relax their offset."""
    def root_scales() -> torch.Tensor:
        return build_lateral_scales(
            count, magnitudes=guidance.lateral_scales, reference=memory,
        )[None].expand(memory.shape[0], -1).clone()

    parent = None if parent_output is None else parent_output.get("candidate_guidance_lateral_scale")
    if parent is None:
        return root_scales()
    parent = parent.reshape(memory.shape[0], 1).to(memory)
    if not bool(torch.isfinite(parent).all()) or bool((parent.abs() > 1).any()):
        raise ValueError("Inherited guidance scales must be finite and in [-1,1].")

    continuation = parent * build_child_scales(count, memory)
    # Pure continuations can have more children than the number of root offsets.
    if bool((parent != 0).all()):
        return continuation
    return torch.where(parent != 0, continuation, root_scales())


@torch.no_grad()
def sample_stage(
    head: DiffusionPlanningHead,
    scene_memory: torch.Tensor,
    *,
    ego_status: torch.Tensor,
    num_candidates: Optional[int],
    parent_output: Optional[Dict[str, Any]],
    guidance: NavsimLateralGuidanceConfig,
) -> Dict[str, Any]:
    """Use one initial draw for the reference, all candidates and all parents."""
    if head.training:
        raise RuntimeError("Search sampling requires eval mode (dropout disabled).")
    count = 1 if num_candidates is None else int(num_candidates)
    if count <= 0:
        raise ValueError("num_candidates must be positive.")
    model = head.model
    if guidance.enabled and not 1 <= guidance.denoising_steps <= model.diffusion_inference_steps:
        raise ValueError("Lateral guidance steps must be between 1 and the inference step count.")

    memory, status = head.prepare_conditioning(scene_memory, ego_status)
    noise = model.shared_initial_noise(memory, count)
    if not guidance.enabled:
        return model.sample(memory, status, num_candidates=count, initial_noise=noise)

    scale = _stage_scales(memory, count, guidance, parent_output)
    baseline = model.sample(memory, status, initial_noise=noise[:, :1])
    reference = baseline["trajectory"]
    lateral = LateralGuidance(
        reference_trajectory=reference,
        lateral_scale=scale,
        waypoint_weights=waypoint_profile(guidance.waypoint_profile, head.num_poses, reference),
        max_offset_m=guidance.max_lateral_offset_m,
        strength=guidance.strength,
        denoising_steps=guidance.denoising_steps,
    )
    output = model.sample(
        memory, status, num_candidates=count, initial_noise=noise, search_guidance=lateral,
    )
    # A zero-offset branch must match the single-candidate B0 exactly, including
    # stop children at nonzero indices. Avoid batched-kernel rounding drift.
    candidates = torch.where(
        lateral.active_branches[..., None, None],
        output["candidate_trajectories"],
        reference[:, None],
    )
    return {
        "trajectory": candidates[:, 0],
        "candidate_trajectories": candidates,
        "candidate_guidance_lateral_scale": scale,
        "candidate_guidance_lateral_offset_m": scale * lateral.max_offset_m * lateral.strength,
    }
