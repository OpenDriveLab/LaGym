"""First-chunk maneuver proposals and adaptive HUGSIM continuations."""

import math
from typing import Any, Dict

import torch

from navsim.agents.lagym.planning.model.head import DiffusionPlanningHead
from navsim.agents.lagym.planning.search.config import HugSimGuidanceConfig, HugSimTailConfig
from navsim.agents.lagym.planning.search.hugsim.maneuvers import build_distance_maneuvers
from navsim.agents.lagym.planning.search.hugsim.tail_guidance import SharedNoiseKinematicGuidance


@torch.no_grad()
def sample_maneuver_candidates(
    head: DiffusionPlanningHead,
    scene_memory: torch.Tensor,
    *,
    ego_status: torch.Tensor,
    guidance: HugSimGuidanceConfig,
) -> Dict[str, Any]:
    """Generate six distance and turn variants from one learned 2 s trajectory."""
    if head.training:
        raise RuntimeError("Maneuver sampling requires eval mode (dropout disabled).")
    if not guidance.enabled:
        raise ValueError("HUGSIM two-stage search requires first-stage guidance.")
    baseline = head.sample_candidates(scene_memory, ego_status=ego_status)
    reference = baseline["trajectory"]
    candidates = build_distance_maneuvers(
        reference,
        max_lateral_offset_m=guidance.max_lateral_offset_m * guidance.strength,
    )
    return {"trajectory": reference, "candidate_trajectories": candidates}


@torch.no_grad()
def sample_continuation_candidates(
    head: DiffusionPlanningHead,
    scene_memory: torch.Tensor,
    *,
    ego_status: torch.Tensor,
    first_trajectory: torch.Tensor,
    interval_length: float,
    tail: HugSimTailConfig,
) -> Dict[str, Any]:
    """Sample the baseline and adaptive tails in one pass from the selected chunk's end frame.

    The first chunk stays in the original ego frame and is never modified.
    """
    if head.training:
        raise RuntimeError("Continuation sampling requires eval mode.")
    denoising_steps = tail.guidance_denoising_steps
    if (
        not isinstance(denoising_steps, int)
        or isinstance(denoising_steps, bool)
        or not 1 <= denoising_steps <= head.model.diffusion_inference_steps
    ):
        raise ValueError(
            "Continuation denoising_steps must be an integer between 1 "
            f"and the model's {head.model.diffusion_inference_steps} inference steps."
        )
    braking_rates_mps2 = tuple(tail.guidance_braking_rates_mps2)
    optimization_steps = tail.guidance_optimization_steps
    optimization_device = tail.guidance_optimization_device
    step_size = tail.guidance_step_size
    max_update_m = tail.guidance_max_update_m
    reference_comfort_weight = tail.guidance_reference_comfort_weight
    if not braking_rates_mps2 or any(not math.isfinite(float(v)) or v < 0 for v in braking_rates_mps2):
        raise ValueError("Adaptive braking rates must be finite and non-negative.")
    if (
        not isinstance(optimization_steps, int)
        or isinstance(optimization_steps, bool)
        or optimization_steps < 1
    ):
        raise ValueError("Adaptive optimization_steps must be a positive integer.")
    for name, value in (
        ("step size", step_size), ("maximum update", max_update_m), ("interval", interval_length),
    ):
        if not math.isfinite(float(value)) or value <= 0:
            raise ValueError(f"Adaptive {name} must be finite and positive.")
    if not math.isfinite(reference_comfort_weight) or reference_comfort_weight < 0:
        raise ValueError("Reference comfort weight must be finite and non-negative.")
    if optimization_device not in {"cpu", "native"}:
        raise ValueError("Adaptive optimization_device must be cpu or native.")

    memory, current_status = head.prepare_conditioning(scene_memory, ego_status)
    batch, count = memory.shape[0], 1 + len(braking_rates_mps2)
    initial_noise = head.model.shared_initial_noise(memory, count)
    rates = first_trajectory.new_tensor(braking_rates_mps2)[None].expand(batch, -1)
    guidance = SharedNoiseKinematicGuidance(
        first_trajectory=first_trajectory, braking_rates_mps2=rates,
        interval_length=interval_length, denoising_steps=denoising_steps,
        optimization_steps=optimization_steps, step_size=step_size,
        max_update_m=max_update_m,
        reference_comfort_weight=reference_comfort_weight,
        optimization_device=optimization_device,
    )
    output = head.model.sample(
        memory, current_status, num_candidates=count, initial_noise=initial_noise,
        search_guidance=guidance,
    )
    # Inactive tails use the baseline from this same denoising pass.
    candidates = output["candidate_trajectories"]
    candidates = torch.where(
        guidance.active_branches[..., None, None], candidates, candidates[:, :1],
    )
    names = ("baseline",) + tuple(
        "adaptive_coast" if rate == 0 else f"adaptive_brake_{rate:g}mps2"
        for rate in braking_rates_mps2
    )
    return {
        "trajectory": candidates[:, 0],
        "candidate_trajectories": candidates,
        "candidate_guidance_branch_names": names,
        "candidate_guidance_distance_reductions_m": guidance.target_distance_reductions_m,
        "candidate_guidance_active": guidance.active_branches,
        "tail_denoising_passes": 1,
    }
