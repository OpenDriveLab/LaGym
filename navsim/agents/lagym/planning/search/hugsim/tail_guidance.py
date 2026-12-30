"""Kinematic guidance for HUGSIM second-stage diffusion samples."""

import math
from dataclasses import dataclass, replace
from typing import Optional

import torch


@dataclass(frozen=True)
class KinematicTailGuidance:
    """Softly adapt a learned continuation to its incoming kinematics.

    The reference polyline remains the model's B0 prediction. Targets only
    reparameterize progress on that polyline; ``apply`` still takes bounded
    gradient steps on each denoiser prediction. The objective uses trajectory
    geometry and incoming kinematics without invoking a tracking controller.
    """

    reference_trajectory: torch.Tensor  # [B,H,3], second-chunk local frame
    first_trajectory: torch.Tensor  # [B,H1,3], original ego frame
    distance_reductions_m: torch.Tensor  # [B,K], trust envelope; zero disables guidance
    interval_length: float = 0.5
    denoising_steps: int = 2
    optimization_steps: int = 3
    step_size: float = 0.08
    max_update_m: float = 0.06
    max_update_rad: float = 0.025
    max_acceleration_mps2: float = 2.5
    max_jerk_mps3: float = 4.0
    braking_rates_mps2: Optional[torch.Tensor] = None  # [B,K], coast is zero
    acceleration_decay_seconds: float = 0.5
    reference_comfort_weight: float = 2.0
    optimization_device: str = "cpu"

    def __post_init__(self) -> None:
        reference, history, reductions = (
            self.reference_trajectory, self.first_trajectory, self.distance_reductions_m
        )
        if reference.ndim != 3 or reference.shape[-1] != 3 or reference.shape[1] < 2:
            raise ValueError("Tail reference must have shape [B,H>=2,3].")
        if history.ndim != 3 or history.shape[-1] != 3 or history.shape[1] < 2:
            raise ValueError("First trajectory must have shape [B,H>=2,3].")
        if history.shape[0] != reference.shape[0]:
            raise ValueError("Tail and first-trajectory batch dimensions must match.")
        if reductions.ndim != 2 or reductions.shape[0] != reference.shape[0] or reductions.shape[1] < 1:
            raise ValueError("Tail distance reductions must have shape [B,K>=1].")
        for tensor in (reference, history, reductions):
            if not tensor.is_floating_point() or not bool(torch.isfinite(tensor).all()):
                raise ValueError("Tail guidance tensors must be finite and floating point.")
        if bool((reductions < 0).any()):
            raise ValueError("Tail distance reductions must be non-negative.")
        for name in (
            "interval_length", "step_size", "max_update_m", "max_update_rad",
            "max_acceleration_mps2", "max_jerk_mps3",
        ):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        for name in ("denoising_steps", "optimization_steps"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")

        rates = self.braking_rates_mps2
        if rates is None or rates.shape != self.distance_reductions_m.shape:
            raise ValueError("Adaptive braking rates must have shape [B,K].")
        if not bool(torch.isfinite(rates).all()) or bool((rates < 0).any()):
            raise ValueError("Adaptive braking rates must be finite and non-negative.")
        if not math.isfinite(self.acceleration_decay_seconds) or self.acceleration_decay_seconds <= 0:
            raise ValueError("Acceleration decay must be finite and positive.")
        if not math.isfinite(self.reference_comfort_weight) or self.reference_comfort_weight < 0:
            raise ValueError("Reference comfort weight must be finite and non-negative.")
        if self.optimization_device not in {"cpu", "native"}:
            raise ValueError("Adaptive optimization_device must be cpu or native.")

    @staticmethod
    def _wrap(angle: torch.Tensor) -> torch.Tensor:
        return torch.atan2(angle.sin(), angle.cos())

    def _local_history(self, like: torch.Tensor) -> torch.Tensor:
        """Last three first-chunk poses in the continuation's own frame."""

        history = self.first_trajectory.detach().to(like)
        history = torch.cat([torch.zeros_like(history[:, :1]), history], dim=1)[:, -3:]
        origin = history[:, -1]
        delta = history[..., :2] - origin[:, None, :2]
        cos, sin = origin[:, 2].cos()[:, None], origin[:, 2].sin()[:, None]
        xy = torch.stack([
            cos * delta[..., 0] + sin * delta[..., 1],
            -sin * delta[..., 0] + cos * delta[..., 1],
        ], dim=-1)
        heading = self._wrap(history[..., 2] - origin[:, None, 2])
        return torch.cat([xy, heading[..., None]], dim=-1)

    @property
    def active_branches(self) -> torch.Tensor:
        reference = self.reference_trajectory.detach().float()
        points = torch.cat([torch.zeros_like(reference[:, :1]), reference], dim=1)
        delta = points[:, 1:, :2] - points[:, :-1, :2]
        previous_heading = points[:, :-1, 2]
        forward = delta[..., 0] * previous_heading.cos() + delta[..., 1] * previous_heading.sin()
        travel = torch.linalg.vector_norm(delta, dim=-1).sum(-1)
        history = self._local_history(reference)
        # Leave stopping/near-stationary and reversing plans to the model. This
        # guidance is a forward-driving continuation preference, not a repair.
        incoming_forward = history[:, -1, 0] - history[:, -2, 0]
        suitable = (travel > 0.2) & (incoming_forward > 0.05) & (forward >= -0.02).all(-1)
        return (self.distance_reductions_m > 0) & suitable[:, None].to(self.distance_reductions_m.device)

    def apply(self, physical: torch.Tensor, *, step: int, total_steps: int) -> torch.Tensor:
        if step < total_steps - self.denoising_steps:
            return physical
        if (
            self.optimization_device == "cpu"
            and physical.device.type in {"cuda", "mps"}
            and physical.ndim == 4 and physical.shape[-2] == 4
            and physical.numel() <= 256
        ):
            return self._apply_on_cpu(physical, step=step, total_steps=total_steps)
        return self._optimize(physical, step=step, total_steps=total_steps)

    def _apply_on_cpu(self, physical: torch.Tensor, *, step: int, total_steps: int) -> torch.Tensor:
        """Transfer a small detached x0 problem once, without model tensors.

        Keeping fixed reference tensors on CPU throughout optimization
        avoids dozens of tiny accelerator kernels and host synchronizations.
        The ordinary bounded optimizer and locked objective remain identical.
        """

        fixed = {}
        for name in (
            "reference_trajectory", "first_trajectory", "distance_reductions_m",
            "braking_rates_mps2",
        ):
            value = getattr(self, name)
            fixed[name] = None if value is None else value.detach().to(device="cpu")
        local = replace(self, **fixed, optimization_device="native")
        result = local.apply(physical.detach().to(device="cpu"), step=step, total_steps=total_steps)
        return result.to(device=physical.device, dtype=physical.dtype)

    def _optimize(self, physical: torch.Tensor, *, step: int, total_steps: int) -> torch.Tensor:
        if step < total_steps - self.denoising_steps:
            return physical
        expected = (*self.distance_reductions_m.shape, self.reference_trajectory.shape[1], 3)
        if tuple(physical.shape) != expected:
            raise ValueError(f"Tail guidance expected {expected}, got {tuple(physical.shape)}.")
        active = self.active_branches.to(physical.device)
        finite = torch.isfinite(physical).all(dim=(-1, -2))
        # An invalid intermediate branch falls back to the finite, actual
        # unguided model output; never send NaNs into a DDIM transition.
        safe_physical = torch.where(
            finite[..., None, None], physical,
            self.reference_trajectory.detach().to(physical)[:, None].expand_as(physical),
        )
        active = active & finite
        if not bool(active.any()):
            return safe_physical
        # This scope works inside inference_mode/no_grad without constructing
        # a model/WM graph. Gradients exist only for the current physical x0.
        with torch.inference_mode(False), torch.enable_grad():
            value = torch.nan_to_num(physical.detach().float()).clone()
            targets = self._targets(value).detach()
            reference = self.reference_trajectory.detach().to(value)[:, None]
            active_local = active.clone()
            for _ in range(self.optimization_steps):
                value = value.detach().requires_grad_(True)
                energy = self._energy(value, targets)
                gradient = torch.autograd.grad(energy[active_local].sum(), value)[0]
                gradient = torch.nan_to_num(gradient)
                xy_step = self.step_size * gradient[..., :2]
                norm = torch.linalg.vector_norm(xy_step, dim=-1, keepdim=True).clamp_min(1e-8)
                xy_step = xy_step * (self.max_update_m / norm).clamp(max=1)
                yaw_step = (self.step_size * gradient[..., 2:3]).clamp(-self.max_update_rad, self.max_update_rad)
                update = torch.cat([xy_step, yaw_step], dim=-1)
                # A small backtracking step cannot worsen the soft objective.
                # Absolute B0 envelopes bound repeated denoiser corrections.
                original = value.detach()
                pending = active_local.clone()
                result = original
                for shrink in (1.0, 0.5, 0.25, 0.125):
                    proposed = original - shrink * update.detach()
                    offset = proposed[..., :2] - reference[..., :2]
                    envelope = self.distance_reductions_m.detach().to(value)[..., None, None] + 0.15
                    distance = torch.linalg.vector_norm(offset, dim=-1, keepdim=True).clamp_min(1e-8)
                    xy = reference[..., :2] + offset * (envelope / distance).clamp(max=1)
                    yaw = reference[..., 2:3] + self._wrap(proposed[..., 2:3] - reference[..., 2:3]).clamp(-0.2, 0.2)
                    # When an intermediate model prediction starts outside
                    # the B0 envelope, approach it by a bounded step instead
                    # of projecting it to a hand-written reference at once.
                    displacement = xy - original[..., :2]
                    size = torch.linalg.vector_norm(displacement, dim=-1, keepdim=True).clamp_min(1e-8)
                    xy = original[..., :2] + displacement * (shrink * self.max_update_m / size).clamp(max=1)
                    yaw_delta = self._wrap(yaw - original[..., 2:3]).clamp(-shrink * self.max_update_rad, shrink * self.max_update_rad)
                    proposed = torch.cat([xy, self._wrap(original[..., 2:3] + yaw_delta)], dim=-1)
                    proposed_energy = self._energy(proposed, targets)
                    accept = pending & torch.isfinite(proposed_energy) & (proposed_energy <= energy.detach())
                    result = torch.where(accept[..., None, None], proposed, result).detach()
                    # Accepted branches keep their step; retry only rejected
                    # branches with the same gradient and smaller displacement.
                    pending = pending & ~accept
                    if not bool(pending.any()):
                        break
                value = result
            result = value.detach().to(physical.dtype)
        return torch.where(active[..., None, None], result, safe_physical)

    def target_progress(self, like: torch.Tensor) -> torch.Tensor:
        """Progress with continuous incoming acceleration decaying to braking."""

        history = self._local_history(like)
        velocity = torch.linalg.vector_norm(history[:, 1:, :2] - history[:, :-1, :2], dim=-1) / self.interval_length
        incoming = velocity[:, -1:, None]
        acceleration = ((velocity[:, -1:] - velocity[:, -2:-1]) / self.interval_length).clamp(
            -self.max_acceleration_mps2, self.max_acceleration_mps2,
        )[..., None]
        times = torch.arange(1, self.reference_trajectory.shape[1] + 1, device=like.device, dtype=like.dtype)[None, None] * self.interval_length
        braking = self.braking_rates_mps2.detach().to(like)[..., None]
        decay = self.acceleration_decay_seconds
        # Integral of v(t)=v0+(a0+b)*tau*(1-exp(-t/tau))-b*t.
        target = (
            incoming * times
            + (acceleration + braking) * decay * (times - decay * (1 - torch.exp(-times / decay)))
            - 0.5 * braking * times.square()
        )
        target = target.clamp_min(0).cummax(-1).values
        reference = self.reference_trajectory.detach().to(like)
        points = torch.cat([torch.zeros_like(reference[:, :1]), reference], dim=1)
        arc = torch.linalg.vector_norm(points[:, 1:, :2] - points[:, :-1, :2], dim=-1).cumsum(-1)
        # Guidance may reduce B0 progress, but must not ask the model to move
        # farther than its original path or extrapolate outside that path.
        return torch.minimum(target, arc[:, None])

    def _targets(self, like: torch.Tensor) -> torch.Tensor:
        reference = self.reference_trajectory.detach().to(like)
        points = torch.cat([torch.zeros_like(reference[:, :1]), reference], dim=1)
        lengths = torch.linalg.vector_norm(points[:, 1:, :2] - points[:, :-1, :2], dim=-1)
        arc = torch.cat([torch.zeros_like(lengths[:, :1]), lengths.cumsum(-1)], dim=-1)
        target_arc = self.target_progress(like)
        batch, count, poses = target_arc.shape
        upper = torch.searchsorted(arc.contiguous(), target_arc.reshape(batch, -1).contiguous(), right=True)
        upper = upper.reshape(batch, count, poses).clamp(1, reference.shape[1])
        lower = upper - 1
        all_points = points[:, None].expand(-1, count, -1, -1)
        lo = all_points.gather(2, lower[..., None].expand(-1, -1, -1, 3))
        hi = all_points.gather(2, upper[..., None].expand(-1, -1, -1, 3))
        all_arc = arc[:, None].expand(-1, count, -1)
        lo_arc, hi_arc = all_arc.gather(2, lower), all_arc.gather(2, upper)
        fraction = ((target_arc - lo_arc) / (hi_arc - lo_arc).clamp_min(1e-6)).clamp(0, 1)
        xy = lo[..., :2] + fraction[..., None] * (hi[..., :2] - lo[..., :2])
        # The simulator obtains heading from XY, so target tangents do too.
        tangent = hi[..., :2] - lo[..., :2]
        heading = torch.atan2(tangent[..., 1], tangent[..., 0])
        return torch.cat([xy, heading[..., None]], dim=-1)

    def _energy(self, candidate: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        dt = self.interval_length
        history = self._local_history(candidate)[:, None].expand(-1, candidate.shape[1], -1, -1)
        points = torch.cat([history[..., :2], candidate[..., :2]], dim=-2)
        delta = points[..., 1:, :] - points[..., :-1, :]
        velocity = delta / dt
        acceleration = (velocity[..., 1:, :] - velocity[..., :-1, :]) / dt
        jerk = (acceleration[..., 1:, :] - acceleration[..., :-1, :]) / dt
        length = torch.linalg.vector_norm(delta, dim=-1)
        # Curvature is based entirely on XY chords; optimizing a separate yaw
        # channel cannot change HUGSIM's actual reference heading.
        previous, following = delta[..., :-1, :], delta[..., 1:, :]
        dot = (previous * following).sum(-1)
        cross = previous[..., 0] * following[..., 1] - previous[..., 1] * following[..., 0]
        valid = (length[..., :-1] > 0.1) & (length[..., 1:] > 0.1)
        turn = torch.atan2(torch.where(valid, cross, torch.zeros_like(cross)), torch.where(valid, dot, torch.ones_like(dot)))
        curvature = turn / ((length[..., :-1] + length[..., 1:]) * 0.5).clamp_min(0.25)

        tangent = torch.stack([targets[..., 2].cos(), targets[..., 2].sin()], dim=-1)
        error = candidate[..., :2] - targets[..., :2]
        along = (error * tangent).sum(-1)
        normal = error[..., 0] * -tangent[..., 1] + error[..., 1] * tangent[..., 0]
        path = (along.square() + 4.0 * normal.square()).mean(-1)
        expected_velocity = velocity[..., 1, :] + acceleration[..., 0, :] * dt
        seam_velocity = (velocity[..., 2, :] - expected_velocity).square().sum(-1)
        seam_acceleration = (acceleration[..., 1, :] - acceleration[..., 0, :]).square().sum(-1)
        seam_curvature = (curvature[..., 1] - curvature[..., 0]).square()
        acc_excess = (torch.linalg.vector_norm(acceleration[..., 1:, :], dim=-1) - self.max_acceleration_mps2).clamp_min(0)
        jerk_excess = (torch.linalg.vector_norm(jerk, dim=-1) - self.max_jerk_mps3).clamp_min(0)
        reverse = (-(velocity[..., 2:, :] * tangent).sum(-1)).clamp_min(0)
        energy = (
            path + 0.10 * seam_velocity + 0.015 * seam_acceleration
            + 0.10 * seam_curvature + 0.05 * acc_excess.square().mean(-1)
            + 0.005 * jerk_excess.square().mean(-1) + 0.5 * reverse.square().mean(-1)
        )
        if self.reference_comfort_weight:
            energy = energy + self.reference_comfort_weight * self._reference_comfort_cost(candidate)
        return energy

    def _reference_comfort_cost(self, candidate: torch.Tensor) -> torch.Tensor:
        """Soft official-reference limits, including its forward-chord yaws.

        HUGSIM drops the last XY pose for evaluation, but uses that pose to
        derive the preceding heading. These checks use exactly that geometry,
        the original ego origin, and the untouched first chunk. They guide
        model predictions; the simulator's score definition is unchanged.
        """

        first = self.first_trajectory.detach().to(candidate)
        origin = first[:, -1]
        delta = first[..., :2] - origin[:, None, :2]
        cos, sin = origin[:, 2].cos()[:, None], origin[:, 2].sin()[:, None]
        first_xy = torch.stack([
            cos * delta[..., 0] + sin * delta[..., 1],
            -sin * delta[..., 0] + cos * delta[..., 1],
        ], dim=-1)[:, None].expand(-1, candidate.shape[1], -1, -1)
        ego_xy = torch.stack([
            -origin[:, 2].cos() * origin[:, 0] - origin[:, 2].sin() * origin[:, 1],
            origin[:, 2].sin() * origin[:, 0] - origin[:, 2].cos() * origin[:, 1],
        ], dim=-1)[:, None, None].expand(-1, candidate.shape[1], -1, -1)
        raw_xy = torch.cat([first_xy, candidate[..., :2]], dim=-2)
        chords = raw_xy[..., 1:, :] - raw_xy[..., :-1, :]
        moving = torch.linalg.vector_norm(chords, dim=-1) > 1e-4
        heading = torch.atan2(
            torch.where(moving, chords[..., 1], torch.zeros_like(chords[..., 1])),
            torch.where(moving, chords[..., 0], torch.ones_like(chords[..., 0])),
        )
        initial_heading = -origin[:, 2:3, None].expand(-1, candidate.shape[1], -1)
        headings = torch.cat([initial_heading, heading], dim=-1)
        yaw_rate = self._wrap(headings[..., 1:] - headings[..., :-1]) / self.interval_length
        yaw_acceleration = (yaw_rate[..., 1:] - yaw_rate[..., :-1]) / self.interval_length
        evaluated_xy = torch.cat([ego_xy, raw_xy[..., :-1, :]], dim=-2)
        speed = torch.linalg.vector_norm(evaluated_xy[..., 1:, :] - evaluated_xy[..., :-1, :], dim=-1) / self.interval_length
        acceleration = (speed[..., 1:] - speed[..., :-1]) / self.interval_length
        jerk = (acceleration[..., 1:] - acceleration[..., :-1]) / self.interval_length
        # Small margins keep a converged soft solution away from an all-points
        # binary comfort cutoff. Angular terms also discourage abrupt lateral
        # kinks in the reference path used for TTC extrapolation.
        return (
            2.0 * (yaw_rate.abs() - 0.90).clamp_min(0).square().mean(-1)
            + (yaw_acceleration.abs() - 1.80).clamp_min(0).square().mean(-1)
            + (acceleration - 2.28).clamp_min(0).square().mean(-1)
            + (-acceleration - 3.85).clamp_min(0).square().mean(-1)
            + 0.05 * (jerk.abs() - 7.95).clamp_min(0).square().mean(-1)
        )


class SharedNoiseKinematicGuidance:
    """Guide parallel branches using the same-step unguided B0 prediction.

    This removes a separate complete B0 denoising pass. Each guided branch
    follows the same-step unguided model prediction throughout denoising.
    """

    def __init__(
        self, *, first_trajectory: torch.Tensor,
        braking_rates_mps2: torch.Tensor, interval_length: float,
        denoising_steps: int, optimization_steps: int,
        step_size: float, max_update_m: float,
        reference_comfort_weight: float = 2.0,
        optimization_device: str = "cpu",
    ) -> None:
        self.first_trajectory = first_trajectory
        self.braking_rates_mps2 = braking_rates_mps2
        self.interval_length = interval_length
        self.denoising_steps = denoising_steps
        self.optimization_steps = optimization_steps
        self.step_size = step_size
        self.max_update_m = max_update_m
        self.reference_comfort_weight = reference_comfort_weight
        self.optimization_device = optimization_device
        self._active = torch.zeros(
            first_trajectory.shape[0], 1 + braking_rates_mps2.shape[1],
            device=first_trajectory.device, dtype=torch.bool,
        )
        self.target_distance_reductions_m: Optional[torch.Tensor] = None

    @property
    def active_branches(self) -> torch.Tensor:
        return self._active

    def apply(self, physical: torch.Tensor, *, step: int, total_steps: int) -> torch.Tensor:
        reference = physical[:, 0].detach()
        points = torch.cat([torch.zeros_like(reference[:, :1]), reference], dim=1)
        arc = torch.linalg.vector_norm(points[:, 1:, :2] - points[:, :-1, :2], dim=-1).cumsum(-1)
        # This is a trust envelope, not a commanded distance reduction. The
        # adaptive progress target is computed from the incoming kinematics.
        envelope = arc[:, -1:].expand_as(self.braking_rates_mps2).clamp_min(0.5)
        guidance = KinematicTailGuidance(
            reference_trajectory=reference, first_trajectory=self.first_trajectory,
            distance_reductions_m=envelope,
            braking_rates_mps2=self.braking_rates_mps2,
            interval_length=self.interval_length, denoising_steps=self.denoising_steps,
            optimization_steps=self.optimization_steps, step_size=self.step_size,
            max_update_m=self.max_update_m,
            reference_comfort_weight=self.reference_comfort_weight,
            optimization_device=self.optimization_device,
        )
        self._active = torch.cat([
            torch.zeros_like(guidance.active_branches[:, :1]), guidance.active_branches,
        ], dim=1)
        target_progress = guidance.target_progress(reference)
        self.target_distance_reductions_m = torch.cat([
            arc.new_zeros(arc.shape[0], 1), arc[:, -1:] - target_progress[..., -1],
        ], dim=1)
        guided = guidance.apply(physical[:, 1:], step=step, total_steps=total_steps)
        return torch.cat([physical[:, :1], guided], dim=1)
