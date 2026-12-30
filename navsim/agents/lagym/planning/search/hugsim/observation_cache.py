"""Reuse frozen per-frame DINO visual tokens during overlapping inference."""

from collections import OrderedDict
import math
from typing import Any, Dict, Optional, Sequence, Tuple

import torch

from navsim.agents.lagym.encoders.dino import MultiCameraDinoEncoder
from navsim.agents.lagym.world_model.state import WorldModelState


class FrozenDinoContextCache:
    """Bounded frame-token cache for one chronological simulator episode.

    Only the frozen, frame-independent MultiCameraDinoEncoder is supported.
    Ego status, world-model predictions and temporal planning state are never
    cached. A cold call runs the original complete history unchanged. Later
    calls encode only unique missing timestamps, then assemble that history.
    Different DINO batch sizes can cause tiny accelerator rounding differences;
    this avoids repeated computation without promising GPU bitwise equality.
    """

    def __init__(self, max_frames: int = 16, *, enabled: bool = True) -> None:
        if not isinstance(max_frames, int) or isinstance(max_frames, bool) or max_frames < 1:
            raise ValueError("DINO cache max_frames must be a positive integer.")
        self.max_frames = max_frames
        self.enabled = bool(enabled)
        self._frames: OrderedDict[float, torch.Tensor] = OrderedDict()
        self._signature: Optional[Tuple[Any, ...]] = None
        self._storage: Optional[Tuple[Any, ...]] = None
        self._latest: Optional[float] = None
        self._pending_reset: Optional[str] = "cold_start"
        self._totals = {"calls": 0, "hits": 0, "misses": 0, "encoded_frames": 0, "resets": 0}
        self._metadata: Dict[str, Any] = {}

    @property
    def metadata(self) -> Dict[str, Any]:
        """JSON-safe work counters for the most recent request."""

        return dict(self._metadata)

    def _clear(self, reason: str) -> None:
        self._frames.clear()
        self._signature = None
        self._storage = None
        self._latest = None
        self._pending_reset = reason
        self._totals["resets"] += 1

    def reset(self) -> None:
        """Explicitly start a new episode, including when its clock is equal."""

        self._clear("explicit_reset")
        self._record(used=False, reason="reset", requested=0, unique=0)

    def _record(
        self, *, used: bool, reason: str, requested: int, unique: int,
        hits: int = 0, misses: int = 0, encoded: int = 0,
    ) -> None:
        self._totals["hits"] += hits
        self._totals["misses"] += misses
        self._totals["encoded_frames"] += encoded
        self._metadata = {
            "enabled": self.enabled, "used": used, "reason": reason,
            "requested_frames": requested, "unique_frames": unique,
            "hits": hits, "misses": misses, "encoded_frames": encoded,
            "cache_entries": len(self._frames), "max_frames": self.max_frames,
            "reset_reason": self._pending_reset,
            **{f"total_{key}": value for key, value in self._totals.items()},
        }
        self._pending_reset = None

    def _fallback(self, encoder: Any, images: torch.Tensor, reason: str) -> WorldModelState:
        self._clear(reason)
        output = encoder(images)
        frames = int(images.shape[1]) if images.ndim >= 2 else 0
        self._record(used=False, reason=reason, requested=frames, unique=0, encoded=frames)
        return output

    @staticmethod
    def _encoder_signature(encoder: MultiCameraDinoEncoder, images: torch.Tensor) -> Tuple[Any, ...]:
        # Parameter identity/version also invalidates reuse after an in-place
        # checkpoint load or dtype/device migration, without hashing weights.
        state = tuple(
            (id(value), value.device, value.dtype, None if torch.is_inference(value) else value._version)
            for value in (*encoder.backbone.parameters(), *encoder.backbone.buffers())
        )
        autocast = torch.is_autocast_enabled(images.device.type)
        return (
            id(encoder), id(encoder.backbone), tuple(encoder.cameras),
            encoder.image_size, encoder.patch_size, encoder.dino_dim, encoder.micro_batch_size,
            tuple(images.shape[2:]), images.device, images.dtype, state,
            autocast, torch.get_autocast_dtype(images.device.type) if autocast else None,
        )

    @staticmethod
    def _storage_signature(tokens: torch.Tensor) -> Tuple[Any, ...]:
        return (tokens.device, tokens.dtype, tuple(tokens.shape[2:]))

    def _store(self, timestamp: float, tokens: torch.Tensor) -> None:
        # Clone the individual frame: a surviving view must not retain a full
        # historical batch after the other frames have been evicted.
        self._frames[timestamp] = tokens.detach().clone()
        self._frames.move_to_end(timestamp)
        while len(self._frames) > self.max_frames:
            self._frames.popitem(last=False)

    def encode(
        self, encoder: Any, images: torch.Tensor,
        timestamps: Optional[Sequence[float]] = None,
    ) -> WorldModelState:
        self._totals["calls"] += 1
        if not self.enabled:
            return self._fallback(encoder, images, "disabled")
        if timestamps is None:
            return self._fallback(encoder, images, "timestamps_unavailable")
        if not isinstance(encoder, MultiCameraDinoEncoder):
            return self._fallback(encoder, images, "unsupported_encoder")
        if encoder.training or encoder.backbone.training or any(
            parameter.requires_grad for parameter in encoder.backbone.parameters()
        ):
            return self._fallback(encoder, images, "encoder_not_frozen_eval")
        if images.ndim != 6 or images.shape[0] != 1 or images.shape[1] < 1:
            return self._fallback(encoder, images, "unsupported_batch")
        if len(timestamps) != images.shape[1]:
            return self._fallback(encoder, images, "timestamp_count_mismatch")
        try:
            times = tuple(float(value) for value in timestamps)
        except (TypeError, ValueError, OverflowError):
            return self._fallback(encoder, images, "invalid_timestamps")
        if not all(math.isfinite(value) for value in times):
            return self._fallback(encoder, images, "invalid_timestamps")
        if any(after < before for before, after in zip(times, times[1:])):
            return self._fallback(encoder, images, "out_of_order_timestamps")
        unique = dict.fromkeys(times)
        if len(unique) > self.max_frames:
            return self._fallback(encoder, images, "insufficient_capacity")
        indices = {value: times.index(value) for value in unique}
        # Repeated timestamps are normal initial-history padding. Conflicting
        # images for one timestamp are ambiguous and must bypass the cache.
        for index, value in enumerate(times):
            previous = indices[value]
            if previous != index and not torch.equal(images[:, index], images[:, previous]):
                return self._fallback(encoder, images, "conflicting_duplicate_timestamp")
        signature = self._encoder_signature(encoder, images)
        if self._signature is not None and signature != self._signature:
            self._clear("encoder_or_storage_changed")
        if self._latest is not None and times[-1] < self._latest:
            self._clear("time_reversed")
        self._signature = signature
        hits = sum(value in self._frames for value in times)
        missing = [value for value in unique if value not in self._frames]
        if not self._frames:
            with torch.no_grad():
                output = encoder(images)
            tokens = output.visual_tokens
            if tokens.ndim != 4 or tokens.shape[:2] != images.shape[:2]:
                self._clear("unsupported_state")
                self._record(used=False, reason="unsupported_state", requested=len(times), unique=len(unique), encoded=len(times))
                return output
            self._storage = self._storage_signature(tokens)
            for value, index in indices.items():
                self._store(value, tokens[:, index:index + 1])
            self._latest = times[-1]
            self._record(used=True, reason="bootstrap", requested=len(times), unique=len(unique), misses=len(missing), encoded=len(times))
            return output
        for value in unique:
            if value in self._frames:
                self._frames.move_to_end(value)
        encoded_count = 0
        if missing:
            with torch.no_grad():
                output = encoder(images[:, [indices[value] for value in missing]])
            tokens = output.visual_tokens
            encoded_count = len(missing)
            if (
                tokens.ndim != 4 or tokens.shape[:2] != (1, len(missing))
                or self._storage_signature(tokens) != self._storage
            ):
                self._clear("encoded_storage_changed")
                # Retry the original complete history after discarding every
                # old token; a mixed dtype/device state must never escape.
                with torch.no_grad():
                    output = encoder(images)
                self._record(used=False, reason="encoded_storage_changed", requested=len(times), unique=len(unique), misses=len(missing), encoded=encoded_count + len(times))
                return output
            for index, value in enumerate(missing):
                self._store(value, tokens[:, index:index + 1])
        tokens = torch.cat([self._frames[value] for value in times], dim=1)
        self._latest = times[-1]
        self._record(used=True, reason="cache", requested=len(times), unique=len(unique), hits=hits, misses=len(missing), encoded=encoded_count)
        return WorldModelState(visual_tokens=tokens)


__all__ = ["FrozenDinoContextCache"]
