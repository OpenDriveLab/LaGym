import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.lagym.common.nn import MLP, RMSNorm


@dataclass
class DinoWorldModelConfig:
    """Config for a DINO-feature world model.

    The model predicts future frozen-DINO patch features from a short context of
    past DINO patch features. It intentionally does not include tokenizer,
    trajectory-head, flow, or diffusion logic.
    """

    d_dino: int = 768
    d_model: int = 512
    n_heads: int = 8
    encoder_depth: int = 4
    decoder_depth: int = 4
    action_depth: int = 2
    action_dim: int = 3
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    max_context_frames: int = 16
    max_query_frames: int = 16
    max_patches: int = 1024
    num_state_streams: int = 1
    use_camera_embedding: bool = True
    use_multiview_fusion: bool = True
    use_decoder_action_modulation: bool = True
    use_future_query_spatial_attention: bool = True
    use_spatiotemporal_rope: bool = True
    rope_base: float = 10_000.0
    rope_time_step_seconds: float = 0.5
    patch_grid_shape: Optional[Tuple[int, int]] = None
    patch_grid_aspect_ratio: float = 2.0
    use_context_self_attn: bool = True
    use_action_conditioning: bool = True

    def __post_init__(self) -> None:
        if self.num_state_streams <= 0:
            raise ValueError("num_state_streams must be positive.")
        if self.rope_base <= 0.0:
            raise ValueError("rope_base must be positive.")
        if self.rope_time_step_seconds <= 0.0:
            raise ValueError("rope_time_step_seconds must be positive.")
        if self.patch_grid_aspect_ratio <= 0.0:
            raise ValueError("patch_grid_aspect_ratio must be positive.")
        if self.patch_grid_shape is not None and (
            len(self.patch_grid_shape) != 2
            or any(int(value) <= 0 for value in self.patch_grid_shape)
        ):
            raise ValueError("patch_grid_shape must contain two positive values.")


def _apply_multiaxis_rotary(
    value: torch.Tensor,
    positions: torch.Tensor,
    *,
    base: float,
) -> torch.Tensor:
    """Apply axial RoPE to head-formatted Q or K tensors.

    Args:
        value: attention tensor with shape [B,H,L,D_head].
        positions: shared [L,A] or per-sample [B,L,A] float coordinates.
        base: rotary frequency base.
    """

    if value.ndim != 4:
        raise ValueError(
            f"Expected rotary value [B,H,L,D], got {tuple(value.shape)}."
        )
    if positions.ndim not in (2, 3):
        raise ValueError(
            "Expected rotary positions [L,A] or [B,L,A], got "
            f"{tuple(positions.shape)}."
        )
    batch, _, tokens, head_dim = value.shape
    if positions.shape[-2] != tokens:
        raise ValueError(
            f"Rotary token mismatch: value L={tokens}, "
            f"positions L={positions.shape[-2]}."
        )
    if positions.ndim == 3 and positions.shape[0] != batch:
        raise ValueError(
            f"Rotary batch mismatch: value B={batch}, "
            f"positions B={positions.shape[0]}."
        )

    num_axes = int(positions.shape[-1])
    if num_axes <= 0:
        raise ValueError("Rotary positions must contain at least one axis.")
    pair_count = head_dim // 2
    if pair_count == 0:
        return value

    pairs_per_axis = [pair_count // num_axes] * num_axes
    for axis in range(pair_count % num_axes):
        pairs_per_axis[axis] += 1

    chunks = []
    offset = 0
    for axis, axis_pairs in enumerate(pairs_per_axis):
        axis_dim = 2 * axis_pairs
        if axis_pairs == 0:
            continue
        axis_value = value[..., offset : offset + axis_dim]
        inv_freq = torch.pow(
            torch.tensor(float(base), device=value.device, dtype=torch.float32),
            -torch.arange(axis_pairs, device=value.device, dtype=torch.float32)
            / float(axis_pairs),
        )
        axis_position = positions[..., axis].to(
            device=value.device,
            dtype=torch.float32,
        )
        angles = axis_position[..., None] * inv_freq
        if positions.ndim == 2:
            angles = angles[None, None]
        else:
            angles = angles[:, None]
        cosine = angles.cos().to(dtype=value.dtype)
        sine = angles.sin().to(dtype=value.dtype)
        even = axis_value[..., 0::2]
        odd = axis_value[..., 1::2]
        rotated = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine),
            dim=-1,
        ).flatten(-2)
        chunks.append(rotated)
        offset += axis_dim

    if offset < head_dim:
        chunks.append(value[..., offset:])
    return torch.cat(chunks, dim=-1)


class RotaryMultiheadAttention(nn.MultiheadAttention):
    """Multi-head attention with optional multi-axis RoPE on projected Q/K."""

    def __init__(self, *args, rope_base: float = 10_000.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if not self.batch_first:
            raise ValueError("RotaryMultiheadAttention requires batch_first=True.")
        if not self._qkv_same_embed_dim:
            raise ValueError("Rotary attention requires equal Q/K/V dimensions.")
        self.rope_base = float(rope_base)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        need_weights: bool = True,
        attn_mask: Optional[torch.Tensor] = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
        query_positions: Optional[torch.Tensor] = None,
        key_positions: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError("Rotary attention expects batched [B,L,D] tensors.")
        if key_padding_mask is not None or attn_mask is not None:
            raise NotImplementedError(
                "Rotary attention currently supports causal masking only."
            )
        if self.bias_k is not None or self.bias_v is not None or self.add_zero_attn:
            raise NotImplementedError(
                "Rotary attention does not support bias_k/bias_v or zero attention."
            )
        if (query_positions is None) != (key_positions is None):
            raise ValueError(
                "query_positions and key_positions must be provided together."
            )

        query_weight, key_weight, value_weight = self.in_proj_weight.chunk(3)
        if self.in_proj_bias is None:
            query_bias = key_bias = value_bias = None
        else:
            query_bias, key_bias, value_bias = self.in_proj_bias.chunk(3)
        projected_query = F.linear(query, query_weight, query_bias)
        projected_key = F.linear(key, key_weight, key_bias)
        projected_value = F.linear(value, value_weight, value_bias)

        batch, query_tokens, _ = projected_query.shape
        key_tokens = projected_key.shape[1]
        head_dim = self.embed_dim // self.num_heads
        projected_query = projected_query.view(
            batch,
            query_tokens,
            self.num_heads,
            head_dim,
        ).transpose(1, 2)
        projected_key = projected_key.view(
            batch,
            key_tokens,
            self.num_heads,
            head_dim,
        ).transpose(1, 2)
        projected_value = projected_value.view(
            batch,
            key_tokens,
            self.num_heads,
            head_dim,
        ).transpose(1, 2)

        if query_positions is not None and key_positions is not None:
            if query_positions.shape[-1] != key_positions.shape[-1]:
                raise ValueError(
                    "Rotary Q/K positions must use the same number of axes."
                )
            projected_query = _apply_multiaxis_rotary(
                projected_query,
                query_positions,
                base=self.rope_base,
            )
            projected_key = _apply_multiaxis_rotary(
                projected_key,
                key_positions,
                base=self.rope_base,
            )

        dropout = float(self.dropout) if self.training else 0.0
        if need_weights:
            scores = torch.matmul(
                projected_query,
                projected_key.transpose(-2, -1),
            ) / math.sqrt(float(head_dim))
            if is_causal:
                causal_mask = torch.triu(
                    torch.ones(
                        query_tokens,
                        key_tokens,
                        device=scores.device,
                        dtype=torch.bool,
                    ),
                    diagonal=1,
                )
                scores = scores.masked_fill(causal_mask, float("-inf"))
            weights = F.softmax(scores, dim=-1)
            weights = F.dropout(weights, p=dropout, training=self.training)
            attended = torch.matmul(weights, projected_value)
        else:
            attended = F.scaled_dot_product_attention(
                projected_query,
                projected_key,
                projected_value,
                dropout_p=dropout,
                is_causal=is_causal,
            )
            weights = None

        attended = attended.transpose(1, 2).reshape(
            batch,
            query_tokens,
            self.embed_dim,
        )
        output = self.out_proj(attended)
        if weights is not None and average_attn_weights:
            weights = weights.mean(dim=1)
        return output, weights


class CrossAttentionBlock(nn.Module):
    """Pre-norm cross-attention + FFN block with optional conditioning."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        condition_dim: Optional[int] = None,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.condition_dim = (
            int(condition_dim) if condition_dim is not None else None
        )
        self.query_norm = RMSNorm(d_model)
        self.memory_norm = RMSNorm(d_model)
        self.attn = RotaryMultiheadAttention(
            embed_dim=d_model,
            num_heads=int(n_heads),
            dropout=float(dropout),
            batch_first=True,
            rope_base=float(rope_base),
        )
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = MLP(d_model, mlp_ratio=float(mlp_ratio), dropout=float(dropout))
        self.condition_modulation = (
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.condition_dim, 6 * d_model),
            )
            if condition_dim is not None
            else None
        )
        if self.condition_modulation is not None:
            modulation_output = self.condition_modulation[-1]
            if not isinstance(modulation_output, nn.Linear):
                raise TypeError("Expected action modulation output to be linear.")
            nn.init.zeros_(modulation_output.weight)
            nn.init.zeros_(modulation_output.bias)

    def forward(
        self,
        query: torch.Tensor,
        memory: torch.Tensor,
        *,
        condition: Optional[torch.Tensor] = None,
        query_positions: Optional[torch.Tensor] = None,
        memory_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.condition_modulation is None:
            if condition is not None:
                raise ValueError(
                    "condition was provided to an unconditioned cross-attention block."
                )
            shift_attn = scale_attn = gate_attn = None
            shift_ffn = scale_ffn = gate_ffn = None
        else:
            if condition is None:
                raise ValueError(
                    "condition is required for a conditioned cross-attention block."
                )
            if condition.shape[:-1] != query.shape[:-1]:
                raise ValueError(
                    "Condition/query token shape mismatch: "
                    f"condition={tuple(condition.shape)}, query={tuple(query.shape)}."
                )
            if condition.shape[-1] != self.condition_dim:
                raise ValueError(
                    f"Expected condition dim={self.condition_dim}, got "
                    f"{condition.shape[-1]}."
                )
            modulation = self.condition_modulation(condition)
            (
                shift_attn,
                scale_attn,
                gate_attn,
                shift_ffn,
                scale_ffn,
                gate_ffn,
            ) = modulation.chunk(6, dim=-1)

        q = self._modulate(self.query_norm(query), shift_attn, scale_attn)
        kv = self.memory_norm(memory)
        attn_out, _ = self.attn(
            q,
            kv,
            kv,
            need_weights=False,
            query_positions=query_positions,
            key_positions=memory_positions,
        )
        query = query + self._gate(attn_out, gate_attn)
        ffn_input = self._modulate(self.ffn_norm(query), shift_ffn, scale_ffn)
        query = query + self._gate(self.ffn(ffn_input), gate_ffn)
        return query

    @staticmethod
    def _modulate(
        value: torch.Tensor,
        shift: Optional[torch.Tensor],
        scale: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if shift is None or scale is None:
            return value
        return value * (1.0 + scale) + shift

    @staticmethod
    def _gate(
        value: torch.Tensor,
        gate: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if gate is None:
            return value
        return value * (1.0 + gate)


class SpatialSelfAttentionBlock(nn.Module):
    """Action-conditioned self-attention with an identity-initialized branch."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        condition_dim: Optional[int] = None,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.condition_dim = (
            int(condition_dim) if condition_dim is not None else None
        )
        self.norm = RMSNorm(d_model)
        self.attn = RotaryMultiheadAttention(
            embed_dim=d_model,
            num_heads=int(n_heads),
            dropout=float(dropout),
            batch_first=True,
            rope_base=float(rope_base),
        )
        self.residual_gate = nn.Parameter(torch.zeros(d_model))
        self.condition_modulation = (
            nn.Sequential(
                nn.SiLU(),
                nn.Linear(self.condition_dim, 3 * d_model),
            )
            if condition_dim is not None
            else None
        )
        if self.condition_modulation is not None:
            modulation_output = self.condition_modulation[-1]
            if not isinstance(modulation_output, nn.Linear):
                raise TypeError("Expected spatial modulation output to be linear.")
            nn.init.zeros_(modulation_output.weight)
            nn.init.zeros_(modulation_output.bias)

    def forward(
        self,
        query: torch.Tensor,
        *,
        condition: Optional[torch.Tensor] = None,
        rotary_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.condition_modulation is None:
            if condition is not None:
                raise ValueError(
                    "condition was provided to an unconditioned spatial block."
                )
            shift = scale = action_gate = None
        else:
            if condition is None:
                raise ValueError(
                    "condition is required for a conditioned spatial block."
                )
            if condition.shape[:-1] != query.shape[:-1]:
                raise ValueError(
                    "Spatial condition/query token shape mismatch: "
                    f"condition={tuple(condition.shape)}, "
                    f"query={tuple(query.shape)}."
                )
            if condition.shape[-1] != self.condition_dim:
                raise ValueError(
                    f"Expected spatial condition dim={self.condition_dim}, got "
                    f"{condition.shape[-1]}."
                )
            shift, scale, action_gate = self.condition_modulation(
                condition
            ).chunk(3, dim=-1)

        normalized = self.norm(query)
        if shift is not None and scale is not None:
            normalized = normalized * (1.0 + scale) + shift
        attended, _ = self.attn(
            normalized,
            normalized,
            normalized,
            need_weights=False,
            query_positions=rotary_positions,
            key_positions=rotary_positions,
        )
        gate = self.residual_gate.view(1, 1, -1)
        if action_gate is not None:
            gate = gate + action_gate
        return query + gate * attended


class SelfAttentionBlock(nn.Module):
    """Pre-norm self-attention + FFN block for context feature encoding."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        causal: bool = False,
        rope_base: float = 10_000.0,
    ) -> None:
        super().__init__()
        self.causal = bool(causal)
        self.norm = RMSNorm(d_model)
        self.attn = RotaryMultiheadAttention(
            embed_dim=d_model,
            num_heads=int(n_heads),
            dropout=float(dropout),
            batch_first=True,
            rope_base=float(rope_base),
        )
        self.ffn_norm = RMSNorm(d_model)
        self.ffn = MLP(d_model, mlp_ratio=float(mlp_ratio), dropout=float(dropout))

    def forward(
        self,
        x: torch.Tensor,
        *,
        rotary_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x_norm = self.norm(x)
        attn_out, _ = self.attn(
            x_norm,
            x_norm,
            x_norm,
            need_weights=False,
            is_causal=self.causal,
            query_positions=rotary_positions,
            key_positions=rotary_positions,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x


class DinoFeatureWorldModel(nn.Module):
    """Future DINO patch-feature predictor.

    Inputs:
        context_features: [B_stream, T_ctx, N, D_dino]
        future_actions: [B_stream, T_query, A]
        camera_indices: [B_stream], required for camera-ID conditioning

    Outputs:
        pred_features: [B_stream, T_query, N, D_dino]

    Future actions are encoded causally, so each future query can condition on
    the action prefix up to that target time. Multi-camera batches use
    scene-major, camera-minor stream order. Stream-local spatiotemporal
    attention alternates with same-time global attention across all cameras.
    """

    def __init__(self, config: DinoWorldModelConfig) -> None:
        super().__init__()
        self.config = config
        self.d_dino = int(config.d_dino)
        self.d_model = int(config.d_model)
        self.max_context_frames = int(config.max_context_frames)
        self.max_query_frames = int(config.max_query_frames)
        self.max_patches = int(config.max_patches)
        self.num_state_streams = int(config.num_state_streams)
        self.use_camera_embedding = bool(config.use_camera_embedding)
        self.use_multiview_fusion = bool(config.use_multiview_fusion)
        self.use_action_conditioning = bool(config.use_action_conditioning)
        self.use_decoder_action_modulation = bool(
            config.use_decoder_action_modulation
            and self.use_action_conditioning
        )
        self.use_future_query_spatial_attention = bool(
            config.use_future_query_spatial_attention
        )
        self.use_spatiotemporal_rope = bool(config.use_spatiotemporal_rope)
        self.rope_time_step_seconds = float(config.rope_time_step_seconds)
        self.patch_grid_shape = (
            tuple(int(value) for value in config.patch_grid_shape)
            if config.patch_grid_shape is not None
            else None
        )
        self.patch_grid_aspect_ratio = float(config.patch_grid_aspect_ratio)

        self.feature_proj = nn.Linear(self.d_dino, self.d_model)
        self.output_norm = RMSNorm(self.d_model)
        self.output_proj = nn.Linear(self.d_model, self.d_dino)

        self.context_time_embed = nn.Parameter(
            torch.empty(self.max_context_frames, self.d_model)
        )
        self.query_time_embed = nn.Parameter(
            torch.empty(self.max_query_frames, self.d_model)
        )
        self.patch_embed = nn.Parameter(torch.empty(self.max_patches, self.d_model))
        self.query_base = nn.Parameter(torch.empty(1, self.d_model))
        self.camera_embed = (
            nn.Embedding(self.num_state_streams, self.d_model)
            if self.use_camera_embedding
            else None
        )

        if self.use_action_conditioning:
            self.action_proj = nn.Sequential(
                nn.Linear(int(config.action_dim), self.d_model),
                nn.SiLU(),
                nn.Linear(self.d_model, self.d_model),
            )
            self.action_encoder = nn.ModuleList(
                [
                    SelfAttentionBlock(
                        self.d_model,
                        int(config.n_heads),
                        mlp_ratio=float(config.mlp_ratio),
                        dropout=float(config.dropout),
                        causal=True,
                        rope_base=float(config.rope_base),
                    )
                    for _ in range(int(config.action_depth))
                ]
            )
        else:
            self.action_proj = None
            self.action_encoder = nn.ModuleList()

        if bool(config.use_context_self_attn):
            self.encoder = nn.ModuleList(
                [
                    SelfAttentionBlock(
                        self.d_model,
                        int(config.n_heads),
                        mlp_ratio=float(config.mlp_ratio),
                        dropout=float(config.dropout),
                        rope_base=float(config.rope_base),
                    )
                    for _ in range(int(config.encoder_depth))
                ]
            )
        else:
            self.encoder = nn.ModuleList()

        self.multiview_encoder = nn.ModuleList(
            [
                SelfAttentionBlock(
                    self.d_model,
                    int(config.n_heads),
                    mlp_ratio=float(config.mlp_ratio),
                    dropout=float(config.dropout),
                    rope_base=float(config.rope_base),
                )
                for _ in range(int(config.encoder_depth))
            ]
            if self.use_multiview_fusion and self.num_state_streams > 1
            else []
        )

        self.decoder = nn.ModuleList(
            [
                CrossAttentionBlock(
                    self.d_model,
                    int(config.n_heads),
                    mlp_ratio=float(config.mlp_ratio),
                    dropout=float(config.dropout),
                    condition_dim=(
                        self.d_model
                        if self.use_decoder_action_modulation
                        else None
                    ),
                    rope_base=float(config.rope_base),
                )
                for _ in range(int(config.decoder_depth))
            ]
        )
        self.future_query_spatial_decoder = nn.ModuleList(
            [
                SpatialSelfAttentionBlock(
                    self.d_model,
                    int(config.n_heads),
                    dropout=float(config.dropout),
                    condition_dim=(
                        self.d_model
                        if self.use_decoder_action_modulation
                        else None
                    ),
                    rope_base=float(config.rope_base),
                )
                for _ in range(int(config.decoder_depth))
            ]
            if self.use_future_query_spatial_attention
            else []
        )

        nn.init.normal_(self.context_time_embed, std=0.02)
        nn.init.normal_(self.query_time_embed, std=0.02)
        nn.init.normal_(self.patch_embed, std=0.02)
        nn.init.normal_(self.query_base, std=0.02)
        if self.camera_embed is not None:
            # Preserve the behavior of checkpoints trained before camera
            # conditioning; rows separate as soon as gradients are applied.
            nn.init.zeros_(self.camera_embed.weight)
        for block in self.multiview_encoder:
            # A newly added fusion stack is initially an identity residual, so
            # older checkpoints retain their predictions when loaded with
            # strict=False. Cross-view gradients start updating the output
            # projections on the first optimization step.
            nn.init.zeros_(block.attn.out_proj.weight)
            if block.attn.out_proj.bias is not None:
                nn.init.zeros_(block.attn.out_proj.bias)
            final_ffn = block.ffn.net[-2]
            if not isinstance(final_ffn, nn.Linear):
                raise TypeError("Expected the MLP output projection to be linear.")
            nn.init.zeros_(final_ffn.weight)
            if final_ffn.bias is not None:
                nn.init.zeros_(final_ffn.bias)

    def forward(
        self,
        context_features: torch.Tensor,
        *,
        num_future_frames: int,
        future_actions: Optional[torch.Tensor] = None,
        query_frame_indices: Optional[torch.Tensor] = None,
        camera_indices: Optional[torch.Tensor] = None,
        context_time_positions: Optional[torch.Tensor] = None,
        query_time_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if context_features.ndim != 4:
            raise ValueError(
                "Expected context_features with shape [B, T_ctx, N, D_dino], "
                f"got {tuple(context_features.shape)}."
            )

        B, T_ctx, N, D = context_features.shape
        if D != self.d_dino:
            raise ValueError(f"Expected D_dino={self.d_dino}, got {D}.")
        if T_ctx > self.max_context_frames:
            raise ValueError(f"T_ctx={T_ctx} exceeds max_context_frames={self.max_context_frames}.")
        if N > self.max_patches:
            raise ValueError(f"N={N} exceeds max_patches={self.max_patches}.")

        T_q = int(num_future_frames)
        if T_q <= 0:
            raise ValueError("num_future_frames must be positive.")
        if T_q > self.max_query_frames:
            raise ValueError(f"T_q={T_q} exceeds max_query_frames={self.max_query_frames}.")

        query_frame_indices = self._resolve_query_frame_indices(
            num_query_frames=T_q,
            device=context_features.device,
            query_frame_indices=query_frame_indices,
        )
        camera_indices = self._resolve_camera_indices(
            batch_size=B,
            device=context_features.device,
            camera_indices=camera_indices,
        )
        context_time_positions = self._resolve_context_time_positions(
            batch_size=B,
            context_frames=T_ctx,
            device=context_features.device,
            context_time_positions=context_time_positions,
        )
        query_time_positions = self._resolve_query_time_positions(
            batch_size=B,
            query_frame_indices=query_frame_indices,
            device=context_features.device,
            query_time_positions=query_time_positions,
        )
        patch_positions = (
            self._make_patch_positions(
                num_patches=N,
                device=context_features.device,
            )
            if self.use_spatiotemporal_rope
            else None
        )
        memory_positions = (
            self._make_spatiotemporal_positions(
                time_positions=context_time_positions,
                patch_positions=patch_positions,
            )
            if self.use_spatiotemporal_rope
            else None
        )
        query_positions = (
            self._make_spatiotemporal_positions(
                time_positions=query_time_positions,
                patch_positions=patch_positions,
            )
            if self.use_spatiotemporal_rope
            else None
        )

        memory = self._encode_context(
            context_features,
            camera_indices=camera_indices,
            context_time_positions=context_time_positions,
        )
        action_context = self._encode_future_actions(
            future_actions=future_actions,
            query_frame_indices=query_frame_indices,
            query_time_positions=query_time_positions,
            dtype=memory.dtype,
        )
        query = self._make_future_queries(
            batch_size=B,
            num_query_frames=T_q,
            num_patches=N,
            device=context_features.device,
            dtype=memory.dtype,
            query_frame_indices=query_frame_indices,
            action_context=action_context,
            camera_indices=camera_indices,
        )
        decoder_condition = self._make_decoder_condition(
            action_context=action_context,
            num_patches=N,
        )

        for layer_index, block in enumerate(self.decoder):
            if self.future_query_spatial_decoder:
                query = self._apply_future_query_spatial_attention(
                    query,
                    condition=decoder_condition,
                    block=self.future_query_spatial_decoder[layer_index],
                    batch_size=B,
                    num_query_frames=T_q,
                    num_patches=N,
                    patch_positions=patch_positions,
                )
            query = block(
                query,
                memory,
                condition=decoder_condition,
                query_positions=query_positions,
                memory_positions=memory_positions,
            )

        pred = self.output_proj(self.output_norm(query))
        return pred.view(B, T_q, N, self.d_dino)

    def predict_next(
        self,
        context_features: torch.Tensor,
        next_action: torch.Tensor,
        *,
        camera_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict the next DINO feature frame.

        Training for the Epona-like setting should use this method:
            context 4 frames + GT next action -> next feature frame.

        Args:
            context_features: [B, T_ctx, N, D_dino]
            next_action: [B, A] or [B, 1, A]
            camera_indices: camera identity for each flattened stream

        Returns:
            next_features: [B, N, D_dino]
        """
        if next_action.ndim == 2:
            next_action = next_action[:, None]
        if next_action.ndim != 3 or next_action.shape[1] != 1:
            raise ValueError(
                "Expected next_action with shape [B, A] or [B, 1, A], "
                f"got {tuple(next_action.shape)}."
            )

        query_idx = torch.zeros(1, device=context_features.device, dtype=torch.long)
        pred = self(
            context_features,
            num_future_frames=1,
            future_actions=next_action,
            query_frame_indices=query_idx,
            camera_indices=camera_indices,
        )
        return pred[:, 0]

    def rollout(
        self,
        context_features: torch.Tensor,
        future_actions: torch.Tensor,
        *,
        context_window: Optional[int] = None,
        detach_between_steps: bool = False,
        camera_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Autoregressively rollout future DINO feature frames.

        This is the intended NAVSIM-side usage:
            context 4 frames + planned/GT actions -> rollout 4 feature frames.

        Args:
            context_features: [B, T_ctx, N, D_dino]
            future_actions: [B, T_rollout, A]
            context_window: number of frames kept as recurrent context.
            detach_between_steps: optionally stop gradients through generated context.
            camera_indices: camera identity retained across rollout steps.

        Returns:
            rollout_features: [B, T_rollout, N, D_dino]
        """
        if future_actions.ndim != 3:
            raise ValueError(
                "Expected future_actions with shape [B, T_rollout, A], "
                f"got {tuple(future_actions.shape)}."
            )
        if future_actions.shape[0] != context_features.shape[0]:
            raise ValueError(
                f"Batch mismatch: context B={context_features.shape[0]}, "
                f"actions B={future_actions.shape[0]}."
            )

        window = int(context_window or context_features.shape[1])
        if window <= 0:
            raise ValueError("context_window must be positive.")

        context = context_features
        generated = []
        for step in range(future_actions.shape[1]):
            next_feature = self.predict_next(
                context,
                future_actions[:, step:step + 1],
                camera_indices=camera_indices,
            )
            generated.append(next_feature)
            append_feature = next_feature.detach() if detach_between_steps else next_feature
            context = torch.cat([context, append_feature[:, None]], dim=1)[:, -window:]

        return torch.stack(generated, dim=1)

    def _encode_context(
        self,
        context_features: torch.Tensor,
        *,
        camera_indices: Optional[torch.Tensor] = None,
        context_time_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, N, _ = context_features.shape
        camera_indices = self._resolve_camera_indices(
            batch_size=B,
            device=context_features.device,
            camera_indices=camera_indices,
        )
        context_time_positions = self._resolve_context_time_positions(
            batch_size=B,
            context_frames=T,
            device=context_features.device,
            context_time_positions=context_time_positions,
        )
        patch_positions = (
            self._make_patch_positions(
                num_patches=N,
                device=context_features.device,
            )
            if self.use_spatiotemporal_rope
            else None
        )
        context_positions = (
            self._make_spatiotemporal_positions(
                time_positions=context_time_positions,
                patch_positions=patch_positions,
            )
            if self.use_spatiotemporal_rope
            else None
        )
        x = self.feature_proj(context_features)
        x = x + self.context_time_embed[:T].view(1, T, 1, self.d_model)
        x = x + self.patch_embed[:N].view(1, 1, N, self.d_model)
        if self.camera_embed is not None:
            camera = self.camera_embed(camera_indices).to(dtype=x.dtype)
            x = x + camera.view(B, 1, 1, self.d_model)
        x = x.reshape(B, T * N, self.d_model)

        if self.multiview_encoder:
            self._validate_multiview_batch(
                stream_batch_size=B,
                camera_indices=camera_indices,
            )
            for layer_index, multiview_block in enumerate(
                self.multiview_encoder
            ):
                if layer_index < len(self.encoder):
                    x = self.encoder[layer_index](
                        x,
                        rotary_positions=context_positions,
                    )
                x = self._apply_multiview_attention(
                    x,
                    block=multiview_block,
                    context_frames=T,
                    num_patches=N,
                    patch_positions=patch_positions,
                )
        else:
            for block in self.encoder:
                x = block(x, rotary_positions=context_positions)

        return x

    def _apply_multiview_attention(
        self,
        x: torch.Tensor,
        *,
        block: SelfAttentionBlock,
        context_frames: int,
        num_patches: int,
        patch_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Fuse synchronized camera patches while preserving stream order."""

        stream_batch_size = x.shape[0]
        scene_batch_size = stream_batch_size // self.num_state_streams
        grouped = x.reshape(
            scene_batch_size,
            self.num_state_streams,
            context_frames,
            num_patches,
            self.d_model,
        )
        same_time_views = grouped.permute(0, 2, 1, 3, 4).reshape(
            scene_batch_size * context_frames,
            self.num_state_streams * num_patches,
            self.d_model,
        )
        multiview_positions = (
            patch_positions.repeat(self.num_state_streams, 1)
            if patch_positions is not None
            else None
        )
        same_time_views = block(
            same_time_views,
            rotary_positions=multiview_positions,
        )
        return same_time_views.reshape(
            scene_batch_size,
            context_frames,
            self.num_state_streams,
            num_patches,
            self.d_model,
        ).permute(0, 2, 1, 3, 4).reshape(
            stream_batch_size,
            context_frames * num_patches,
            self.d_model,
        )

    def _validate_multiview_batch(
        self,
        *,
        stream_batch_size: int,
        camera_indices: Optional[torch.Tensor],
    ) -> None:
        if stream_batch_size % self.num_state_streams:
            raise ValueError(
                "Multi-view fusion requires complete camera groups: "
                f"stream batch {stream_batch_size} is not divisible by "
                f"num_state_streams={self.num_state_streams}."
            )
        if camera_indices is None:
            return
        grouped_indices = camera_indices.reshape(-1, self.num_state_streams)
        expected = torch.arange(
            self.num_state_streams,
            device=camera_indices.device,
            dtype=camera_indices.dtype,
        ).expand_as(grouped_indices)
        if not torch.equal(grouped_indices.sort(dim=1).values, expected):
            raise ValueError(
                "Multi-view fusion requires each contiguous stream group to "
                "contain every camera index exactly once."
            )

    def _encode_future_actions(
        self,
        *,
        future_actions: Optional[torch.Tensor],
        query_frame_indices: torch.Tensor,
        query_time_positions: Optional[torch.Tensor] = None,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if not self.use_action_conditioning:
            return None
        if future_actions is None:
            raise ValueError("future_actions is required when use_action_conditioning=True.")
        if future_actions.ndim != 3:
            raise ValueError(
                "Expected future_actions with shape [B, T_query, A], "
                f"got {tuple(future_actions.shape)}."
            )
        if future_actions.shape[1] != query_frame_indices.shape[0]:
            raise ValueError(
                f"Expected future_actions T={query_frame_indices.shape[0]}, "
                f"got {future_actions.shape[1]}."
            )

        x = self.action_proj(future_actions.to(dtype=dtype))
        time = self.query_time_embed[query_frame_indices].to(device=x.device, dtype=x.dtype)
        x = x + time.view(1, query_frame_indices.shape[0], self.d_model)

        action_positions = (
            query_time_positions[..., None]
            if self.use_spatiotemporal_rope
            else None
        )
        for block in self.action_encoder:
            x = block(x, rotary_positions=action_positions)

        return x

    def _make_future_queries(
        self,
        *,
        batch_size: int,
        num_query_frames: int,
        num_patches: int,
        device: torch.device,
        dtype: torch.dtype,
        query_frame_indices: Optional[torch.Tensor],
        action_context: Optional[torch.Tensor],
        camera_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        query_time = self.query_time_embed[query_frame_indices].to(device=device, dtype=dtype)
        patch = self.patch_embed[:num_patches].to(device=device, dtype=dtype)
        base = self.query_base.to(device=device, dtype=dtype)

        query = (
            base.view(1, 1, 1, self.d_model)
            + query_time.view(1, num_query_frames, 1, self.d_model)
            + patch.view(1, 1, num_patches, self.d_model)
        ).expand(batch_size, -1, -1, -1)
        if self.camera_embed is not None:
            camera = self.camera_embed(camera_indices).to(dtype=dtype)
            query = query + camera.view(batch_size, 1, 1, self.d_model)
        if action_context is not None:
            if action_context.shape != (batch_size, num_query_frames, self.d_model):
                raise ValueError(
                    "Expected action_context with shape "
                    f"{(batch_size, num_query_frames, self.d_model)}, "
                    f"got {tuple(action_context.shape)}."
                )
            query = query + action_context.view(batch_size, num_query_frames, 1, self.d_model)

        return query.reshape(
            batch_size,
            num_query_frames * num_patches,
            self.d_model,
        )

    def _make_decoder_condition(
        self,
        *,
        action_context: Optional[torch.Tensor],
        num_patches: int,
    ) -> Optional[torch.Tensor]:
        """Align one causal action embedding with every future patch query."""

        if not self.use_decoder_action_modulation:
            return None
        if action_context is None:
            raise ValueError(
                "Decoder action modulation requires encoded future actions."
            )
        if action_context.ndim != 3 or action_context.shape[-1] != self.d_model:
            raise ValueError(
                "Expected action_context [B,T_query,D_model], got "
                f"{tuple(action_context.shape)}."
            )
        return action_context[:, :, None, :].expand(
            -1,
            -1,
            num_patches,
            -1,
        ).reshape(
            action_context.shape[0],
            action_context.shape[1] * num_patches,
            self.d_model,
        )

    def _apply_future_query_spatial_attention(
        self,
        query: torch.Tensor,
        *,
        condition: Optional[torch.Tensor],
        block: SpatialSelfAttentionBlock,
        batch_size: int,
        num_query_frames: int,
        num_patches: int,
        patch_positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply query self-attention independently within each future frame."""

        expected_shape = (
            batch_size,
            num_query_frames * num_patches,
            self.d_model,
        )
        if tuple(query.shape) != expected_shape:
            raise ValueError(
                f"Expected flattened future query {expected_shape}, got "
                f"{tuple(query.shape)}."
            )
        spatial_query = query.reshape(
            batch_size * num_query_frames,
            num_patches,
            self.d_model,
        )
        spatial_condition = None
        if condition is not None:
            if tuple(condition.shape) != expected_shape:
                raise ValueError(
                    f"Expected decoder condition {expected_shape}, got "
                    f"{tuple(condition.shape)}."
                )
            spatial_condition = condition.reshape(
                batch_size * num_query_frames,
                num_patches,
                self.d_model,
            )
        spatial_query = block(
            spatial_query,
            condition=spatial_condition,
            rotary_positions=patch_positions,
        )
        return spatial_query.reshape(expected_shape)

    def _make_patch_positions(
        self,
        *,
        num_patches: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Return row/column coordinates in DINO's row-major token order."""

        height, width = self._infer_patch_grid_shape(num_patches)
        rows, columns = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32),
            torch.arange(width, device=device, dtype=torch.float32),
            indexing="ij",
        )
        return torch.stack((rows, columns), dim=-1).reshape(num_patches, 2)

    def _infer_patch_grid_shape(self, num_patches: int) -> Tuple[int, int]:
        if num_patches <= 0:
            raise ValueError("num_patches must be positive.")
        if self.patch_grid_shape is not None:
            height, width = self.patch_grid_shape
            if height * width != num_patches:
                raise ValueError(
                    f"Configured patch_grid_shape={self.patch_grid_shape} "
                    f"contains {height * width} patches, got {num_patches}."
                )
            return height, width

        candidates = []
        for height in range(1, int(math.sqrt(num_patches)) + 1):
            if num_patches % height:
                continue
            width = num_patches // height
            candidates.extend(((height, width), (width, height)))
        target_ratio = self.patch_grid_aspect_ratio
        return min(
            candidates,
            key=lambda shape: abs(
                math.log((float(shape[1]) / float(shape[0])) / target_ratio)
            ),
        )

    @staticmethod
    def _make_spatiotemporal_positions(
        *,
        time_positions: torch.Tensor,
        patch_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Combine continuous time with row/column patch coordinates."""

        if time_positions.ndim not in (1, 2):
            raise ValueError(
                "Expected time positions [T] or [B,T], got "
                f"{tuple(time_positions.shape)}."
            )
        if patch_positions.ndim != 2 or patch_positions.shape[-1] != 2:
            raise ValueError(
                "Expected patch positions [N,2], got "
                f"{tuple(patch_positions.shape)}."
            )
        frames = time_positions.shape[-1]
        patches = patch_positions.shape[0]
        if time_positions.ndim == 1:
            time = time_positions[:, None, None].expand(frames, patches, 1)
            patch = patch_positions[None].expand(frames, patches, 2)
            return torch.cat((time, patch), dim=-1).reshape(frames * patches, 3)

        batch = time_positions.shape[0]
        time = time_positions[:, :, None, None].expand(
            batch,
            frames,
            patches,
            1,
        )
        patch = patch_positions[None, None].expand(
            batch,
            frames,
            patches,
            2,
        )
        return torch.cat((time, patch), dim=-1).reshape(
            batch,
            frames * patches,
            3,
        )

    def _resolve_context_time_positions(
        self,
        *,
        batch_size: int,
        context_frames: int,
        device: torch.device,
        context_time_positions: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if context_time_positions is None:
            return (
                torch.arange(
                    1 - context_frames,
                    1,
                    device=device,
                    dtype=torch.float32,
                )
                * self.rope_time_step_seconds
            )
        return self._validate_time_positions(
            context_time_positions,
            batch_size=batch_size,
            frames=context_frames,
            device=device,
            name="context_time_positions",
        )

    def _resolve_query_time_positions(
        self,
        *,
        batch_size: int,
        query_frame_indices: torch.Tensor,
        device: torch.device,
        query_time_positions: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if query_time_positions is None:
            return (
                query_frame_indices.to(device=device, dtype=torch.float32) + 1.0
            ) * self.rope_time_step_seconds
        return self._validate_time_positions(
            query_time_positions,
            batch_size=batch_size,
            frames=int(query_frame_indices.shape[0]),
            device=device,
            name="query_time_positions",
        )

    @staticmethod
    def _validate_time_positions(
        value: torch.Tensor,
        *,
        batch_size: int,
        frames: int,
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        value = value.to(device=device, dtype=torch.float32)
        valid_shapes = ((frames,), (batch_size, frames))
        if tuple(value.shape) not in valid_shapes:
            raise ValueError(
                f"Expected {name} {(frames,)} or {(batch_size, frames)}, "
                f"got {tuple(value.shape)}."
            )
        if not torch.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values.")
        return value

    def _resolve_camera_indices(
        self,
        *,
        batch_size: int,
        device: torch.device,
        camera_indices: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if self.camera_embed is None:
            return None
        if camera_indices is None:
            if self.num_state_streams != 1:
                raise ValueError(
                    "camera_indices is required when camera embedding is "
                    f"enabled for {self.num_state_streams} state streams."
                )
            return torch.zeros(batch_size, device=device, dtype=torch.long)

        camera_indices = camera_indices.to(device=device, dtype=torch.long)
        if tuple(camera_indices.shape) != (batch_size,):
            raise ValueError(
                f"Expected camera_indices {(batch_size,)}, got "
                f"{tuple(camera_indices.shape)}."
            )
        if camera_indices.numel() > 0 and (
            int(camera_indices.min().item()) < 0
            or int(camera_indices.max().item()) >= self.num_state_streams
        ):
            raise ValueError(
                "camera_indices must be in [0, "
                f"{self.num_state_streams - 1}]."
            )
        return camera_indices

    def _resolve_query_frame_indices(
        self,
        *,
        num_query_frames: int,
        device: torch.device,
        query_frame_indices: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if query_frame_indices is None:
            query_frame_indices = torch.arange(num_query_frames, device=device)
        else:
            query_frame_indices = query_frame_indices.to(device=device, dtype=torch.long)

        if query_frame_indices.ndim != 1:
            raise ValueError(
                "Expected query_frame_indices with shape [T_query], "
                f"got {tuple(query_frame_indices.shape)}."
            )
        if query_frame_indices.shape[0] != num_query_frames:
            raise ValueError(
                f"Expected {num_query_frames} query frame indices, "
                f"got {query_frame_indices.shape[0]}."
            )
        if int(query_frame_indices.max().item()) >= self.max_query_frames:
            raise ValueError("query_frame_indices exceed max_query_frames.")
        if int(query_frame_indices.min().item()) < 0:
            raise ValueError("query_frame_indices must be non-negative.")
        return query_frame_indices
