"""Learned camera-wise readout of the complete spatiotemporal WM memory."""

from typing import Tuple

import torch
from torch import nn


class ContextReadoutBlock(nn.Module):
    """Update scene queries by attending to every patch in one camera's history."""

    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.memory_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        normalized_memory = self.memory_norm(memory)
        update, _ = self.attention(
            self.query_norm(queries),
            normalized_memory,
            normalized_memory,
            need_weights=False,
        )
        queries = queries + update
        return queries + self.ffn(self.ffn_norm(queries))


class PlanningContextEncoder(nn.Module):
    """Compress full context with trainable queries, without averaging patches.

    The DINO WM adapter flattens memory in camera, time, row, column order.
    Each camera's queries attend to all of its historical spatial tokens.
    The frame dimension is a maximum: shorter histories use the most recent
    temporal positions, including when the WM rollout has a different length.
    The existing trajectory decoder subsequently fuses the camera readouts.
    """

    def __init__(
        self,
        *,
        dim: int,
        context_shape: Tuple[int, int, int, int],
        queries_per_camera: int = 64,
        depth: int = 2,
        num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if len(context_shape) != 4 or any(value <= 0 for value in context_shape):
            raise ValueError("context_shape must be positive (cameras, frames, rows, columns).")
        if dim <= 0 or num_heads <= 0 or dim % num_heads:
            raise ValueError("Context dimension must be positive and divisible by num_heads.")
        if queries_per_camera <= 0 or depth <= 0:
            raise ValueError("Context query count and depth must be positive.")
        self.dim = int(dim)
        self.context_shape = tuple(int(value) for value in context_shape)
        self.queries_per_camera = int(queries_per_camera)
        cameras, frames, rows, columns = self.context_shape
        self.max_tokens = cameras * frames * rows * columns
        self.queries = nn.Parameter(torch.empty(cameras, queries_per_camera, dim))
        self.camera_embedding = nn.Parameter(torch.empty(cameras, dim))
        self.time_embedding = nn.Parameter(torch.empty(frames, dim))
        self.row_embedding = nn.Parameter(torch.empty(rows, dim))
        self.column_embedding = nn.Parameter(torch.empty(columns, dim))
        self.input_norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList(
            ContextReadoutBlock(dim, num_heads, dropout) for _ in range(depth)
        )
        self.output_norm = nn.LayerNorm(dim)
        for parameter in (
            self.queries, self.camera_embedding, self.time_embedding,
            self.row_embedding, self.column_embedding,
        ):
            nn.init.normal_(parameter, std=0.02)

    def forward(self, visual_tokens: torch.Tensor) -> torch.Tensor:
        cameras, max_frames, rows, columns = self.context_shape
        tokens_per_frame = cameras * rows * columns
        if (
            visual_tokens.ndim != 3
            or visual_tokens.shape[-1] != self.dim
            or not 0 < visual_tokens.shape[1] <= self.max_tokens
            or visual_tokens.shape[1] % tokens_per_frame
        ):
            raise ValueError(
                f"Learned context readout expects full memory [B,{tokens_per_frame}*T,"
                f"{self.dim}] with 1 <= T <= {max_frames} in camera/time/row/column order, "
                f"got {tuple(visual_tokens.shape)}. Do not pool the memory first."
            )
        batch = visual_tokens.shape[0]
        frames = visual_tokens.shape[1] // tokens_per_frame
        memory = self.input_norm(visual_tokens).reshape(
            batch, cameras, frames, rows, columns, self.dim,
        )
        positions = (
            self.camera_embedding[:, None, None, None]
            + self.time_embedding[None, -frames:, None, None]
            + self.row_embedding[None, None, :, None]
            + self.column_embedding[None, None, None, :]
        )
        memory = (memory + positions.to(memory.dtype)[None]).reshape(
            batch * cameras, frames * rows * columns, self.dim,
        )
        queries = self.queries.to(memory.dtype)[None].expand(
            batch, -1, -1, -1,
        ).reshape(batch * cameras, self.queries_per_camera, self.dim)
        for block in self.blocks:
            queries = block(queries, memory)
        return self.output_norm(queries).reshape(
            batch, cameras * self.queries_per_camera, self.dim,
        )
