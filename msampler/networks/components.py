"""
Network Components
===================

Shared building blocks for velocity networks:
- SinusoidalEmbedding: DDPM-style time embedding
- ResBlock: Residual block with FiLM conditioning
"""
import math
import torch
import torch.nn as nn
import numpy as np


class SinusoidalEmbedding(nn.Module):
    """
    Sinusoidal time embedding (DDPM-style).

    Maps scalar time t ∈ [0, 1] to a vector using sin/cos positional encoding.

    Args:
        dim: Output embedding dimension (must be even)
    """

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0, "Embedding dimension must be even"
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: [batch] or [batch, 1] time values in [0, 1]

        Returns:
            emb: [batch, dim] sinusoidal embeddings
        """
        if t.dim() == 2:
            t = t.squeeze(-1)

        device = t.device
        half_dim = self.dim // 2

        # Frequencies: 10000^(-2i/dim) for i in [0, half_dim)
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)

        # Outer product: [batch, half_dim]
        emb = t.unsqueeze(-1) * emb.unsqueeze(0)

        # Concatenate sin and cos: [batch, dim]
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


class ResBlock(nn.Module):
    """
    Residual block with FiLM conditioning.

    Architecture:
        x -> LayerNorm -> Linear -> SiLU
          -> FiLM(time_emb)
          -> LayerNorm -> Linear -> SiLU
          -> + shortcut(x)

    FiLM conditioning:
        h = h * (1 + scale) + shift
        where [scale, shift] = Linear(time_emb)

    Args:
        in_dim: Input dimension
        out_dim: Output dimension
    """

    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()

        self.norm1 = nn.LayerNorm(in_dim)
        self.linear1 = nn.Linear(in_dim, out_dim)

        self.norm2 = nn.LayerNorm(out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)

        # FiLM: time embedding -> (scale, shift)
        self.time_proj = nn.Linear(out_dim, out_dim * 2)

        # Shortcut connection
        self.shortcut = nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch, in_dim] input features
            time_emb: [batch, hidden_dim] time embedding

        Returns:
            out: [batch, out_dim] output features
        """
        # First layer
        h = self.norm1(x)
        h = self.linear1(h)
        h = nn.functional.silu(h)

        # FiLM conditioning
        time_out = self.time_proj(time_emb)
        scale, shift = time_out.chunk(2, dim=-1)
        h = h * (1 + scale) + shift

        # Second layer
        h = self.norm2(h)
        h = self.linear2(h)
        h = nn.functional.silu(h)

        # Residual connection
        return h + self.shortcut(x)
