"""Pooled encoder: the whole input becomes ONE token.

Used by the `temporal` preset, where each state is a single vector. Because the
output has N = 1 token, `keep_idx` (token selection) has no meaning here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from jepa_tools.core.registry import register


@register("encoder", "mlp")
class MLPEncoder(nn.Module):
    """Flatten the input, apply an MLP, return a single token of shape (B, 1, dim).

    Args:
        in_dim: size of the flattened input (e.g. 3*4*4 for a 3x4x4 image).
        dim: output embedding size D.
        hidden: width of the intermediate layers.
        depth: number of Linear layers (>= 1). depth=1 is a single Linear.
    """

    def __init__(self, in_dim: int, dim: int, hidden: int = 256, depth: int = 2):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        # Layer sizes: in_dim -> hidden -> ... -> hidden -> dim  (depth Linear layers).
        sizes = [in_dim] + [hidden] * (depth - 1) + [dim]
        layers: list[nn.Module] = []
        for i in range(depth):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            # No activation after the last layer: the embedding stays unbounded.
            if i < depth - 1:
                layers.append(nn.GELU())
        # Kept public as `net`: the equivalence test of Task 14 copies these weights
        # into the legacy JEPA model.
        self.net = nn.Sequential(*layers)
        self.dim = dim

    def forward(self, x: Tensor, keep_idx: torch.LongTensor | None = None) -> Tensor:
        # keep_idx is part of the Encoder interface but is ignored: there is only
        # one token, nothing to select.
        # (B, ...) -> (B, in_dim) -> (B, dim) -> (B, 1, dim)
        return self.net(x.reshape(x.shape[0], -1)).unsqueeze(1)
