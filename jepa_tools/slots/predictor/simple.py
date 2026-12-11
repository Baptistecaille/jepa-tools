"""Predictors that do not use token positions: identity and per-token MLP."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from jepa_tools.core.registry import register


def _reject_cond(cond: Tensor | None) -> None:
    # `cond` (actions, language...) is reserved in the interface, not implemented yet.
    if cond is not None:
        raise NotImplementedError("cond is reserved for future conditioning and not implemented")


@register("predictor", "identity")
class IdentityPredictor(nn.Module):
    """Returns the context tokens unchanged (LeJEPA: the encoder does the work)."""

    def forward(
        self,
        ctx_tokens: Tensor,
        ctx_idx: torch.LongTensor | None = None,
        tgt_idx: torch.LongTensor | None = None,
        cond: Tensor | None = None,
    ) -> Tensor:
        _reject_cond(cond)
        return ctx_tokens


@register("predictor", "mlp")
class MLPPredictor(nn.Module):
    """Same MLP applied to every token independently: (B, N, D) -> (B, N, D).

    Indices are ignored, so there must be exactly as many target tokens as
    context tokens (always true for pooled models, N = 1).
    """

    def __init__(self, dim: int, hidden: int = 256, depth: int = 2):
        super().__init__()
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        sizes = [dim] + [hidden] * (depth - 1) + [dim]
        layers: list[nn.Module] = []
        for i in range(depth):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < depth - 1:
                layers.append(nn.GELU())
        # Public: the Task 14 equivalence test copies these weights into the legacy model.
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        ctx_tokens: Tensor,
        ctx_idx: torch.LongTensor | None = None,
        tgt_idx: torch.LongTensor | None = None,
        cond: Tensor | None = None,
    ) -> Tensor:
        _reject_cond(cond)
        if tgt_idx is not None and tgt_idx.shape[1] != ctx_tokens.shape[1]:
            raise ValueError(
                f"mlp predictor keeps the token count: got {ctx_tokens.shape[1]} context "
                f"tokens but tgt_idx asks for {tgt_idx.shape[1]}"
            )
        return self.net(ctx_tokens)
