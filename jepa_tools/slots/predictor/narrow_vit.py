"""I-JEPA style predictor: a narrow Transformer that fills in masked positions."""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from jepa_tools.core.registry import register


def _take_positions(pos: Tensor, idx: torch.LongTensor) -> Tensor:
    """pos: (1, num_tokens, dim), idx: (B, n) -> (B, n, dim)."""
    batch, _ = idx.shape
    return pos.expand(batch, -1, -1).gather(1, idx.unsqueeze(-1).expand(-1, -1, pos.shape[-1]))


@register("predictor", "narrow_vit")
class NarrowViTPredictor(nn.Module):
    """Predict target tokens from context tokens, given where the targets are.

    The context tokens (with their positions) and one learned mask token per
    target position (carrying that position) go through a Transformer that is
    narrower than the encoder (`dim` < `in_dim`). Only the target outputs are
    kept and projected back to the encoder width.

    Args:
        in_dim: encoder token size (input and output size of the predictor).
        dim: internal width of the predictor; must be divisible by `heads`.
        depth: number of Transformer blocks.
        num_tokens: size of the FULL token grid (positions are indices into it).
        heads: attention heads.
        dropout: dropout inside the blocks (0 as in I-JEPA).
    """

    def __init__(self, in_dim: int, dim: int, depth: int, num_tokens: int, heads: int = 6, dropout: float = 0.0):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.in_proj = nn.Linear(in_dim, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            activation="gelu",
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, in_dim)

    def forward(
        self,
        ctx_tokens: Tensor,
        ctx_idx: torch.LongTensor | None = None,
        tgt_idx: torch.LongTensor | None = None,
        cond: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            ctx_tokens: (B, Nc, in_dim) encoder outputs for the visible tokens.
            ctx_idx: (B, Nc) their positions in the full grid.
            tgt_idx: (B, Nt) positions to predict.
        Returns:
            (B, Nt, in_dim)
        """
        if cond is not None:
            raise NotImplementedError("cond is reserved for future conditioning and not implemented")
        if ctx_idx is None:
            raise ValueError("narrow_vit needs ctx_idx (positions of the context tokens)")
        if tgt_idx is None:
            raise ValueError("narrow_vit needs tgt_idx (positions to predict)")
        n_tgt = tgt_idx.shape[1]
        ctx = self.in_proj(ctx_tokens) + _take_positions(self.pos_embed, ctx_idx)
        # One mask token per target, made distinguishable by its position.
        masks = self.mask_token.expand(tgt_idx.shape[0], n_tgt, -1) + _take_positions(
            self.pos_embed, tgt_idx
        )
        seq = self.blocks(torch.cat([ctx, masks], dim=1))
        # Targets were appended last: keep only them.
        return self.out_proj(self.norm(seq[:, -n_tgt:]))
