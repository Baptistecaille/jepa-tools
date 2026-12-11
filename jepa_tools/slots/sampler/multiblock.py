"""I-JEPA multi-block masking.

On the token grid, sample several rectangular *target* blocks and one larger
*context* block. The context keeps only the tokens that are NOT in any target,
so the model never sees what it has to predict.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor

from jepa_tools.core.registry import register
from jepa_tools.core.types import Plan


@register("sampler", "multiblock")
class MultiBlockSampler:
    """Reads ``batch["x"]`` (B, C, H, W). ``grid`` is given by ``build``, not by the YAML.

    Args:
        grid: (rows, cols) of the token grid, e.g. (14, 14).
        n_targets: number of target blocks per image (their union is predicted).
        target_scale: (min, max) fraction of the grid covered by one target block.
        target_aspect: (min, max) height/width ratio of a target block.
        context_scale: (min, max) fraction of the grid covered by the context block.
        generator: optional torch.Generator. None uses the global RNG, so restoring
            the RNG state at resume also restores the masks.
    """

    def __init__(
        self,
        grid: tuple[int, int],
        n_targets: int = 4,
        target_scale: tuple[float, float] = (0.15, 0.2),
        target_aspect: tuple[float, float] = (0.75, 1.5),
        context_scale: tuple[float, float] = (0.85, 1.0),
        generator: torch.Generator | None = None,
    ):
        rows, cols = grid
        if rows < 1 or cols < 1 or rows * cols < 2:
            raise ValueError(f"grid {tuple(grid)} needs at least 2 tokens (one context, one target)")
        if n_targets < 1:
            raise ValueError(f"n_targets must be >= 1, got {n_targets}")
        self.grid = (rows, cols)
        self.n_targets = n_targets
        self.target_scale = target_scale
        self.target_aspect = target_aspect
        self.context_scale = context_scale
        self.generator = generator

    # -- random helpers (all go through self.generator) ---------------------
    def _uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * torch.rand((), generator=self.generator).item()

    def _randint(self, lo: int, hi: int) -> int:
        """Uniform integer in [lo, hi] (inclusive)."""
        return lo + int(torch.randint(0, hi - lo + 1, (), generator=self.generator).item())

    def _block(self, scale: tuple[float, float], aspect: tuple[float, float]) -> Tensor:
        """Boolean (rows, cols) mask of one random rectangle."""
        rows, cols = self.grid
        area = self._uniform(*scale) * rows * cols
        ratio = self._uniform(*aspect)
        # Sizes are clamped so tiny grids still get a valid (>= 1 token) block.
        h = min(rows, max(1, round(math.sqrt(area * ratio))))
        w = min(cols, max(1, round(math.sqrt(area / ratio))))
        top = self._randint(0, rows - h)
        left = self._randint(0, cols - w)
        mask = torch.zeros(rows, cols, dtype=torch.bool)
        mask[top : top + h, left : left + w] = True
        return mask

    def _sample_one(self) -> tuple[Tensor, Tensor]:
        """Flat boolean masks (ctx, tgt) over the N = rows*cols tokens."""
        tgt = torch.zeros(self.grid, dtype=torch.bool)
        for _ in range(self.n_targets):
            tgt |= self._block(self.target_scale, self.target_aspect)
        ctx = self._block(self.context_scale, (1.0, 1.0)) & ~tgt
        ctx, tgt = ctx.flatten(), tgt.flatten()
        if not ctx.any():
            # Targets swallowed the whole context block: fall back to every
            # non-target token, and if there is none, give one target back to the context.
            ctx = ~tgt
            if not ctx.any():
                tgt_pos = tgt.nonzero().flatten()
                give = tgt_pos[self._randint(0, len(tgt_pos) - 1)]
                tgt[give] = False
                ctx[give] = True
        return ctx, tgt

    def _equalize(self, masks: list[Tensor], n: int) -> Tensor:
        """Keep a random subset of n positions per sample -> (B, n), sorted."""
        rows = []
        for mask in masks:
            pos = mask.nonzero().flatten()
            keep = pos[torch.randperm(len(pos), generator=self.generator)[:n]]
            rows.append(keep.sort().values)
        return torch.stack(rows)

    def __call__(self, batch: dict) -> Plan:
        if "x" not in batch:
            raise ValueError(f"multiblock sampler needs batch['x'], got keys {sorted(batch)}")
        x = batch["x"]
        pairs = [self._sample_one() for _ in range(x.shape[0])]
        ctx_masks, tgt_masks = [p[0] for p in pairs], [p[1] for p in pairs]
        # Every image of a batch must have the same number of tokens to be stacked:
        # truncate (randomly) to the smallest count of the batch. Never below 1.
        n_ctx = min(int(m.sum()) for m in ctx_masks)
        n_tgt = min(int(m.sum()) for m in tgt_masks)
        return Plan(
            ctx_inputs=x,
            tgt_inputs=x,
            ctx_idx=self._equalize(ctx_masks, n_ctx).to(x.device),
            tgt_idx=self._equalize(tgt_masks, n_tgt).to(x.device),
        )
