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

@register("sampler", "multiview")
class MultiViewSampler:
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

    def __init__(self, grid: tuple[int, int],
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
    def _uniform(self, low: float, high: float) -> float:
        """ 
            Uniform law in any interval [a, b].
            returns a + (b - a) * U(0, 1)
        """
        return low + (high - low) * torch.rand((), generator=self.generator).item() 

    def _randint(self, lo: int, hi: int) -> int:
        """
            Uniform law in an integer interval [[a, b]]
            return int(a + U(0, b - a))
        """
        return lo + int(torch.randint(0, hi - lo + 1, (), generator=self.generator).item())

    def _block(self, scale: tuple[float, float], aspect: tuple[float, float]) -> Tensor:
        """ Boolean (rows, cols) mask of one random rectangle.
            Inputs:
                scale: fraction of the grid covered by the block (min, max)
                aspect: height/width ratio of the block (min, max)
            Returns:
                mask: boolean (rows, cols) tensor, True for the block, False elsewhere
        """
        rows, cols = self.grid # Size of the image
        area = self._uniform(*scale) * rows * cols # area of the block in number of tokens
        ratio = self._uniform(*aspect) # height/width ratio of the block
        
        # Sizes are clamped so tiny grids still get a valid (>= 1 token) block.

        # Define the size of the block
        h = min(rows, max(1, round(math.sqrt(area * ratio)))) # height of the block
        w = min(cols, max(1, round(math.sqrt(area / ratio)))) # width of the block
        
        # Positioning the block randomly in the grid
        top = self._randint(0, rows - h) 
        left = self._randint(0, cols - w)

        # define the mask of the block
        mask = torch.zeros(rows, cols, dtype=torch.bool)

        mask[top : top + h, left : left + w] = True # Mark the block as True, False elsewhere
        return mask


    def _sample_one(self) -> tuple[Tensor, Tensor]:

        """Flat boolean masks (ctx, tgt) over the N = rows*cols tokens."""

        tgt = torch.zeros(self.grid, dtype=torch.bool) # Initialize the target mask

        for _ in range(self.n_targets):
            tgt |= self._block(self.target_scale, self.target_aspect) # Add a new target block to the union of previous ones
        # Context block is the intersection of the context block and the complement of the target blocks
        # i.e ctx = 'context_block' and not 'tgt'   
        ctx = self._block(self.context_scale, (1.0, 1.0)) & ~tgt 
        ctx, tgt = ctx.flatten(), tgt.flatten()

        # if ctx not empty
        if not ctx.any():
            # Targets swallowed the whole context block: fall back to every
            # non-target token, and if there is none, give one target back to the context.
            ctx = ~tgt
            if not ctx.any():
                # All tokens are targets: give one back to the context.
                tgt_pos = tgt.nonzero().flatten()
                give = tgt_pos[self._randint(0, len(tgt_pos) - 1)]
                tgt[give] = False
                ctx[give] = True
        return ctx, tgt

    def _equalize(self, masks: list[Tensor], n: int) -> Tensor:

        """Keep n random positions per image -> (B, n), sorted.

        Each image gets its own random masks, so the number of context/target
        tokens differs per image, but Plan.ctx_idx and Plan.tgt_idx must be single
        (B, n) tensors. __call__ takes the smallest count in the batch, and this
        keeps n random positions per image (not the first n, which would always
        drop the bottom/right of the image), sorted for readability.

        Cost: images above the minimum lose a few tokens (small with default blocks).

            
            Args: 
                masks: list of boolean (N,) masks, one per sample
                n: number of positions to keep per sample
            Returns:
                Tensor of shape (B, n) with the kept positions, sorted along dim=1
        """

        rows = []
        for mask in masks:
            # get the positions of the True values in the mask
            pos = mask.nonzero().flatten()
            # randomly select n positions from the list of positions
            keep = pos[torch.randperm(len(pos), generator=self.generator)[:n]]
            # sort the kept positions to maintain a consistent order
            rows.append(keep.sort().values)
        return torch.stack(rows)

    def __call__(self, batch: dict) -> Plan:

        """Sample context and target blocks for each image in the batch."""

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

