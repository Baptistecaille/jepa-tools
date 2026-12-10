"""Minimal Vision Transformer producing one token per image patch.

Differences with a classification ViT:
- no CLS token: every output token is a patch, which is what I-JEPA predicts;
- `keep_idx` lets the encoder see only a subset of patches (the I-JEPA context).
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch import Tensor

from jepa_tools.core.registry import register


@register("encoder", "vit")
class ViTEncoder(nn.Module):
    """Patch embedding + learned positions + Transformer blocks.

    Args:
        image_size: side of the (square) input image, in pixels.
        patch_size: side of a patch; must divide image_size.
        dim: token size D; must be divisible by `heads`.
        depth: number of Transformer blocks.
        heads: attention heads per block.
        in_chans: input channels (3 for RGB).
        dropout: dropout inside the blocks (0 as in I-JEPA: the EMA target must be deterministic).

    Output shape is (B, N, dim) with N = (image_size // patch_size) ** 2.
    """

    def __init__(
        self,
        image_size: int,
        patch_size: int,
        dim: int,
        depth: int,
        heads: int = 6,
        in_chans: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        # Fail early with a readable message instead of an obscure shape error later.
        if image_size % patch_size != 0:
            raise ValueError(
                f"image_size ({image_size}) must be a multiple of patch_size ({patch_size})"
            )
        if dim % heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by heads ({heads})")
        self.image_size = image_size
        self.dim = dim
        side = image_size // patch_size
        # Exposed so that samplers and predictors can build masks on the same grid.
        self.grid = (side, side)
        self.num_tokens = side * side

        # A convolution with kernel = stride = patch_size cuts the image into
        # non-overlapping patches and projects each one to `dim`, in one step.
        self.patch_embed = nn.Conv2d(in_chans, dim, kernel_size=patch_size, stride=patch_size)
        # One learned position vector per patch of the full grid (broadcast over the batch).
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=4 * dim,
            activation="gelu",
            dropout=dropout,
            batch_first=True,  # tensors are (B, N, D)
            norm_first=True,  # pre-norm: LayerNorm before attention / MLP (more stable)
        )
        # enable_nested_tensor=False: avoids a PyTorch warning, we never use padding masks.
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: Tensor, keep_idx: torch.LongTensor | None = None) -> Tensor:
        """
        Args:
            x: images (B, in_chans, image_size, image_size).
            keep_idx: (B, Nc) positions of the patches the encoder is allowed to see
                (indices in the FULL grid). None = all patches.
        Returns:
            (B, N, dim), or (B, Nc, dim) when keep_idx is given.
        """
        # The learned positions have a fixed length, so another input size cannot work.
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"expected {self.image_size}x{self.image_size} input (image_size), "
                f"got {x.shape[-2]}x{x.shape[-1]}"
            )
        # (B, C, H, W) -> conv -> (B, D, h, w) -> flatten -> (B, D, N) -> (B, N, D),
        # then add the position of each patch.
        tokens = self.patch_embed(x).flatten(2).transpose(1, 2) + self.pos_embed
        if keep_idx is not None:
            # Select AFTER adding positions: a kept token remembers where it came from
            # in the full grid. gather needs the index expanded over the D axis.
            tokens = tokens.gather(1, keep_idx.unsqueeze(-1).expand(-1, -1, self.dim))
        # Attention only runs among the kept tokens: masked patches are not seen at all.
        return self.norm(self.blocks(tokens))
