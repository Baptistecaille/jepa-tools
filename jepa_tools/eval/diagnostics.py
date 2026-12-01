"""Collapse diagnostics: the loss alone cannot tell a good run from a collapsed one."""

from __future__ import annotations

import torch
from torch import Tensor

_MAX_COSINE_ROWS = 1024  # the cosine Gram matrix is M x M: cap M

@torch.no_grad()
def collapse_stats(z:Tensor) -> dict[str, float]:
    """Statistics of embeddings ``z`` shaped (M, D) (flatten (B, N, D) first).

    Returns:
        std_mean: mean over dimensions of the per-dimension std. Near 0 = collapse.
        effective_rank: exp(entropy of the normalised singular values of the centered
            matrix). Between 1 (one direction) and D (all directions used equally).
            0.0 when the centered matrix is all zeros (constant embeddings).
        mean_cos: mean cosine similarity between different samples. Near 1 = all
            samples point the same way.
    """

    z = z.detach().float()
    m = z.shape[0]
    std_mean = z.std(dim=0, unbiased=False).mean().item()

    centered = z - z.mean(dim=0, keepdim=True)
    s = torch.linalg.svdvals(centered)
    total = s.sum()
    if total < 1e-12:
        # The centered matrix is all zeros (constant embeddings), eps = 1e-12 to avoid log(0) below.
        effective_rank = 0.0
    else:
        p = s / total
        effective_rank = float(torch.exp(-(p * torch.log(p)).sum())).item()

    if m < 2:
        # Similarity requires at least 2 samples, so we cannot compute it. Return 0.0 to indicate that.
        mean_cos = 0.0
    else:
        if m > _MAX_COSINE_ROWS:
            # If there are too many rows, sample a subset to avoid OOM on the cosine Gram matrix.
            rows = torch.linspace(0, m - 1, _MAX_COSINE_ROWS).long() # evenly spaced indices
            z = z[rows] # sample a subset of rows
            m = z.shape[0] # update m to the new number of rows
        zn = torch.nn.functional.normalize(z, p=2, dim=1)
        gram = zn @ zn.T
        mean_cos = (gram.sum() - m) / (m * (m - 1)).item() # mean of the off-diagonal elements
    
    return {
        "std_mean": std_mean,
        "effective_rank": effective_rank,
        "mean_cos": mean_cos
    }

def check_collapse(stats:dict[str, float], min_std:float = 0.01) -> str | None:
    """A warning message if the embeddings look collapsed, else None."""
    if stats["std_mean"] < min_std:
        return (
            f"possible representation collapse: mean per-dimension std is "
            f"{stats['std_mean']:.2e} (< {min_std}), effective rank {stats['effective_rank']:.2f}"
        )
    return None