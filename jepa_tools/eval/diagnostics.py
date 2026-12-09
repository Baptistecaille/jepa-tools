"""Collapse diagnostics: the loss alone cannot tell a good run from a collapsed one."""

from __future__ import annotations

import torch
from torch import Tensor

_MAX_COSINE_ROWS = 1024  # the cosine Gram matrix is M x M: cap M


@torch.no_grad()
def collapse_stats(z: Tensor) -> dict[str, float]:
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
        effective_rank = 0.0
    else:
        p = s / total
        p = p[p > 0]
        effective_rank = torch.exp(-(p * p.log()).sum()).item()

    if m < 2:
        mean_cos = 0.0
    else:
        if m > _MAX_COSINE_ROWS:
            rows = torch.linspace(0, m - 1, _MAX_COSINE_ROWS).long()
            z = z[rows]
            m = z.shape[0]
        zn = torch.nn.functional.normalize(z, dim=1)
        gram = zn @ zn.T
        mean_cos = ((gram.sum() - gram.diagonal().sum()) / (m * (m - 1))).item()

    return {"std_mean": std_mean, "effective_rank": effective_rank, "mean_cos": mean_cos}


def check_collapse(stats: dict[str, float], min_std: float = 0.01) -> str | None:
    """A warning message if the embeddings look collapsed, else None."""
    if stats["std_mean"] < min_std:
        return (
            f"possible representation collapse: mean per-dimension std is "
            f"{stats['std_mean']:.2e} (< {min_std}), effective rank {stats['effective_rank']:.2f}"
        )
    return None
