"""Regularizers applied to the online context embeddings ``out.emb``."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from jepa_tools.core.registry import register
from jepa_tools.core.types import StepOutputs


def _flatten_emb(emb: Tensor) -> Tensor:
    """(B, N, D) -> (B*N, D), in float32 to stay stable under bf16."""
    return emb.reshape(-1, emb.shape[-1]).float()


def _off_diagonal(x: Tensor) -> Tensor:
    """Flattened off-diagonal elements of a square matrix."""
    n, m = x.shape
    if n != m:
        raise ValueError(f"expected a square matrix, got {tuple(x.shape)}")
    # Dropping the last element then viewing as (n-1, n+1) puts every
    # diagonal entry in column 0, which [:, 1:] removes.
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


@register("regularizer", "none")
class NoRegularizer:
    active = False

    def __call__(self, out: StepOutputs) -> Tensor:
        return out.emb.new_zeros(())


@register("regularizer", "vicreg")
class VICReg:
    """Variance and covariance terms of VICReg (the invariance term is the distance)."""

    active = True

    def __init__(self, mu_var: float = 25.0, nu_cov: float = 1.0, gamma: float = 1.0, eps: float = 1e-4):
        self.mu_var = mu_var
        self.nu_cov = nu_cov
        self.gamma = gamma
        self.eps = eps

    def __call__(self, out: StepOutputs) -> Tensor:
        z = _flatten_emb(out.emb)
        n, dim = z.shape
        std = torch.sqrt(z.var(dim=0, unbiased=False) + self.eps)
        var_loss = F.relu(self.gamma - std).mean()
        zc = z - z.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / max(n - 1, 1)
        cov_loss = _off_diagonal(cov).pow(2).sum() / dim if dim > 1 else z.new_zeros(())
        return self.mu_var * var_loss + self.nu_cov * cov_loss
