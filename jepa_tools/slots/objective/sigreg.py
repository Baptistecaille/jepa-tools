"""SIGReg (LeJEPA): push the embeddings towards an isotropic Gaussian.

Sketched Isotropic Gaussian Regularization = the Epps-Pulley normality statistic
averaged over random 1-D projections of the embeddings.

For one projection with samples z_1..z_M, with phi(t) = exp(-t^2 / 2) the characteristic
function of N(0, 1) and e(t) = (1/M) sum_j exp(i t z_j) the empirical one:

    T = M * integral |e(t) - phi(t)|^2 phi(t) dt          (Gaussian weight)

``e`` is Hermitian, so the integral over R is twice the one over [0, t_max], computed by
the trapezoid rule on ``n_points`` knots. SIGReg is the mean of T over ``num_slices``
random unit directions, drawn again at every call from the global torch RNG (so resuming
a run restores them too).

Written from the paper (arXiv 2511.08544); the public reference code was only read to
compare constants. Differences with it:
- default ``t_max`` is 3.0 as in the reference (the plan said 5.0): the Gaussian weight is
  1e-2 at t = 3, so a wider range only wastes knots;
- no cross-process reduction: under DDP every rank regularizes its own batch;
- it regularizes ``out.emb`` (the context-view tokens, flattened to (B*N, D)) directly,
  with no projector MLP in front, and not the other views.
"""

from __future__ import annotations

import torch
from torch import Tensor

from jepa_tools.core.registry import register
from jepa_tools.core.types import StepOutputs

from .regularizers import _flatten_emb


@register("regularizer", "sigreg")
class SIGReg:
    active = True

    def __init__(self, num_slices: int = 256, t_max: float = 3.0, n_points: int = 17):
        if num_slices < 1:
            raise ValueError(f"num_slices must be >= 1, got {num_slices}")
        if t_max <= 0:
            raise ValueError(f"t_max must be > 0, got {t_max}")
        if n_points < 2:
            raise ValueError(f"n_points must be >= 2, got {n_points}")
        self.num_slices = num_slices
        t = torch.linspace(0.0, t_max, n_points)
        dt = t_max / (n_points - 1)
        weights = torch.full((n_points,), 2 * dt)  # 2 = symmetry t -> -t
        weights[[0, -1]] = dt  # trapezoid rule: half weight at both ends
        self.t = t
        self.phi = torch.exp(-t.square() / 2)  # characteristic function of N(0, 1)
        self.weights = weights * self.phi  # trapezoid weight x Gaussian window

    def __call__(self, out: StepOutputs) -> Tensor:
        z = _flatten_emb(out.emb)  # (M, D), float32
        m, dim = z.shape
        t, phi, weights = (v.to(z.device) for v in (self.t, self.phi, self.weights))
        # cos/sin of large arguments need float32: keep this out of bf16 autocast.
        with torch.autocast(device_type=z.device.type, enabled=False):
            directions = torch.randn(dim, self.num_slices, device=z.device)
            directions = directions / directions.norm(dim=0, keepdim=True).clamp_min(1e-12)
            x_t = (z @ directions).unsqueeze(-1) * t  # (M, slices, n_points)
            err = (x_t.cos().mean(0) - phi).square() + x_t.sin().mean(0).square()
            stat = (err @ weights) * m  # (slices,)
        return stat.mean()
