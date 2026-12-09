"""Toy temporal data for pooled (vector) models: batches {"x_t", "x_t1", "x", "y"}."""

from __future__ import annotations

import math
from typing import Iterator

import torch
from torch import Tensor

from .images import DataModule


class _DictLoader:
    """Iterates over a dict of equally long in-memory tensors, with its own shuffling generator."""

    def __init__(self, tensors: dict[str, Tensor], batch_size: int, shuffle: bool, drop_last: bool, seed: int):
        self.tensors = tensors
        self.n = len(next(iter(tensors.values())))
        self.batch_size, self.shuffle, self.drop_last, self.seed = batch_size, shuffle, drop_last, seed

    def __len__(self) -> int:
        """Batches per pass: n // batch_size if drop_last, else ceil(n / batch_size)."""
        return self.n // self.batch_size if self.drop_last else math.ceil(self.n / self.batch_size)

    def __iter__(self) -> Iterator[dict]:
        if self.shuffle:
            order = torch.randperm(self.n, generator=torch.Generator().manual_seed(self.seed))
        else:
            order = torch.arange(self.n)
        for i in range(len(self)):
            idx = order[i * self.batch_size : (i + 1) * self.batch_size]
            yield {k: v[idx] for k, v in self.tensors.items()}


def _make_split(n: int, dim: int, num_classes: int, noise: float, seed: int, rot: Tensor, centers: Tensor):
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % num_classes
    x_t = centers[y] + 0.5 * torch.randn(n, dim, generator=g)
    x_t1 = x_t @ rot.T + noise * torch.randn(n, dim, generator=g)
    perm = torch.randperm(n, generator=g)
    x_t, x_t1, y = x_t[perm], x_t1[perm], y[perm]
    # "x" is the state at time t, so the linear probe works on this data as it does on images.
    return {"x_t": x_t, "x_t1": x_t1, "x": x_t.clone(), "y": y}


class ToyTemporal(DataModule):
    """x_{t+1} = R x_t + noise with a fixed rotation R; the class is the cluster x_t starts in."""

    def __init__(self, n_train: int = 512, n_val: int = 128, dim: int = 16, num_classes: int = 4,
                 noise: float = 0.05, batch_size: int = 64, seed: int = 0):
        g = torch.Generator().manual_seed(seed)
        rot, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))  # orthogonal: a rotation/reflection
        centers = 2.0 * torch.randn(num_classes, dim, generator=g)
        self.train = _make_split(n_train, dim, num_classes, noise, seed, rot, centers)
        self.val = _make_split(n_val, dim, num_classes, noise, seed + 1, rot, centers)
        self.batch_size, self.seed, self.num_classes, self.dim = batch_size, seed, num_classes, dim

    def train_loader(self, epoch: int = 0) -> _DictLoader:
        return _DictLoader(self.train, self.batch_size, True, True, self.seed * 1_000_003 + epoch)

    def val_loader(self) -> _DictLoader:
        return _DictLoader(self.val, self.batch_size, False, False, 0)

    def example_batch(self, batch_size: int = 2) -> dict:
        return {k: v[:batch_size].clone() for k, v in self.train.items()}
