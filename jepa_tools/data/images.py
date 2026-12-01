"""Image datamodules. Batches are dicts: {"x": (B, 3, H, W) float, "y": (B,) long}."""

from __future__ import annotations

import inspect
import math
from typing import Iterator

import torch
from torch import Tensor


class _TensorLoader:
    """Iterates over in-memory tensors in dict batches. Has a length (batches per pass).

    Shuffling uses its own generator seeded with ``seed``: the global RNG is never
    touched, so data order does not depend on (or disturb) the training RNG.
    """

    def __init__(self, x: Tensor, y: Tensor, batch_size: int, shuffle: bool, drop_last: bool, seed: int):
        self.x, self.y = x, y
        self.batch_size, self.shuffle, self.drop_last, self.seed = batch_size, shuffle, drop_last, seed

    def __len__(self) -> int:
        """Number of batches per pass (not images): n // batch_size if drop_last, else ceil(n / batch_size).
        Used by the training loop for the steps per epoch."""
        n = len(self.x)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self) -> Iterator[dict]:
        n = len(self.x)
        if self.shuffle:
            # if the dataset is shuffled, we need to use a generator with a fixed seed to ensure reproducibility
            order = torch.randperm(n, generator=torch.Generator().manual_seed(self.seed))
        else:
            # else we just use the natural order
            order = torch.arange(n)

        for i in range(len(self)):
            idx = order[i * self.batch_size: (i + 1) * self.batch_size]
            yield {"x": self.x[idx], "y": self.y[idx]}

class DataModule:
    """Interface: train_loader(epoch), val_loader(), num_classes, example_batch()."""

    num_classes: int

    def train_loader(self, epoch: int = 0) -> _TensorLoader:
        raise NotImplementedError

    def val_loader(self) -> _TensorLoader:
        raise NotImplementedError

    def example_batch(self, batch_size: int = 2) -> dict:
        raise NotImplementedError


class _InMemoryImages(DataModule):
    """Shared logic once ``x_train, y_train, x_val, y_val`` tensors exist."""

    def _setup(self, x_train, y_train, x_val, y_val, batch_size, seed, num_classes):

        self.x_train, self.y_train, self.x_val, self.y_val = x_train, y_train, x_val, y_val
        self.batch_size, self.seed, self.num_classes = batch_size, seed, num_classes

    def train_loader(self, epoch: int = 0) -> _TensorLoader:
        # A new order every epoch, but the same order for the same (seed, epoch).
        return _TensorLoader(self.x_train, self.y_train, self.batch_size, shuffle=True, drop_last=True, seed=self.seed * 1_000_003 + epoch)

    def val_loader(self) -> _TensorLoader:
        return _TensorLoader(self.x_val, self.y_val, self.batch_size, shuffle=False, drop_last=False, seed=0)

    def example_batch(self, batch_size: int = 2) -> dict:
        return {"x": self.x_train[:batch_size].clone(), "y": self.y_train[:batch_size].clone()}

def _blob_images(n: int, size: int, num_classes: int, seed: int) -> tuple[Tensor, Tensor]:
    """Class c = a coloured blob at a class-specific place on a circle, plus jitter and noise."""

    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % num_classes
    angle = 2 * math.pi * y.float() / num_classes
    radius = 0.28 * size
    jitter = 0.06 * size * torch.randn(n, 2, generator=g)
    cx = size / 2 + radius * torch.cos(angle) + jitter[:, 0]
    cy = size / 2 + radius * torch.sin(angle) + jitter[:, 1]
    # Colour = a hue depending on the class.
    color = torch.stack([
        0.5 + 0.5 * torch.cos(angle), 0.5 + 0.5 * torch.cos(angle - 2.1), 0.5 + 0.5 * torch.cos(angle + 2.1)
    ], dim=1)
    grid = torch.arange(size).float()
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    sigma = 0.14 * size
    dist2 = (xx[None] - cx[:, None, None]) ** 2 + (yy[None] - cy[:, None, None]) ** 2
    blob = torch.exp(-dist2 / (2 * sigma**2))  # (n, H, W)
    x = blob[:, None] * color[:, :, None, None] + 0.1 * torch.randn(n, 3, size, size, generator=g)
    perm = torch.randperm(n, generator=g)  # classes are interleaved, then mixed
    return x[perm].float(), y[perm]


class FakeImages(_InMemoryImages):
    """Deterministic synthetic images for tests: class = position and colour of a blob."""

    def __init__(self, n_train: int = 512, n_val: int = 128, image_size: int = 32,
                 num_classes: int = 4, batch_size: int = 64, seed: int = 0):
        super().__init__()
        x_tr, y_tr = _blob_images(n_train, image_size, num_classes, seed)
        x_va, y_va = _blob_images(n_val, image_size, num_classes, seed + 1)
        self._setup(x_tr, y_tr, x_va, y_va, batch_size, seed, num_classes)

class CIFAR10(_InMemoryImages):
    """CIFAR-10 through torchvision (optional dependency, imported on first use)."""

    def __init__(self, root: str = "./data", download: bool = False, batch_size: int = 256,
                 normalize: bool = True, seed: int = 0):
        super().__init__()
        try:
            from torchvision.datasets import CIFAR10 as TVCifar10
        except ImportError as exc:
            raise ImportError(
                "cifar10 needs torchvision: install the 'vision' extra (pip install 'jepa[vision]')"
            ) from exc

        def load(train: bool) -> tuple[Tensor, Tensor]:
            try:
                ds = TVCifar10(root=root, train=train, download=download)
            except RuntimeError as exc:
                raise ValueError(
                    f"CIFAR-10 not found in {root!r}: set data.download: true or provide the files ({exc})"
                ) from exc
            x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).float() / 255.0
            return x, torch.tensor(ds.targets, dtype=torch.long)

        x_tr, y_tr = load(True)
        x_va, y_va = load(False)
        if normalize:
            mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
            std = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)
            x_tr, x_va = (x_tr - mean) / std, (x_va - mean) / std
        self._setup(x_tr, y_tr, x_va, y_va, batch_size, seed, 10)


DATASETS = {"fake_images": FakeImages, "cifar10": CIFAR10}


def make_data(data_spec: dict) -> DataModule:
    """Build the DataModule named by ``data_spec['name']`` with the other keys as parameters."""
    if "name" not in data_spec:
        raise ValueError(f"data.name is required (available: {', '.join(sorted(DATASETS))})")
    name = data_spec["name"]
    if name not in DATASETS:
        raise ValueError(f"Unknown data {name!r}. Available: {', '.join(sorted(DATASETS))}")
    cls = DATASETS[name]
    params = {k: v for k, v in data_spec.items() if k != "name"}
    unknown = sorted(set(params) - set(inspect.signature(cls.__init__).parameters))
    if unknown:
        raise ValueError(f"Unknown data parameter(s) for {name!r}: {', '.join(unknown)}")
    return cls(**params)
