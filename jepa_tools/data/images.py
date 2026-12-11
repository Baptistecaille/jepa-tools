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

    def __init__(self, x: Tensor, y: Tensor, batch_size: int, shuffle: bool, drop_last: bool, seed: int,
                 views: int = 0):
        self.x, self.y = x, y
        self.batch_size, self.shuffle, self.drop_last, self.seed = batch_size, shuffle, drop_last, seed
        self.views = views  # > 0: every batch also carries batch["views"], a list of augmented copies

    def __len__(self) -> int:
        """Number of batches per pass (not images): n // batch_size if drop_last, else ceil(n / batch_size).
        Used by the training loop for the steps per epoch."""
        n = len(self.x)
        return n // self.batch_size if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self) -> Iterator[dict]:
        n = len(self.x)
        if self.shuffle:
            order = torch.randperm(n, generator=torch.Generator().manual_seed(self.seed))
        else:
            order = torch.arange(n)
        g = torch.Generator().manual_seed(self.seed + 1)  # views never touch the global RNG
        for i in range(len(self)):
            idx = order[i * self.batch_size : (i + 1) * self.batch_size]
            batch = {"x": self.x[idx], "y": self.y[idx]}
            if self.views:
                batch["views"] = [_augment(batch["x"], g) for _ in range(self.views)]
            yield batch


def _augment(x: Tensor, g: torch.Generator) -> Tensor:
    """A random view of a batch: Gaussian noise and a random horizontal flip per image."""
    view = x + 0.1 * torch.randn(x.shape, generator=g)
    flip = torch.rand(x.shape[0], generator=g) < 0.5
    return torch.where(flip.view(-1, 1, 1, 1), view.flip(-1), view)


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

    def _setup(self, x_train, y_train, x_val, y_val, batch_size, seed, num_classes, views: int = 0):
        self.x_train, self.y_train, self.x_val, self.y_val = x_train, y_train, x_val, y_val
        self.batch_size, self.seed, self.num_classes, self.views = batch_size, seed, num_classes, views

    def train_loader(self, epoch: int = 0) -> _TensorLoader:
        # A new order every epoch, but the same order for the same (seed, epoch).
        return _TensorLoader(self.x_train, self.y_train, self.batch_size, shuffle=True,
                             drop_last=True, seed=self.seed * 1_000_003 + epoch, views=self.views)

    def val_loader(self) -> _TensorLoader:
        return _TensorLoader(self.x_val, self.y_val, self.batch_size, shuffle=False,
                             drop_last=False, seed=0)

    def example_batch(self, batch_size: int = 2) -> dict:
        batch = {"x": self.x_train[:batch_size].clone(), "y": self.y_train[:batch_size].clone()}
        if self.views:
            g = torch.Generator().manual_seed(self.seed + 1)
            batch["views"] = [_augment(batch["x"], g) for _ in range(self.views)]
        return batch


def _blob_images(n: int, size: int, num_classes: int, seed: int) -> tuple[Tensor, Tensor]:
    """Class c = orientation of a sinusoidal grating; phase, tint and noise are random.

    Position and colour carry no class information, so the class mean images are all
    ~equal and a randomly initialised encoder stays near chance: only features that
    capture local orientation (what self-supervised training learns) separate classes.
    """
    g = torch.Generator().manual_seed(seed)
    y = torch.arange(n) % num_classes
    theta = math.pi * y.float() / num_classes + 0.08 * torch.randn(n, generator=g)
    freq = 2 * math.pi * 2.5 / size * (1 + 0.1 * torch.randn(n, generator=g))
    phase = 2 * math.pi * torch.rand(n, generator=g)
    grid = torch.arange(size).float()
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    proj = xx[None] * torch.cos(theta)[:, None, None] + yy[None] * torch.sin(theta)[:, None, None]
    wave = torch.sin(freq[:, None, None] * proj + phase[:, None, None])  # (n, H, W)
    tint = 0.4 + 0.6 * torch.rand(n, 3, generator=g)  # random colour, unrelated to class
    x = wave[:, None] * tint[:, :, None, None] + 1.2 * torch.randn(n, 3, size, size, generator=g)
    perm = torch.randperm(n, generator=g)  # classes are interleaved, then mixed
    return x[perm].float(), y[perm]


class FakeImages(_InMemoryImages):
    """Deterministic synthetic images for tests: class = orientation of a grating (random phase and tint)."""

    def __init__(self, n_train: int = 512, n_val: int = 128, image_size: int = 32,
                 num_classes: int = 4, batch_size: int = 64, seed: int = 0, views: int = 0):
        super().__init__()
        x_tr, y_tr = _blob_images(n_train, image_size, num_classes, seed)
        x_va, y_va = _blob_images(n_val, image_size, num_classes, seed + 1)
        self._setup(x_tr, y_tr, x_va, y_va, batch_size, seed, num_classes, views)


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


from .temporal import ToyTemporal  # noqa: E402  (temporal imports DataModule from this module)

DATASETS = {"fake_images": FakeImages, "cifar10": CIFAR10, "toy_temporal": ToyTemporal}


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
