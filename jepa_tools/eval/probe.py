"""Linear probe: train a linear classifier on frozen features, report accuracy."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
from torch import Tensor


@torch.no_grad()
def extract_features(
    encoder: nn.Module, loader: Iterable[dict], device: str = "cpu"
) -> tuple[Tensor, Tensor]:
    """Frozen encoder -> (features (n, D), labels (n,)).

    Batches are ``{"x": ..., "y": ...}``. Token outputs (B, N, D) are mean-pooled
    over N; pooled outputs (B, D) are used as they are. The encoder's training
    mode is restored afterwards.
    """
    was_training = encoder.training
    encoder.eval()
    feats, labels = [], []
    try:
        for batch in loader:
            out = encoder(batch["x"].to(device))
            if out.dim() == 3:
                out = out.mean(dim=1)
            feats.append(out.float().cpu())
            labels.append(batch["y"].cpu())
    finally:
        encoder.train(was_training)
    return torch.cat(feats), torch.cat(labels)


def linear_probe(
    encoder: nn.Module,
    train_loader: Iterable[dict],
    val_loader: Iterable[dict],
    num_classes: int,
    epochs: int = 100,
    lr: float = 1e-2,
    device: str = "cpu",
) -> float:
    """Validation accuracy of a linear classifier trained on frozen features.

    The probe uses its own fixed seed inside ``fork_rng``, so it is deterministic and
    does not disturb the global RNG of the run that calls it.
    """
    x_train, y_train = extract_features(encoder, train_loader, device)
    x_val, y_val = extract_features(encoder, val_loader, device)
    # Standardise with train statistics: the probe should not depend on feature scale.
    mean, std = x_train.mean(0, keepdim=True), x_train.std(0, keepdim=True).clamp_min(1e-6)
    x_train, x_val = (x_train - mean) / std, (x_val - mean) / std

    with torch.random.fork_rng():  # CPU and every CUDA device: manual_seed seeds them all
        torch.manual_seed(0)
        clf = nn.Linear(x_train.shape[1], num_classes)
        opt = torch.optim.Adam(clf.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss()
        for _ in range(epochs):  # full-batch: features are small and already extracted
            opt.zero_grad()
            loss_fn(clf(x_train), y_train).backward()
            opt.step()
    with torch.no_grad():
        return (clf(x_val).argmax(dim=1) == y_val).float().mean().item()
