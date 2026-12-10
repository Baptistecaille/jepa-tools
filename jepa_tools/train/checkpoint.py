"""Checkpoints: everything needed to continue a run exactly where it stopped."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def get_rng_state() -> dict:
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
        "python": random.getstate(),
    }


def set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])


def save_checkpoint(path: str, module, optimizer, step: int, scaler=None) -> None:
    """Write spec, module and optimizer states, step and RNG states to ``path``.

    The file is written under a temporary name then renamed, so a crash in the
    middle of a save never leaves a truncated checkpoint.
    """
    payload = {
        "spec": module.spec.to_dict(),
        "module": module.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "step": step,
        "rng": get_rng_state(),
    }
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str, module, optimizer, scaler=None, rank: int = 0) -> int:
    """Restore a checkpoint in place and return the step it was saved at.

    The RNG states are restored last. Only rank 0 writes the file, so ranks > 0 derive
    their own torch stream from the saved one (they must not all draw the same masks).
    The file also holds numpy/python RNG states,
    so it is loaded with ``weights_only=False``: only load checkpoints you trust.
    """
    payload = torch.load(path, map_location="cpu", weights_only=False)
    module.load_state_dict(payload["module"])
    optimizer.load_state_dict(payload["optimizer"])
    if scaler is not None and payload.get("scaler") is not None:
        scaler.load_state_dict(payload["scaler"])
    set_rng_state(payload["rng"])
    if rank:
        torch.manual_seed(int(torch.randint(0, 2**62, (1,)).item()) + rank)
    return int(payload["step"])
