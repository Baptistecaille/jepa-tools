"""Pure scheduling functions (no torch needed)."""

from __future__ import annotations

import math


def momentum_at(progress: float, start: float, end: float) -> float:
    """Linear interpolation from ``start`` to ``end`` as progress goes 0 -> 1."""
    progress = min(max(progress, 0.0), 1.0)
    return start + (end - start) * progress


def cosine_with_warmup(step: int, total: int, warmup: int, base: float, final: float = 0.0) -> float:
    """Linear warmup 0 -> base over ``warmup`` steps, then cosine decay to ``final``."""
    if warmup > 0 and step < warmup:
        return base * step / warmup
    # max(..., 1) avoids a division by zero when warmup >= total.
    progress = min((step - warmup) / max(total - warmup, 1), 1.0)
    return final + (base - final) * 0.5 * (1.0 + math.cos(math.pi * progress))
