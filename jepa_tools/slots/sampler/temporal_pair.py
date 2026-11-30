from __future__ import annotations

from jepa_tools.core.registry import register
from jepa_tools.core.types import Plan

@register("sampler", "temporal_pair")
class TemporalPairSampler:
    """(x_t, x_{t+1}) pairs for pooled models: no token indices, N = 1.

    Reads ``batch["x_t"]`` and ``batch["x_t1"]``.
    """

    def __call__(self, batch: dict) -> Plan:

        for key in ("x_t", "x_t1"):
            if key not in batch:
                raise ValueError(f"temporal_pair sampler needs batch[{key!r}], got keys {sorted(batch)}")

        return Plan(
            ctx_inputs=batch["x_t"],
            tgt_inputs=batch["x_t1"],
            ctx_idx=None,
            tgt_idx=None,
        )
