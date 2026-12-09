"""Multi-view sampler (LeJEPA): two augmented views of the same image, no masking."""

from __future__ import annotations

from jepa_tools.core.registry import register
from jepa_tools.core.types import Plan


@register("sampler", "multiview")
class MultiViewSampler:
    """Reads ``batch["views"]``, a list of (B, C, H, W) tensors made by the DataModule.

    The context sees view 0 and the target sees view 1; there are no token indices
    (``ctx_idx = tgt_idx = None``), so every token is used.

    Args:
        n_views: number of views the data must provide (at least 2).
    """

    def __init__(self, n_views: int = 2):
        if n_views < 2:
            raise ValueError(f"multiview needs n_views >= 2, got {n_views}")
        self.n_views = n_views

    def __call__(self, batch: dict) -> Plan:
        if "views" not in batch:
            raise ValueError(f"multiview sampler needs batch['views'], got keys {sorted(batch)}")
        views = batch["views"]
        if len(views) < self.n_views:
            raise ValueError(f"multiview sampler needs {self.n_views} views, batch has {len(views)}")
        return Plan(ctx_inputs=views[0], tgt_inputs=views[1], ctx_idx=None, tgt_idx=None)
