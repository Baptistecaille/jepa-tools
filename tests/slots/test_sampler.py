import pytest
import torch

from jepa_tools.core import registry
from jepa_tools.core.types import Plan
from jepa_tools.slots.sampler.multiblock import MultiBlockSampler
from jepa_tools.slots.sampler.temporal_pair import TemporalPairSampler


def images(b=4):
    return {"x": torch.randn(b, 3, 8, 8)}


def check_plan(plan, grid, b):
    n = grid[0] * grid[1]
    assert plan.ctx_idx.shape[0] == b and plan.tgt_idx.shape[0] == b
    assert plan.ctx_idx.shape[1] > 0 and plan.tgt_idx.shape[1] > 0
    for ctx, tgt in zip(plan.ctx_idx, plan.tgt_idx):
        c, t = set(ctx.tolist()), set(tgt.tolist())
        assert len(c) == len(ctx) and len(t) == len(tgt)  # no duplicates
        assert not (c & t), "context must never contain a target token"
        assert all(0 <= i < n for i in c | t)


def test_registered():
    assert registry.get("sampler", "multiblock") is MultiBlockSampler
    assert registry.get("sampler", "temporal_pair") is TemporalPairSampler


@pytest.mark.parametrize("grid", [(8, 8), (4, 8), (3, 3)])
def test_multiblock_context_never_overlaps_targets(grid):
    sampler = MultiBlockSampler(grid=grid)
    for _ in range(200):
        check_plan(sampler(images()), grid, 4)


def test_multiblock_tiny_grid_never_empty():
    sampler = MultiBlockSampler(grid=(2, 2))
    for _ in range(200):
        check_plan(sampler(images(3)), (2, 2), 3)


def test_multiblock_rejects_single_token_grid():
    with pytest.raises(ValueError, match="grid"):
        MultiBlockSampler(grid=(1, 1))


def test_multiblock_inputs_are_the_image_itself():
    batch = images()
    plan = MultiBlockSampler(grid=(8, 8))(batch)
    assert plan.ctx_inputs is batch["x"] and plan.tgt_inputs is batch["x"]
    assert isinstance(plan, Plan)


def test_multiblock_batch_of_one():
    check_plan(MultiBlockSampler(grid=(8, 8))(images(1)), (8, 8), 1)


def test_multiblock_reproducible_with_generator():
    a = MultiBlockSampler(grid=(8, 8), generator=torch.Generator().manual_seed(0))(images())
    b = MultiBlockSampler(grid=(8, 8), generator=torch.Generator().manual_seed(0))(images())
    assert torch.equal(a.ctx_idx, b.ctx_idx) and torch.equal(a.tgt_idx, b.tgt_idx)


def test_multiblock_uses_global_rng_by_default():
    # Needed so that restoring the RNG state at resume restores the masks too.
    torch.manual_seed(3)
    a = MultiBlockSampler(grid=(8, 8))(images())
    torch.manual_seed(3)
    b = MultiBlockSampler(grid=(8, 8))(images())
    assert torch.equal(a.tgt_idx, b.tgt_idx)


def test_multiblock_missing_key():
    with pytest.raises(ValueError, match="'x'"):
        MultiBlockSampler(grid=(8, 8))({"y": torch.zeros(1)})


def test_temporal_pair():
    batch = {"x_t": torch.randn(3, 5), "x_t1": torch.randn(3, 5)}
    plan = TemporalPairSampler()(batch)
    assert plan.ctx_inputs is batch["x_t"] and plan.tgt_inputs is batch["x_t1"]
    assert plan.ctx_idx is None and plan.tgt_idx is None


def test_temporal_pair_missing_key():
    with pytest.raises(ValueError, match="x_t1"):
        TemporalPairSampler()({"x_t": torch.zeros(1)})


def test_multiview_uses_first_two_views():
    import torch
    from jepa_tools.slots.sampler.multiview import MultiViewSampler

    views = [torch.randn(2, 3, 8, 8) for _ in range(2)]
    plan = MultiViewSampler()({"views": views})
    assert plan.ctx_inputs is views[0] and plan.tgt_inputs is views[1]
    assert plan.ctx_idx is None and plan.tgt_idx is None
    with pytest.raises(ValueError, match="views"):
        MultiViewSampler()({"x": views[0]})
    with pytest.raises(ValueError, match="n_views"):
        MultiViewSampler(n_views=1)
