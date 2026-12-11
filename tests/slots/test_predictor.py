import pytest
import torch

from jepa_tools.core import registry
from jepa_tools.slots.predictor.narrow_vit import NarrowViTPredictor
from jepa_tools.slots.predictor.simple import IdentityPredictor, MLPPredictor


def make_narrow(**kw):
    params = dict(in_dim=32, dim=16, depth=2, num_tokens=16, heads=4)
    params.update(kw)
    return NarrowViTPredictor(**params)


def idx(b, n, total=16):
    return torch.stack([torch.randperm(total)[:n] for _ in range(b)])


def test_registered():
    assert registry.get("predictor", "identity") is IdentityPredictor
    assert registry.get("predictor", "mlp") is MLPPredictor
    assert registry.get("predictor", "narrow_vit") is NarrowViTPredictor


def test_identity_returns_input():
    x = torch.randn(2, 3, 8)
    assert torch.equal(IdentityPredictor()(x, None, None), x)


def test_mlp_keeps_shape_and_exposes_net():
    p = MLPPredictor(dim=8, hidden=16, depth=3)
    out = p(torch.randn(2, 1, 8), None, None)
    assert out.shape == (2, 1, 8)
    assert isinstance(p.net, torch.nn.Sequential)


def test_mlp_rejects_mismatched_tgt_idx():
    p = MLPPredictor(dim=8)
    with pytest.raises(ValueError, match="tgt_idx"):
        p(torch.randn(2, 3, 8), None, torch.zeros(2, 5, dtype=torch.long))


def test_narrow_vit_output_shape():
    p = make_narrow()
    out = p(torch.randn(2, 6, 32), idx(2, 6), idx(2, 4))
    assert out.shape == (2, 4, 32)
    assert torch.isfinite(out).all()


def test_narrow_vit_depends_on_target_positions():
    p = make_narrow().eval()
    ctx = torch.randn(1, 6, 32)
    ctx_idx = torch.arange(6).unsqueeze(0)
    a = p(ctx, ctx_idx, torch.tensor([[10, 11]]))
    b = p(ctx, ctx_idx, torch.tensor([[12, 13]]))
    assert not torch.allclose(a, b)


def test_narrow_vit_requires_indices():
    p = make_narrow()
    with pytest.raises(ValueError, match="ctx_idx"):
        p(torch.randn(2, 6, 32), None, idx(2, 4))
    with pytest.raises(ValueError, match="tgt_idx"):
        p(torch.randn(2, 6, 32), idx(2, 6), None)


def test_narrow_vit_dim_not_divisible_by_heads():
    with pytest.raises(ValueError, match="heads"):
        make_narrow(dim=15, heads=4)


def test_narrow_vit_backward():
    p = make_narrow()
    p(torch.randn(2, 6, 32), idx(2, 6), idx(2, 4)).sum().backward()
    assert all(q.grad is not None for q in p.parameters())


@pytest.mark.parametrize(
    "predictor",
    [IdentityPredictor(), MLPPredictor(dim=8), make_narrow()],
)
def test_cond_is_reserved(predictor):
    ctx = torch.randn(2, 4, 32 if isinstance(predictor, NarrowViTPredictor) else 8)
    with pytest.raises(NotImplementedError, match="cond"):
        predictor(ctx, idx(2, 4), idx(2, 4), cond=torch.zeros(1))
