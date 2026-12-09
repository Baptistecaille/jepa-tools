import pytest
import torch

from jepa_tools.core import registry
from jepa_tools.slots.encoder.mlp import MLPEncoder
from jepa_tools.slots.encoder.vit import ViTEncoder


def make_vit(**kw):
    params = dict(image_size=32, patch_size=8, dim=32, depth=2, heads=4)
    params.update(kw)
    return ViTEncoder(**params)


def test_registered():
    assert registry.get("encoder", "vit") is ViTEncoder
    assert registry.get("encoder", "mlp") is MLPEncoder


def test_vit_full_output_shape():
    enc = make_vit()
    out = enc(torch.randn(2, 3, 32, 32))
    assert out.shape == (2, 16, 32)
    assert enc.num_tokens == 16 and enc.grid == (4, 4) and enc.dim == 32


def test_vit_keep_idx_shape_and_finite():
    enc = make_vit()
    keep = torch.stack([torch.randperm(16)[:5] for _ in range(2)])
    out = enc(torch.randn(2, 3, 32, 32), keep_idx=keep)
    assert out.shape == (2, 5, 32)
    assert torch.isfinite(out).all()


def test_vit_keep_idx_uses_positions():
    # Same visible patches at different positions must give different outputs.
    enc = make_vit().eval()
    x = torch.randn(1, 3, 32, 32)
    a = enc(x, keep_idx=torch.tensor([[0, 1, 2]]))
    b = enc(x, keep_idx=torch.tensor([[3, 4, 5]]))
    assert not torch.allclose(a, b)


def test_vit_bad_patch_size_message():
    with pytest.raises(ValueError, match=r"32.*7|7.*32"):
        make_vit(patch_size=7)


def test_vit_dim_not_divisible_by_heads():
    with pytest.raises(ValueError, match="heads"):
        make_vit(dim=30, heads=4)


def test_vit_wrong_input_size_message():
    with pytest.raises(ValueError, match="image_size"):
        make_vit()(torch.randn(1, 3, 16, 16))


def test_vit_batch_of_one():
    out = make_vit()(torch.randn(1, 3, 32, 32))
    assert out.shape == (1, 16, 32)


def test_vit_backward():
    enc = make_vit()
    enc(torch.randn(2, 3, 32, 32)).sum().backward()
    assert all(p.grad is not None for p in enc.parameters())


def test_mlp_shape_and_net():
    enc = MLPEncoder(in_dim=3 * 4 * 4, dim=16)
    out = enc(torch.randn(5, 3, 4, 4))
    assert out.shape == (5, 1, 16)
    assert isinstance(enc.net, torch.nn.Sequential) and enc.dim == 16


def test_mlp_ignores_keep_idx():
    enc = MLPEncoder(in_dim=8, dim=4)
    x = torch.randn(2, 8)
    assert torch.equal(enc(x), enc(x, keep_idx=torch.zeros(2, 1, dtype=torch.long)))
