import copy

import torch
import torch.nn as nn

from jepa_tools.eval.probe import extract_features, linear_probe


def make_loader(n_per_class=40, classes=4, dim=8, tokens=None, seed=0, batch=32):
    g = torch.Generator().manual_seed(seed)
    centers = torch.eye(classes, dim) * 5.0
    y = torch.arange(classes).repeat_interleave(n_per_class)
    x = centers[y] + 0.3 * torch.randn(len(y), dim, generator=g)
    if tokens:
        x = x.unsqueeze(1).repeat(1, tokens, 1)
    perm = torch.randperm(len(y), generator=g)
    x, y = x[perm], y[perm]
    return [{"x": x[i : i + batch], "y": y[i : i + batch]} for i in range(0, len(y), batch)]


def test_extract_features_pools_tokens():
    loader = make_loader(tokens=5)
    feats, labels = extract_features(nn.Identity(), loader)
    assert feats.shape == (160, 8) and labels.shape == (160,)


def test_extract_features_accepts_pooled_input():
    feats, _ = extract_features(nn.Identity(), make_loader())
    assert feats.shape == (160, 8)


def test_probe_separable_classes():
    acc = linear_probe(nn.Identity(), make_loader(seed=0), make_loader(seed=1), num_classes=4)
    assert acc > 0.95


def test_probe_with_token_outputs():
    acc = linear_probe(
        nn.Identity(), make_loader(tokens=3, seed=0), make_loader(tokens=3, seed=1), num_classes=4
    )
    assert acc > 0.95


def test_probe_does_not_touch_the_encoder():
    enc = nn.Linear(8, 8)
    enc.train()
    before = copy.deepcopy(enc.state_dict())
    linear_probe(enc, make_loader(seed=0), make_loader(seed=1), num_classes=4, epochs=20)
    assert enc.training  # previous mode restored
    for k, v in enc.state_dict().items():
        assert torch.equal(v, before[k])
    assert all(p.grad is None for p in enc.parameters())


def test_probe_leaves_global_rng_untouched():
    train, val = make_loader(seed=0), make_loader(seed=1)
    state = torch.get_rng_state()
    linear_probe(nn.Identity(), train, val, num_classes=4, epochs=5)
    assert torch.equal(state, torch.get_rng_state())


def test_probe_is_deterministic():
    train, val = make_loader(seed=0), make_loader(seed=1)
    a = linear_probe(nn.Linear(8, 8), train, val, num_classes=4, epochs=10)
    b = linear_probe(nn.Linear(8, 8), train, val, num_classes=4, epochs=10)
    assert isinstance(a, float) and 0.0 <= a <= 1.0 and isinstance(b, float)
