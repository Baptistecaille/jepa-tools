"""Every registered piece must honour the slot contract on a mini-batch.

Adding a piece without a ``DEFAULTS`` entry fails ``test_every_piece_has_conformance_defaults``:
that is the reminder to give it a conformance check.
"""

import pytest
import torch

from jepa_tools.core import registry
from jepa_tools.core.types import Plan, StepOutputs
from jepa_tools.slots import discover

discover()

B, N, D = 2, 16, 32  # mini-batch: 2 samples, a 4x4 grid of tokens, embedding size 32

# Constructor kwargs of each piece (targets additionally receive the online encoder).
DEFAULTS: dict[tuple[str, str], dict] = {
    ("sampler", "multiblock"): {"grid": (4, 4)},
    ("sampler", "multiview"): {},
    ("sampler", "temporal_pair"): {},
    ("encoder", "vit"): {"image_size": 16, "patch_size": 4, "dim": D, "depth": 1, "heads": 2},
    ("encoder", "mlp"): {"in_dim": 3 * 4 * 4, "dim": D},
    ("target", "ema"): {},
    ("target", "shared"): {},
    ("target", "frozen"): {},
    ("predictor", "identity"): {},
    ("predictor", "mlp"): {"dim": D},
    ("predictor", "narrow_vit"): {"in_dim": D, "dim": D, "depth": 1, "num_tokens": N, "heads": 2},
    ("distance", "l2"): {},
    ("distance", "cosine"): {},
    ("distance", "smooth_l1"): {},
    ("regularizer", "none"): {},
    ("regularizer", "vicreg"): {},
    ("regularizer", "sigreg"): {"num_slices": 8},
}

PIECES = [(kind, name) for kind in registry.KINDS for name in registry.names(kind)]


def _build(kind: str, name: str, **extra):
    return registry.get(kind, name)(**extra, **DEFAULTS[(kind, name)])


def _images(side: int = 16) -> torch.Tensor:
    return torch.randn(B, 3, side, side)


def _vit() -> torch.nn.Module:
    return _build("encoder", "vit")


def _idx(n: int) -> torch.Tensor:
    return torch.stack([torch.randperm(N)[:n].sort().values for _ in range(B)])


def test_every_piece_has_conformance_defaults():
    missing = [p for p in PIECES if p not in DEFAULTS]
    assert not missing, f"registered without a conformance entry in DEFAULTS: {missing}"
    stale = [p for p in DEFAULTS if p not in PIECES]
    assert not stale, f"DEFAULTS lists pieces that are not registered: {stale}"


@pytest.mark.parametrize("name", registry.names("sampler"))
def test_sampler_returns_a_valid_plan(name):
    batch = {
        "multiblock": {"x": _images()},
        "multiview": {"views": [_images(), _images()]},
        "temporal_pair": {"x_t": torch.randn(B, 3, 4, 4), "x_t1": torch.randn(B, 3, 4, 4)},
    }[name]
    plan = _build("sampler", name)(batch)
    assert isinstance(plan, Plan)
    for idx in (plan.ctx_idx, plan.tgt_idx):
        if idx is not None:
            assert idx.dim() == 2 and idx.shape[0] == B and idx.shape[1] > 0


@pytest.mark.parametrize("name", registry.names("encoder"))
def test_encoder_output_shape_with_and_without_keep_idx(name):
    enc = _build("encoder", name)
    x = _images() if name == "vit" else torch.randn(B, 3, 4, 4)
    full = enc(x)
    n_full = N if name == "vit" else 1
    assert full.shape == (B, n_full, D) and torch.isfinite(full).all()
    keep = _idx(5) if name == "vit" else None
    kept = enc(x, keep_idx=keep)
    assert kept.shape == (B, 5 if name == "vit" else 1, D) and torch.isfinite(kept).all()


@pytest.mark.parametrize("name", registry.names("target"))
def test_target_encodes_the_selected_tokens(name):
    online = _vit()
    target = registry.get("target", name)(online, **DEFAULTS[("target", name)])
    plan = Plan(_images(), _images(), ctx_idx=_idx(6), tgt_idx=_idx(4))
    out = target.encode(plan, online)
    assert out.shape == (B, 4, D) and torch.isfinite(out).all()
    assert isinstance(target.eval_encoder(), torch.nn.Module)
    target.update(0.5)  # must never raise, even when it does nothing


@pytest.mark.parametrize("name", registry.names("predictor"))
def test_predictor_output_shape(name):
    pred = _build("predictor", name)
    ctx = torch.randn(B, 4, D)
    out = pred(ctx, ctx_idx=_idx(4), tgt_idx=_idx(4))
    assert out.shape == (B, 4, D) and torch.isfinite(out).all()


@pytest.mark.parametrize("name", registry.names("distance"))
def test_distance_is_a_finite_scalar(name):
    d = _build("distance", name)
    value = d(torch.randn(B, 4, D), torch.randn(B, 4, D))
    assert value.dim() == 0 and torch.isfinite(value)


@pytest.mark.parametrize("name", registry.names("regularizer"))
def test_regularizer_is_a_finite_scalar(name):
    reg = _build("regularizer", name)
    out = StepOutputs(pred=torch.randn(B, N, D), target=torch.randn(B, N, D), emb=torch.randn(B, N, D), progress=0.5)
    value = reg(out)
    assert torch.as_tensor(value).dim() == 0 and torch.isfinite(torch.as_tensor(value))
    assert isinstance(reg.active, bool)
