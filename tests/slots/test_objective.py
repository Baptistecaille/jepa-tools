import pytest
import torch

from jepa_tools.core.registry import RegistryError
from jepa_tools.core.types import StepOutputs
from jepa_tools.slots.objective import Objective
from jepa_tools.slots.objective.distances import Cosine, L2, SmoothL1
from jepa_tools.slots.objective.regularizers import NoRegularizer, VICReg


def make_out(pred=None, target=None, emb=None):
    g = torch.Generator().manual_seed(0)
    return StepOutputs(
        pred=torch.randn(2, 5, 8, generator=g) if pred is None else pred,
        target=torch.randn(2, 5, 8, generator=g) if target is None else target,
        emb=torch.randn(2, 7, 8, generator=g) if emb is None else emb,
        progress=0.0,
    )


def test_l2_zero_when_equal():
    x = torch.randn(2, 5, 8)
    assert L2()(x, x) == 0


def test_cosine_colinear_and_opposite():
    x = torch.randn(2, 5, 8)
    assert Cosine()(x, 3 * x) == pytest.approx(0.0, abs=1e-6)
    assert Cosine()(x, -x) == pytest.approx(2.0, abs=1e-6)


def test_smooth_l1_positive_and_differentiable():
    pred = torch.randn(2, 5, 8, requires_grad=True)
    loss = SmoothL1()(pred, torch.randn(2, 5, 8))
    assert loss > 0
    loss.backward()
    assert pred.grad is not None


def test_distances_return_tensors_not_floats():
    x, y = torch.randn(2, 5, 8), torch.randn(2, 5, 8)
    for d in (L2(), SmoothL1(), Cosine()):
        assert isinstance(d(x, y), torch.Tensor) and d(x, y).dim() == 0


def test_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape"):
        L2()(torch.zeros(2, 5, 8), torch.zeros(2, 4, 8))


def test_vicreg_larger_on_constant_than_noise():
    const = make_out(emb=torch.ones(4, 6, 16))
    noise = make_out(emb=torch.randn(4, 6, 16))
    assert VICReg()(const) > VICReg()(noise)


def test_vicreg_finite_with_single_embedding():
    out = make_out(emb=torch.randn(1, 1, 8))
    val = VICReg()(out)
    assert torch.isfinite(val)


def test_vicreg_differentiable():
    emb = torch.randn(4, 3, 8, requires_grad=True)
    VICReg()(make_out(emb=emb)).backward()
    assert emb.grad is not None


def test_no_regularizer_is_zero_scalar():
    val = NoRegularizer()(make_out())
    assert val.dim() == 0 and val.item() == 0.0


def test_objective_combines_weights():
    out = make_out()
    obj = Objective("l2", "vicreg", distance_weight=2.0, reg_weight=0.5)
    loss, logs = obj(out)
    assert set(logs) == {"loss", "distance", "reg"}
    assert all(isinstance(v, float) for v in logs.values())
    assert loss.item() == pytest.approx(2.0 * logs["distance"] + 0.5 * logs["reg"], abs=1e-5)


def test_objective_backward():
    pred = torch.randn(2, 5, 8, requires_grad=True)
    loss, _ = Objective("l2", "vicreg")(make_out(pred=pred))
    loss.backward()
    assert pred.grad is not None


def test_has_regularizer():
    assert Objective("l2", "none").has_regularizer is False
    assert Objective("l2", "vicreg").has_regularizer is True


def test_unknown_distance_lists_available():
    with pytest.raises(RegistryError, match="l2"):
        Objective("l3")
