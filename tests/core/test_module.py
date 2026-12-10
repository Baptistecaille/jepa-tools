import copy
import warnings

import pytest
import torch

from jepa_tools.core import registry
from jepa_tools.core.build import build, check_shapes
from jepa_tools.core.module import JEPAModule
from jepa_tools.core.spec import RunSpec


def ijepa_dict(**overrides):
    d = dict(
        encoder={"name": "vit", "image_size": 16, "patch_size": 4, "dim": 32, "depth": 1, "heads": 4},
        sampler={"name": "multiblock", "n_targets": 2},
        target={"name": "ema"},
        predictor={"name": "narrow_vit", "dim": 16, "depth": 1, "heads": 4},
        objective={"distance": "l2", "regularizer": "none"},
    )
    d.update(overrides)
    return d


def images():
    return {"x": torch.randn(2, 3, 16, 16)}


def temporal_dict(regularizer="vicreg", detach=True, **extra):
    return dict(
        encoder={"name": "mlp", "in_dim": 6, "dim": 8},
        sampler={"name": "temporal_pair"},
        target={"name": "shared", "detach": detach},
        predictor={"name": "mlp", "dim": 8},
        objective={"distance": "l2", "regularizer": regularizer},
        **extra,
    )


def pairs():
    return {"x_t": torch.randn(4, 6), "x_t1": torch.randn(4, 6)}


def make(d, batch):
    return build(RunSpec.from_dict(d), example_batch=batch)


def test_ijepa_training_step_and_gradients():
    module = make(ijepa_dict(), images())
    assert isinstance(module, JEPAModule)
    loss, logs = module.training_step(images(), progress=0.0)
    assert torch.isfinite(loss) and set(logs) >= {"loss", "distance", "reg"}
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.encoder.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.predictor.parameters())
    assert all(p.grad is None for p in module.target.encoder.parameters())


def test_build_leaves_module_in_train_mode():
    assert make(ijepa_dict(), images()).training


def test_check_shapes_does_not_consume_rng():
    module = make(ijepa_dict(), images())
    batch = images()  # drawn before saving the state: it consumes RNG itself
    state = torch.get_rng_state()
    check_shapes(module, batch)
    assert torch.equal(state, torch.get_rng_state())


def test_shared_detach_without_regularizer_is_refused():
    with pytest.raises(ValueError, match="allow_collapse_risk"):
        make(temporal_dict(regularizer="none"), pairs())


def test_allow_collapse_risk_builds_with_warning():
    with pytest.warns(UserWarning, match="collapse"):
        module = make(temporal_dict(regularizer="none", allow_collapse_risk=True), pairs())
    loss, _ = module.training_step(pairs(), 0.0)
    assert torch.isfinite(loss)


def test_shared_detach_false_without_regularizer_warns_but_builds():
    with pytest.warns(UserWarning, match="collapse"):
        make(temporal_dict(regularizer="none", detach=False), pairs())


def test_temporal_with_regularizer_builds_silently():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        module = make(temporal_dict(), pairs())
    assert module.objective.has_regularizer


def test_after_step_moves_ema():
    module = make(ijepa_dict(), images())
    before = [p.clone() for p in module.target.encoder.parameters()]
    with torch.no_grad():
        for p in module.encoder.parameters():
            p.add_(1.0)
    module.after_step(progress=0.0)
    assert any(not torch.equal(a, b) for a, b in zip(before, module.target.encoder.parameters()))


def test_eval_encoder_is_the_ema_copy_for_ema_and_online_for_shared():
    assert make(ijepa_dict(), images()).eval_encoder() is not None
    m = make(ijepa_dict(), images())
    assert m.eval_encoder() is m.target.encoder
    t = make(temporal_dict(), pairs())
    assert t.eval_encoder() is t.encoder


def test_save_and_load_roundtrip(tmp_path):
    module = make(ijepa_dict(), images())
    module.save_pretrained(str(tmp_path))
    loaded = JEPAModule.from_pretrained(str(tmp_path), example_batch=images())
    assert loaded.spec == module.spec
    for (k1, v1), (k2, v2) in zip(module.state_dict().items(), loaded.state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
    x = torch.randn(1, 3, 16, 16)
    module.eval(), loaded.eval()
    assert torch.equal(module.eval_encoder()(x), loaded.eval_encoder()(x))


def test_shape_check_names_the_faulty_piece():
    d = ijepa_dict()
    d["predictor"] = {"name": "narrow_vit", "in_dim": 64, "dim": 16, "depth": 1, "heads": 4}
    with pytest.raises(ValueError, match="shape check failed") as exc:
        make(d, images())
    assert "predictor" in str(exc.value)


def test_unknown_parameter_names_the_key():
    d = ijepa_dict()
    d["encoder"] = dict(d["encoder"], dpeth=2)
    with pytest.raises(ValueError, match="dpeth"):
        make(d, images())


def test_missing_name_is_reported():
    d = ijepa_dict()
    d["encoder"] = {"dim": 32}
    with pytest.raises(ValueError, match="encoder"):
        make(d, images())


def test_unknown_piece_lists_available():
    d = ijepa_dict()
    d["encoder"] = dict(d["encoder"], name="vitt")
    with pytest.raises(registry.RegistryError, match="vit"):
        make(d, images())


def test_from_pretrained_does_not_need_the_dataset(tmp_path):
    import json

    module = make(ijepa_dict(), images())
    module.save_pretrained(str(tmp_path))
    cfg = json.loads((tmp_path / "config.json").read_text())
    cfg["data"] = {"name": "cifar10", "root": str(tmp_path / "missing"), "download": False}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    JEPAModule.from_pretrained(str(tmp_path))  # no dataset access, no shape check


def test_ema_targets_are_deterministic_in_train_mode():
    module = make(ijepa_dict(), images())
    module.train()
    plan = module.sampler(images())
    a, b = module.target.encode(plan, module.encoder), module.target.encode(plan, module.encoder)
    torch.testing.assert_close(a, b)
