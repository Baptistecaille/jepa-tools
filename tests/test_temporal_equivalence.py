"""The `temporal` preset reproduces the legacy `jepa.models.JEPA` numerically."""

import copy

import pytest
import torch
import torch.nn.functional as F
import yaml

from jepa.models import JEPA as LegacyJEPA
from jepa_tools.core.build import build
from jepa_tools.core.spec import load_spec
from jepa_tools.data import make_data
from jepa_tools.slots.objective.regularizers import VICReg
from jepa_tools.core.types import StepOutputs

DATA = {"name": "toy_temporal", "n_train": 64, "n_val": 32, "dim": 16, "num_classes": 4, "batch_size": 8}


def _module(tmp_path, objective=None, allow_collapse_risk=False):
    spec_dict = {"preset": "temporal", "data": DATA, "allow_collapse_risk": allow_collapse_risk}
    if objective:
        spec_dict["objective"] = objective
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump(spec_dict))
    torch.manual_seed(0)
    return build(load_spec(str(path))), make_data(DATA).example_batch(batch_size=8)


def test_matches_legacy_jepa(tmp_path):
    module, batch = _module(tmp_path, {"distance": "l2", "regularizer": "none"}, allow_collapse_risk=True)
    # Legacy model built on deep copies of the very same Sequentials.
    legacy = LegacyJEPA(copy.deepcopy(module.encoder.net), copy.deepcopy(module.predictor.net))
    pred_old, target_old = legacy(batch["x_t"], batch["x_t1"])

    plan = module.sampler(batch)
    emb = module.encoder(plan.ctx_inputs, plan.ctx_idx)
    with torch.no_grad():
        target_new = module.target.encode(plan, module.encoder)
    pred_new = module.predictor(emb, plan.ctx_idx, plan.tgt_idx)

    # New tensors are (B, 1, D): legacy flattens everything above 2D.
    torch.testing.assert_close(pred_new.flatten(1), pred_old, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(target_new.flatten(1), target_old, rtol=1e-6, atol=1e-6)

    loss, _ = module.training_step(batch, 0.0)
    torch.testing.assert_close(loss, F.mse_loss(pred_old, target_old), rtol=1e-6, atol=1e-6)


def test_vicreg_loss_is_mse_plus_weighted_regularizer(tmp_path):
    module, batch = _module(tmp_path, {"distance": "l2", "regularizer": "vicreg", "reg_weight": 0.5})
    loss, logs = module.training_step(batch, 0.0)

    plan = module.sampler(batch)
    emb = module.encoder(plan.ctx_inputs, plan.ctx_idx)
    with torch.no_grad():
        target = module.target.encode(plan, module.encoder)
    pred = module.predictor(emb, plan.ctx_idx, plan.tgt_idx)
    mse = F.mse_loss(pred, target)
    reg = VICReg()(StepOutputs(pred=pred, target=target, emb=emb, progress=0.0))
    torch.testing.assert_close(loss, mse + 0.5 * reg, rtol=1e-5, atol=1e-6)
    assert logs["distance"] == pytest.approx(float(mse.detach()), rel=1e-5)


def test_temporal_preset_requires_a_regularizer(tmp_path):
    with pytest.raises(ValueError, match="allow_collapse_risk"):
        _module(tmp_path, {"distance": "l2", "regularizer": "none"})


def test_temporal_preset_trains_without_collapse(tmp_path):
    import json

    from jepa_tools.cli import main

    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({"preset": "temporal", "data": DATA | {"n_train": 256}}))
    out = tmp_path / "out"
    torch.manual_seed(0)
    main([str(path), "trainer.epochs=20", "trainer.device=cpu", "trainer.ckpt_every=0",
          "trainer.diag_every=0", "trainer.log_every=1000", "--out-dir", str(out)])
    metrics = json.loads((out / "metrics.json").read_text())
    # Chance is 0.25 with 4 classes; VICReg keeps the embedding from collapsing.
    assert metrics["probe_acc"] > 0.6, metrics
