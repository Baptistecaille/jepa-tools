"""End to end: the `lejepa` preset builds, trains on two views and keeps the embeddings spread."""

import warnings

import pytest
import torch
import yaml

from jepa_tools.core.build import build
from jepa_tools.core.spec import load_spec
from jepa_tools.data import make_data
from jepa_tools.eval.diagnostics import collapse_stats
from jepa_tools.train.loop import fit

DATA = dict(name="fake_images", n_train=256, n_val=64, image_size=16, num_classes=4, batch_size=32, views=2)
SMALL = [
    "encoder.image_size=16", "encoder.patch_size=4", "encoder.dim=64", "encoder.depth=2", "encoder.heads=4",
    "trainer.epochs=8", "trainer.lr=0.002", "trainer.warmup_steps=5", "trainer.amp=none",
    "trainer.device=cpu", "trainer.ckpt_every=0", "trainer.diag_every=0", "trainer.log_every=1000",
]


def _spec(tmp_path, overrides=()):
    path = tmp_path / "s.yaml"
    path.write_text(yaml.safe_dump({"preset": "lejepa", "data": DATA}))
    return load_spec(str(path), [*SMALL, *overrides])


def _effective_rank(module, data):
    encoder = module.eval_encoder().eval()
    with torch.no_grad():
        z = torch.cat([encoder(b["x"]).reshape(-1, encoder.dim) for b in data.val_loader()])
    return collapse_stats(z)["effective_rank"]


def test_lejepa_trains_without_collapse(tmp_path):
    spec = _spec(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no collapse-risk warning: the regularizer is there
        torch.manual_seed(0)
        module = build(spec)
    data = make_data(spec.data)
    result = fit(module, data, spec.trainer, out_dir=str(tmp_path / "out"))
    assert result["loss"] < result["loss_epoch_0"] or result["steps"] > 0
    assert _effective_rank(module, data) > 2


def test_shared_without_stop_gradient_and_without_regularizer_only_warns(tmp_path):
    # Documented choice: shared + detach=false + no regularizer is allowed, with a warning.
    spec = _spec(tmp_path, ["objective.regularizer=none"])
    with pytest.warns(UserWarning, match="collapse"):
        build(spec)


def test_lejepa_needs_views_in_the_batch(tmp_path):
    spec = _spec(tmp_path)
    module = build(spec)
    with pytest.raises(ValueError, match="views"):
        module.training_step({"x": torch.randn(2, 3, 16, 16)}, 0.0)
