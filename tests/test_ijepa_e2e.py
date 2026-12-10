"""End to end: the `ijepa` preset trains through the CLI and its encoder beats a random one."""

import json

import pytest
import torch
import yaml

from jepa_tools.cli import main
from jepa_tools.core.build import build
from jepa_tools.core.spec import load_spec
from jepa_tools.data import make_data
from jepa_tools.eval.probe import linear_probe

DATA = dict(name="fake_images", n_train=512, n_val=256, image_size=16, num_classes=4, batch_size=32, seed=0)
SMALL = [
    "encoder.image_size=16", "encoder.patch_size=4", "encoder.dim=64", "encoder.depth=2", "encoder.heads=4",
    "predictor.dim=32", "predictor.depth=1", "predictor.heads=4",
    "trainer.lr=0.002", "trainer.warmup_steps=10", "trainer.amp=none", "trainer.device=cpu",
    "trainer.ckpt_every=0", "trainer.diag_every=0", "trainer.log_every=1000", "trainer.clip_grad=1.0",
]


def _write_spec(tmp_path):
    path = tmp_path / "spec.yaml"
    path.write_text(yaml.safe_dump({"preset": "ijepa", "data": DATA}))
    return str(path)


@pytest.mark.slow
def test_ijepa_probe_beats_random(tmp_path):
    spec_path = _write_spec(tmp_path)
    out = tmp_path / "out"
    torch.manual_seed(0)
    assert main([spec_path, *SMALL, "trainer.epochs=100", "--out-dir", str(out)]) == 0
    trained = json.loads((out / "metrics.json").read_text())["probe_acc"]
    assert (out / "final" / "config.json").exists()

    # Same architecture, never trained.
    spec = load_spec(spec_path, SMALL)
    torch.manual_seed(100)
    module, data = build(spec), make_data(spec.data)
    random_acc = linear_probe(module.eval_encoder(), data.train_loader(0), data.val_loader(), data.num_classes)
    assert trained > random_acc + 0.05, (trained, random_acc)


def test_cli_unknown_key(tmp_path):
    with pytest.raises(ValueError, match="dpeth"):
        main([_write_spec(tmp_path), "encoder.dpeth=6", "--out-dir", str(tmp_path / "o")])


def test_cli_accepts_options_between_overrides_and_seed(tmp_path):
    out = tmp_path / "out"
    args = [_write_spec(tmp_path), "trainer.epochs=1", "--out-dir", str(out), *SMALL[:5], "trainer.seed=0",
            *SMALL[5:], "trainer.max_steps=2"]
    assert main(args) == 0
    assert json.loads((out / "metrics.json").read_text())["steps"] == 2
