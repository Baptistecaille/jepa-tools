"""The legacy `jepa` package is gone; presets use a single `logging.wandb` convention."""

import importlib.util
from pathlib import Path

import pytest
import yaml

import jepa_tools

ROOT = Path(__file__).resolve().parent.parent


def test_legacy_package_gone():
    assert importlib.util.find_spec("jepa") is None
    assert not (ROOT / "old_structure").exists()


def test_no_wandb_key_conflict():
    for path in (Path(jepa_tools.__file__).parent / "presets").glob("*.yaml"):
        assert "wandb" not in (yaml.safe_load(path.read_text()) or {}), f"{path.name}: use logging.wandb"


@pytest.mark.parametrize("example", sorted((ROOT / "examples").glob("*.yaml")), ids=lambda p: p.name)
def test_examples_run(example, tmp_path):
    from jepa_tools.cli import main

    assert main([str(example), "trainer.epochs=1", "trainer.max_steps=2", "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "metrics.json").exists()
