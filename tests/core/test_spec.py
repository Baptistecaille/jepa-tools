import pytest
from jepa_tools.core.spec import RunSpec, load_spec

def test_roundtrip():
    s = RunSpec(encoder={"depth": 2}, allow_collapse_risk=True)
    assert RunSpec.from_dict(s.to_dict()) == s

def test_override_nested():
    s = load_spec({"encoder": {"depth": 12}}, ["encoder.depth=6"])
    assert s.encoder["depth"] == 6 and isinstance(s.encoder["depth"], int)

def test_unknown_top_level_key_names_it():
    with pytest.raises(ValueError, match="sampelr"):
        load_spec({"sampelr": {}})

def test_unknown_override_path_names_it():
    with pytest.raises(ValueError, match="dpeth"):
        load_spec({"encoder": {"depth": 12}}, ["encoder.dpeth=6"])

def test_user_spec_beats_preset(tmp_path):
    (tmp_path / "p.yaml").write_text("encoder: {depth: 12, dim: 8}\ntrainer: {lr: 0.1}\n")
    s = load_spec({"preset": "p", "encoder": {"depth": 2}}, preset_dir=tmp_path)
    assert s.encoder == {"depth": 2, "dim": 8} and s.trainer == {"lr": 0.1}

def test_source_dict_not_mutated():
    d = {"encoder": {"depth": 1}}
    load_spec(d, ["encoder.depth=3"])
    assert d == {"encoder": {"depth": 1}}


def test_exponent_without_dot_is_a_float():
    spec = load_spec({"preset": "ijepa"}, ["trainer.lr=1e-3", "trainer.weight_decay=5e-2"])
    assert spec.trainer["lr"] == 1e-3 and spec.trainer["weight_decay"] == 5e-2


def test_changing_a_slot_name_drops_the_preset_parameters():
    spec = load_spec({"preset": "ijepa", "target": {"name": "shared"}}, ["predictor.name=identity"])
    assert spec.target == {"name": "shared"} and spec.predictor == {"name": "identity"}


def test_empty_preset_is_rejected(tmp_path):
    (tmp_path / "blank.yaml").write_text("")
    with pytest.raises(ValueError, match="empty"):
        load_spec({"preset": "blank"}, preset_dir=tmp_path)


def test_changing_the_regularizer_drops_the_old_regularizer_parameters():
    # lejepa carries sigreg's num_slices: it must not reach another regularizer.
    assert "num_slices" not in load_spec({"preset": "lejepa"}, ["objective.regularizer=none"]).objective
    spec = load_spec({"preset": "lejepa", "objective": {"regularizer": "vicreg"}})
    assert "num_slices" not in spec.objective and spec.objective["reg_weight"] == 0.02
