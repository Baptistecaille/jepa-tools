import os

import torch

from jepa_tools.core.build import build
from jepa_tools.core.spec import RunSpec
from jepa_tools.train.checkpoint import load_checkpoint, save_checkpoint
from jepa_tools.train.dist import cleanup_dist, setup_dist

SPEC = dict(
    encoder={"name": "mlp", "in_dim": 6, "dim": 8},
    sampler={"name": "temporal_pair"},
    target={"name": "shared", "detach": True},
    predictor={"name": "mlp", "dim": 8},
    objective={"distance": "l2", "regularizer": "vicreg"},
)


def make():
    torch.manual_seed(0)
    return build(RunSpec.from_dict(SPEC))


def step(module, opt):
    batch = {"x_t": torch.randn(4, 6), "x_t1": torch.randn(4, 6)}
    loss, _ = module.training_step(batch, 0.0)
    opt.zero_grad()
    loss.backward()
    opt.step()


def test_roundtrip_restores_everything(tmp_path):
    module = make()
    opt = torch.optim.AdamW(module.parameters(), lr=1e-2)
    step(module, opt)
    path = str(tmp_path / "ck.pt")
    save_checkpoint(path, module, opt, step=7)
    expected_next = torch.rand(3)  # what the RNG yields right after saving

    other = make()
    other_opt = torch.optim.AdamW(other.parameters(), lr=1e-2)
    torch.manual_seed(123)  # scramble the RNG
    assert load_checkpoint(path, other, other_opt) == 7
    assert torch.equal(torch.rand(3), expected_next)  # RNG restored
    for (k, a), (_, b) in zip(module.state_dict().items(), other.state_dict().items()):
        assert torch.equal(a, b), k
    assert other_opt.state_dict()["state"].keys() == opt.state_dict()["state"].keys()


def test_checkpoint_contains_the_spec_and_leaves_no_temp_file(tmp_path):
    module = make()
    opt = torch.optim.AdamW(module.parameters())
    path = str(tmp_path / "ck.pt")
    save_checkpoint(path, module, opt, step=1)
    payload = torch.load(path, weights_only=False)
    assert payload["spec"] == module.spec.to_dict() and payload["step"] == 1
    assert os.listdir(tmp_path) == ["ck.pt"]


def test_save_creates_missing_directories(tmp_path):
    module = make()
    path = str(tmp_path / "a" / "b" / "ck.pt")
    save_checkpoint(path, module, torch.optim.AdamW(module.parameters()), step=0)
    assert os.path.exists(path)


def test_setup_dist_outside_torchrun(monkeypatch):
    for var in ("WORLD_SIZE", "RANK", "LOCAL_RANK"):
        monkeypatch.delenv(var, raising=False)
    assert setup_dist() == (0, 1)
    cleanup_dist()  # no-op, must not raise
