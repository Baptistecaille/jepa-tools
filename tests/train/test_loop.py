import os
import socket
import warnings

import pytest
import torch
import torch.multiprocessing as mp

from jepa_tools.core.build import build
from jepa_tools.core.spec import RunSpec
from jepa_tools.data import make_data
from jepa_tools.train import loop
from jepa_tools.train.loop import fit

DATA = {"name": "fake_images", "n_train": 64, "n_val": 32, "image_size": 16, "num_classes": 4,
        "batch_size": 16, "seed": 0}  # 4 steps per epoch


def ijepa_spec(**trainer):
    return RunSpec.from_dict(dict(
        data=DATA,
        encoder={"name": "vit", "image_size": 16, "patch_size": 4, "dim": 32, "depth": 1, "heads": 4},
        sampler={"name": "multiblock", "n_targets": 2},
        target={"name": "ema", "momentum": [0.9, 1.0]},
        predictor={"name": "narrow_vit", "dim": 16, "depth": 1, "heads": 4},
        objective={"distance": "l2", "regularizer": "none"},
        trainer={**dict(epochs=3, lr=3e-3, warmup_steps=2, log_every=1, device="cpu"), **trainer},
    ))


def fresh(spec, seed=0):
    torch.manual_seed(seed)
    return build(spec), make_data(spec.data)


class Recorder:
    """Minimal logger: stores every log_metrics call."""

    def __init__(self):
        self.calls, self.hparams = [], None

    def log_metrics(self, metrics, step=None, prefix=""):
        self.calls.append((step, prefix, dict(metrics)))

    def log_hyperparameters(self, params):
        self.hparams = params

    def losses(self):
        return {s: m["loss"] for s, p, m in self.calls if p == "train"}


def test_loss_decreases_and_result_is_floats(tmp_path):
    spec = ijepa_spec()
    module, data = fresh(spec)
    result = fit(module, data, spec.trainer, out_dir=str(tmp_path))
    assert result["steps"] == 12
    assert result["loss_epoch_2"] < result["loss_epoch_0"]
    assert result["loss"] == result["loss_epoch_2"]


def test_bf16_on_cpu_runs(tmp_path):
    spec = ijepa_spec(amp="bf16", epochs=1)
    module, data = fresh(spec)
    assert torch.isfinite(torch.tensor(fit(module, data, spec.trainer, out_dir=str(tmp_path))["loss"]))


def test_grad_clipping_and_weight_decay_schedule(tmp_path):
    spec = ijepa_spec(clip_grad=1.0, weight_decay=0.04, weight_decay_end=0.4, epochs=1)
    module, data = fresh(spec)
    fit(module, data, spec.trainer, out_dir=str(tmp_path))


def test_unknown_trainer_key_is_named(tmp_path):
    spec = ijepa_spec(epohcs=2)
    module, data = fresh(spec)
    with pytest.raises(ValueError, match="epohcs"):
        fit(module, data, spec.trainer, out_dir=str(tmp_path))


def test_no_batches_is_a_clear_error(tmp_path):
    spec = ijepa_spec()
    spec.data["n_train"] = 8  # fewer images than one batch of 16, drop_last
    module, data = fresh(spec)
    with pytest.raises(ValueError, match="batch"):
        fit(module, data, spec.trainer, out_dir=str(tmp_path))


def test_non_finite_loss_stops_the_run(tmp_path, monkeypatch):
    spec = ijepa_spec(epochs=1)
    module, data = fresh(spec)
    monkeypatch.setattr(module, "training_step",
                        lambda b, p: (torch.tensor(float("nan"), requires_grad=True), {}))
    with pytest.raises(FloatingPointError, match="step 1"):
        fit(module, data, spec.trainer, out_dir=str(tmp_path))


def test_logger_receives_metrics_and_hyperparameters(tmp_path):
    spec = ijepa_spec(epochs=1)
    module, data = fresh(spec)
    rec = Recorder()
    fit(module, data, spec.trainer, loggers=rec, out_dir=str(tmp_path))
    assert rec.hparams == module.spec.to_dict()
    assert sorted(rec.losses()) == [1, 2, 3, 4]
    assert {"lr", "loss"} <= set(rec.calls[0][2])


def test_diagnostics_are_logged_and_collapse_warns(tmp_path, monkeypatch):
    spec = ijepa_spec(epochs=1, diag_every=2)
    module, data = fresh(spec)
    rec = Recorder()
    monkeypatch.setattr(loop, "check_collapse", lambda stats, min_std: "possible collapse (test)")
    with pytest.warns(UserWarning, match="possible collapse"):
        fit(module, data, spec.trainer, loggers=rec, out_dir=str(tmp_path))
    diag = [(s, m) for s, p, m in rec.calls if p == "diag"]
    assert [s for s, _ in diag] == [2, 4]
    assert {"std_mean", "effective_rank", "mean_cos"} <= set(diag[0][1])


def test_checkpoints_are_written(tmp_path):
    spec = ijepa_spec(epochs=1, ckpt_every=2)
    module, data = fresh(spec)
    fit(module, data, spec.trainer, out_dir=str(tmp_path))
    assert {"ckpt_000002.pt", "ckpt_000004.pt", "last.pt"} <= set(os.listdir(tmp_path))


def test_resume_gives_the_same_losses_as_an_uninterrupted_run(tmp_path):
    # A: uninterrupted, 12 steps.
    spec = ijepa_spec()
    module, data = fresh(spec)
    rec_a = Recorder()
    fit(module, data, spec.trainer, loggers=rec_a, out_dir=str(tmp_path / "a"))

    # B1: same run stopped after 6 steps (mid-epoch 1), checkpoint saved at step 6.
    spec_b = ijepa_spec(ckpt_every=6, max_steps=6)
    module, data = fresh(spec_b)
    fit(module, data, spec_b.trainer, out_dir=str(tmp_path / "b"))
    assert os.path.exists(tmp_path / "b" / "last.pt")

    # B2: a differently initialised module resumes from that checkpoint.
    spec_c = ijepa_spec()
    module, data = fresh(spec_c, seed=999)
    rec_c = Recorder()
    fit(module, data, spec_c.trainer, loggers=rec_c, resume=str(tmp_path / "b" / "last.pt"),
        out_dir=str(tmp_path / "c"))

    a, c = rec_a.losses(), rec_c.losses()
    assert sorted(c) == list(range(7, 13))
    for s in range(7, 13):
        torch.testing.assert_close(c[s], a[s], rtol=1e-5, atol=1e-6)


# -- DDP smoke test: 2 CPU processes (gloo) -----------------------------------
def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ddp_worker(rank, world, port, out_dir):
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(rank),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    spec = ijepa_spec(epochs=1)
    module, data = fresh(spec)
    result = fit(module, data, spec.trainer, out_dir=out_dir)
    assert result["steps"] == 2  # 4 batches shared between 2 ranks
    weights = torch.cat([p.detach().flatten() for p in module.encoder.parameters()])
    torch.save(weights, os.path.join(out_dir, f"w{rank}.pt"))


@pytest.mark.slow
def test_ddp_two_processes_stay_in_sync(tmp_path):
    mp.spawn(_ddp_worker, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    w0, w1 = torch.load(tmp_path / "w0.pt"), torch.load(tmp_path / "w1.pt")
    torch.testing.assert_close(w0, w1)
