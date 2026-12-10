import sys

import pytest
import torch

from jepa_tools.core.build import build
from jepa_tools.core.spec import RunSpec
from jepa_tools.data import make_data

FAKE = {"name": "fake_images", "n_train": 64, "n_val": 32, "image_size": 16, "num_classes": 4,
        "batch_size": 16, "seed": 0}


def test_fake_images_shapes_and_dtypes():
    data = make_data(FAKE)
    batch = next(iter(data.train_loader()))
    assert batch["x"].shape == (16, 3, 16, 16) and batch["x"].dtype == torch.float32
    assert batch["y"].shape == (16,) and batch["y"].dtype == torch.long
    assert data.num_classes == 4
    assert sum(b["x"].shape[0] for b in data.val_loader()) == 32


def test_fake_images_reproducible_with_same_seed():
    a, b = make_data(FAKE), make_data(FAKE)
    xa, xb = next(iter(a.train_loader()))["x"], next(iter(b.train_loader()))["x"]
    assert torch.equal(xa, xb)
    c = make_data(dict(FAKE, seed=1))
    assert not torch.equal(xa, next(iter(c.train_loader()))["x"])


def test_epoch_changes_order_but_is_reproducible():
    data = make_data(FAKE)
    y0 = torch.cat([b["y"] for b in data.train_loader(epoch=0)])
    y0_again = torch.cat([b["y"] for b in data.train_loader(epoch=0)])
    y1 = torch.cat([b["y"] for b in data.train_loader(epoch=1)])
    assert torch.equal(y0, y0_again) and not torch.equal(y0, y1)


def test_loaders_do_not_touch_global_rng():
    data = make_data(FAKE)
    state = torch.get_rng_state()
    list(data.train_loader()), list(data.val_loader()), data.example_batch()
    assert torch.equal(state, torch.get_rng_state())


def test_train_loader_has_length_and_no_tiny_last_batch():
    data = make_data(dict(FAKE, n_train=70, batch_size=16))
    loader = data.train_loader()
    assert len(loader) == 4  # drop_last: 70 // 16
    assert all(b["x"].shape[0] == 16 for b in loader)


def test_classes_are_distinguishable():
    # Class = grating orientation: mean images are ~equal, but the gradient energy along
    # x vs y differs between classes, otherwise no encoder could learn anything.
    data = make_data(dict(FAKE, n_train=256))
    x = torch.cat([b["x"] for b in data.train_loader()])
    y = torch.cat([b["y"] for b in data.train_loader()])
    gx = (x[..., :, 1:] - x[..., :, :-1]).pow(2).mean((1, 2, 3))
    gy = (x[..., 1:, :] - x[..., :-1, :]).pow(2).mean((1, 2, 3))
    per_class = torch.stack([(gx - gy)[y == c].mean() for c in range(4)])
    assert per_class.max() - per_class.min() > 0.2


def test_example_batch():
    batch = make_data(FAKE).example_batch()
    assert batch["x"].shape == (2, 3, 16, 16)
    assert make_data(FAKE).example_batch(batch_size=5)["x"].shape[0] == 5


def test_unknown_dataset_lists_available():
    with pytest.raises(ValueError, match="fake_images"):
        make_data({"name": "mnistt"})


def test_missing_name_and_unknown_parameter():
    with pytest.raises(ValueError, match="name"):
        make_data({"image_size": 16})
    with pytest.raises(ValueError, match="n_trian"):
        make_data(dict(FAKE, n_trian=3))


def test_cifar10_without_torchvision(monkeypatch):
    monkeypatch.setitem(sys.modules, "torchvision", None)  # makes `import torchvision` fail
    monkeypatch.delitem(sys.modules, "torchvision.datasets", raising=False)
    with pytest.raises(ImportError, match="vision"):
        make_data({"name": "cifar10", "root": "/nonexistent"})


def test_cifar10_missing_files_mentions_download(tmp_path):
    pytest.importorskip("torchvision")
    with pytest.raises(ValueError, match="download"):
        make_data({"name": "cifar10", "root": str(tmp_path / "none")})


def test_build_takes_example_batch_from_data_spec():
    spec = RunSpec.from_dict(dict(
        data=FAKE,
        encoder={"name": "vit", "image_size": 16, "patch_size": 4, "dim": 32, "depth": 1, "heads": 4},
        sampler={"name": "multiblock", "n_targets": 2},
        target={"name": "ema"},
        predictor={"name": "narrow_vit", "dim": 16, "depth": 1, "heads": 4},
        objective={"distance": "l2", "regularizer": "none"},
    ))
    module = build(spec)  # no example_batch passed: the shape check uses the data spec
    loss, _ = module.training_step(make_data(FAKE).example_batch(4), 0.0)
    assert torch.isfinite(loss)


def test_build_shape_check_uses_data_spec_to_catch_mismatch():
    spec = RunSpec.from_dict(dict(
        data=dict(FAKE, image_size=32),  # data is 32x32 but the encoder expects 16x16
        encoder={"name": "vit", "image_size": 16, "patch_size": 4, "dim": 32, "depth": 1, "heads": 4},
        sampler={"name": "multiblock"},
        target={"name": "ema"},
        predictor={"name": "narrow_vit", "dim": 16, "depth": 1, "heads": 4},
        objective={"distance": "l2", "regularizer": "none"},
    ))
    with pytest.raises(ValueError, match="shape check failed in encoder"):
        build(spec)


def test_views_are_extra_augmented_copies():
    data = make_data(dict(FAKE, views=2))
    batch = next(iter(data.train_loader()))
    assert len(batch["views"]) == 2 and batch["views"][0].shape == batch["x"].shape
    assert not torch.equal(batch["views"][0], batch["views"][1])
    again = next(iter(make_data(dict(FAKE, views=2)).train_loader()))
    assert torch.equal(batch["views"][0], again["views"][0])  # deterministic
    assert "views" not in next(iter(data.val_loader()))
    assert len(data.example_batch()["views"]) == 2
    assert "views" not in make_data(FAKE).example_batch()
