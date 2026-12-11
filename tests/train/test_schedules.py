import pytest

from jepa_tools.train.schedules import cosine_with_warmup, momentum_at


def test_momentum_linear():
    assert momentum_at(0.0, 0.996, 1.0) == pytest.approx(0.996)
    assert momentum_at(0.5, 0.996, 1.0) == pytest.approx(0.998)
    assert momentum_at(1.0, 0.996, 1.0) == pytest.approx(1.0)


def test_momentum_clamps_progress():
    assert momentum_at(-1.0, 0.9, 1.0) == pytest.approx(0.9)
    assert momentum_at(2.0, 0.9, 1.0) == pytest.approx(1.0)


def test_warmup_starts_at_zero_and_reaches_base():
    assert cosine_with_warmup(0, 100, 10, 1.0) == 0.0
    assert cosine_with_warmup(5, 100, 10, 1.0) == pytest.approx(0.5)
    assert cosine_with_warmup(10, 100, 10, 1.0) == pytest.approx(1.0)


def test_cosine_decays_to_final():
    assert cosine_with_warmup(100, 100, 10, 1.0, final=0.1) == pytest.approx(0.1)
    mid = cosine_with_warmup(55, 100, 10, 1.0, final=0.0)
    assert mid == pytest.approx(0.5, abs=1e-6)


def test_no_warmup_and_degenerate_total():
    assert cosine_with_warmup(0, 100, 0, 2.0) == pytest.approx(2.0)
    assert cosine_with_warmup(5, 5, 5, 1.0) == pytest.approx(1.0)  # warmup == total
