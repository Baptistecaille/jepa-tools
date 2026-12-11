import torch

from jepa_tools.eval.diagnostics import check_collapse, collapse_stats


def test_noise_is_healthy():
    torch.manual_seed(0)
    stats = collapse_stats(torch.randn(512, 32))
    assert set(stats) == {"std_mean", "effective_rank", "mean_cos"}
    assert stats["effective_rank"] > 25
    assert abs(stats["std_mean"] - 1.0) < 0.1
    assert abs(stats["mean_cos"]) < 0.1
    assert check_collapse(stats) is None


def test_constant_matrix_is_collapsed():
    stats = collapse_stats(torch.ones(64, 16) * 3.0)
    assert stats["std_mean"] < 1e-6
    assert stats["effective_rank"] == 0.0  # nothing left after centering
    assert stats["mean_cos"] > 0.99
    message = check_collapse(stats)
    assert message is not None and "collapse" in message.lower()


def test_rank_one_matrix():
    torch.manual_seed(0)
    u = torch.rand(128, 1) + 1.0  # positive so every row points the same way
    v = torch.randn(1, 16)
    stats = collapse_stats(u @ v)
    assert stats["effective_rank"] < 1.5
    assert stats["mean_cos"] > 0.9


def test_check_collapse_threshold():
    stats = {"std_mean": 0.005, "effective_rank": 3.0, "mean_cos": 0.1}
    assert check_collapse(stats, min_std=0.01) is not None
    assert check_collapse(stats, min_std=0.001) is None


def test_single_sample_does_not_crash():
    stats = collapse_stats(torch.randn(1, 8))
    assert all(isinstance(v, float) for v in stats.values())


def test_accepts_bf16_and_ignores_gradients():
    z = torch.randn(64, 8, requires_grad=True)
    stats = collapse_stats(z.to(torch.bfloat16))
    assert all(isinstance(v, float) for v in stats.values())
    collapse_stats(z)
    assert z.grad is None


def test_large_input_is_subsampled_for_cosine():
    stats = collapse_stats(torch.randn(6000, 16))
    assert stats["effective_rank"] > 12
