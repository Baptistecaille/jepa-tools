import torch

from jepa_tools.core import registry
from jepa_tools.core.types import StepOutputs
from jepa_tools.slots.objective.sigreg import SIGReg


def stat(z: torch.Tensor, **kwargs) -> torch.Tensor:
    # emb is (B, N, D): a (M, D) matrix is the same thing with B = 1.
    return SIGReg(**kwargs)(StepOutputs(pred=z, target=z, emb=z[None], progress=0.0))


def test_gaussian_is_smaller_than_degenerate_embeddings():
    torch.manual_seed(0)
    z = torch.randn(2048, 64)
    base = stat(z)
    assert base < stat(z * 0.01)  # collapsed scale
    assert base < stat(torch.ones(2048, 64))  # constant
    assert base < stat(torch.randn(2048, 1) @ torch.randn(1, 64))  # rank one


def test_finite_with_a_minimal_batch():
    for shape in [(2, 8), (1, 8)]:
        assert torch.isfinite(stat(torch.randn(*shape)))


def test_gradient_flows_to_the_embeddings():
    z = torch.randn(32, 8, requires_grad=True)
    stat(z).backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_pushes_a_collapsed_embedding_apart():
    torch.manual_seed(0)
    z = (0.01 * torch.randn(256, 8)).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=0.05)
    for _ in range(100):
        opt.zero_grad()
        stat(z).backward()
        opt.step()
    assert z.detach().std(0).mean() > 0.5  # started at 0.01


def test_slices_change_at_every_call_but_follow_the_global_rng():
    z = torch.randn(64, 8)
    s = SIGReg()
    out = StepOutputs(pred=z, target=z, emb=z[None], progress=0.0)
    torch.manual_seed(1)
    a, b = s(out), s(out)
    torch.manual_seed(1)
    assert torch.equal(s(out), a) and not torch.equal(a, b)


def test_bad_arguments_are_rejected():
    for kwargs in ({"num_slices": 0}, {"t_max": 0.0}, {"n_points": 1}):
        try:
            SIGReg(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"{kwargs} should be rejected")


def test_sigreg_is_a_single_file():
    # Importing the slots package is enough: no explicit import of the file.
    import jepa_tools.slots  # noqa: F401

    assert "sigreg" in registry.names("regularizer")
    assert registry.get("regularizer", "sigreg").__module__ == "jepa_tools.slots.objective.sigreg"
