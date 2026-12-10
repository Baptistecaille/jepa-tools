import torch
import torch.nn as nn

from jepa_tools.core import registry
from jepa_tools.core.types import Plan
from jepa_tools.slots.target.target import EMATarget, FrozenTarget, SharedTarget


class TinyEnc(nn.Module):
    """(B, N, 4) -> (B, N, 8); stands in for any encoder."""

    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(4, 8)

    def forward(self, x, keep_idx=None):
        return self.lin(x)


def make_plan(tgt_idx=None, b=2, n=6):
    ctx = torch.randn(b, n, 4)
    tgt = torch.randn(b, n, 4)
    return Plan(ctx_inputs=ctx, tgt_inputs=tgt, ctx_idx=None, tgt_idx=tgt_idx)


def test_registered():
    assert registry.get("target", "ema") is EMATarget
    assert registry.get("target", "shared") is SharedTarget
    assert registry.get("target", "frozen") is FrozenTarget


def test_ema_encode_shapes_and_no_grad():
    online = TinyEnc()
    t = EMATarget(online)
    idx = torch.tensor([[0, 2], [1, 5]])
    out = t.encode(make_plan(idx), online)
    assert out.shape == (2, 2, 8)
    assert not out.requires_grad
    assert t.encode(make_plan(None), online).shape == (2, 6, 8)
    assert all(not p.requires_grad for p in t.parameters())


def test_ema_reads_target_inputs_not_context():
    online = TinyEnc()
    t = EMATarget(online, layernorm=False)
    plan = make_plan()
    expected = t.encoder(plan.tgt_inputs)
    assert torch.allclose(t.encode(plan, online), expected)


def test_ema_layernorm_normalizes_tokens():
    online = TinyEnc()
    out = EMATarget(online, layernorm=True).encode(make_plan(), online)
    assert torch.allclose(out.mean(-1), torch.zeros(2, 6), atol=1e-5)
    out_raw = EMATarget(online, layernorm=False).encode(make_plan(), online)
    assert not torch.allclose(out_raw.mean(-1), torch.zeros(2, 6), atol=1e-3)


def test_ema_update_momentum_one_keeps_weights():
    online = TinyEnc()
    t = EMATarget(online, momentum=(0.5, 1.0))
    before = {k: v.clone() for k, v in t.encoder.state_dict().items()}
    with torch.no_grad():
        for p in online.parameters():
            p.add_(1.0)
    t.update(1.0)
    for k, v in t.encoder.state_dict().items():
        assert torch.equal(v, before[k])


def test_ema_update_mixes_weights():
    online = TinyEnc()
    t = EMATarget(online, momentum=(0.5, 1.0))
    ema0 = {k: v.clone() for k, v in t.encoder.state_dict().items()}
    with torch.no_grad():
        for p in online.parameters():
            p.add_(1.0)
    t.update(0.0)  # momentum 0.5
    for (k, v), p in zip(t.encoder.state_dict().items(), online.parameters()):
        assert torch.allclose(v, 0.5 * ema0[k] + 0.5 * p.detach())


def test_ema_eval_encoder_is_the_copy():
    online = TinyEnc()
    t = EMATarget(online)
    assert t.eval_encoder() is t.encoder and t.eval_encoder() is not online


def test_ema_does_not_duplicate_online_weights_in_state_dict():
    online = TinyEnc()
    keys = EMATarget(online).state_dict().keys()
    assert all(k.startswith("encoder.") for k in keys)


def test_shared_detach_true_blocks_gradient():
    online = TinyEnc()
    out = SharedTarget(online, detach=True).encode(make_plan(), online)
    assert not out.requires_grad


def test_shared_detach_false_propagates_gradient():
    online = TinyEnc()
    out = SharedTarget(online, detach=False).encode(make_plan(), online)
    out.sum().backward()
    assert online.lin.weight.grad is not None


def test_shared_selects_tgt_idx_and_uses_online_encoder():
    online = TinyEnc()
    t = SharedTarget(online)
    idx = torch.tensor([[3], [4]])
    plan = make_plan(idx)
    full = online(plan.tgt_inputs)
    out = t.encode(plan, online)
    assert out.shape == (2, 1, 8)
    assert torch.allclose(out[0, 0], full[0, 3]) and torch.allclose(out[1, 0], full[1, 4])
    assert t.eval_encoder() is online
    assert len(t.state_dict()) == 0  # no duplicated weights
    t.update(0.5)  # no-op


def test_frozen_is_frozen_and_stays_eval():
    online = TinyEnc()
    t = FrozenTarget(online)
    assert all(not p.requires_grad for p in t.parameters())
    t.train()
    assert not t.encoder.training
    before = {k: v.clone() for k, v in t.encoder.state_dict().items()}
    t.update(0.7)
    assert all(torch.equal(v, before[k]) for k, v in t.encoder.state_dict().items())


def test_frozen_loads_pretrained_weights(tmp_path):
    pretrained = TinyEnc()
    path = str(tmp_path / "enc.pt")
    torch.save(pretrained.state_dict(), path)
    t = FrozenTarget(TinyEnc(), path=path)
    for a, b in zip(t.encoder.parameters(), pretrained.parameters()):
        assert torch.equal(a, b)
    assert t.eval_encoder() is not t.encoder  # the trained (online) encoder is evaluated


def test_frozen_evaluates_the_online_encoder():
    online = TinyEnc()
    assert FrozenTarget(online).eval_encoder() is online


def test_ema_target_stays_in_eval_mode():
    t = EMATarget(TinyEnc())
    t.train()
    assert not t.encoder.training
