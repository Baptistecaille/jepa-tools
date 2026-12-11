"""Targets: where the prediction goal comes from.

- ema:    a slowly moving copy of the encoder (I-JEPA).
- shared: the online encoder itself, optionally detached (LeJEPA, temporal).
- frozen: a pretrained encoder that never changes.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from jepa_tools.core.registry import register
from jepa_tools.core.types import Plan
from jepa_tools.train.schedules import momentum_at


def _select(tokens: Tensor, tgt_idx: torch.LongTensor | None) -> Tensor:
    """(B, N, D) -> (B, Nt, D) by gathering ``tgt_idx``; None keeps every token."""
    if tgt_idx is None:
        return tokens
    # Goal: for each image b, keep the tokens whose positions are listed in tgt_idx[b].
    #
    # Shapes: tokens (B, N, D), tgt_idx (B, Nt)  ->  result (B, Nt, D).
    #
    # torch.gather(1, index) reads ONE value per cell of `index`, along axis 1:
    #     out[b, i, d] = tokens[b, index[b, i, d], d]
    # so `index` must have the same number of dimensions as `tokens`. We therefore:
    #   1. unsqueeze(-1): (B, Nt) -> (B, Nt, 1), adds a trailing axis;
    #   2. expand(-1, -1, D): (B, Nt, 1) -> (B, Nt, D), repeats the position D times
    #      (a view, no memory copy; -1 means "keep this size"). Every dimension d of a
    #      token then reads the same position, so we gather whole token vectors.
    # Result: out[b, i, :] = tokens[b, tgt_idx[b, i], :].
    #
    # Example (B=1, N=4, D=2), tgt_idx = [[3, 1]]: out = [[token 3, token 1]]
    # (the order of tgt_idx is kept, and positions may differ for each image).
    #
    # Why not tokens[:, tgt_idx]? With a (B, Nt) index it returns (B, B, Nt, D): it
    # would mix every image with every other image's positions. gather keeps each
    # image paired with its own indices.
    return tokens.gather(1, tgt_idx.unsqueeze(-1).expand(-1, -1, tokens.shape[-1]))


class Target(nn.Module):
    """Interface: ``encode``, ``update``, ``eval_encoder``."""

    def encode(self, plan: Plan, online_encoder: nn.Module) -> Tensor:
        raise NotImplementedError

    def update(self, progress: float) -> None:
        """Called after every optimizer step. No-op unless the target moves."""

    def eval_encoder(self) -> nn.Module:
        raise NotImplementedError


@register("target", "ema")
class EMATarget(Target):
    """Target encoder = exponential moving average of the online encoder.

    The target always sees the FULL ``plan.tgt_inputs`` (no token dropped), then the
    positions in ``plan.tgt_idx`` are selected. With ``layernorm`` the target tokens
    are normalised per token, as in I-JEPA.
    """

    def __init__(
        self,
        online_encoder: nn.Module,
        momentum: tuple[float, float] = (0.996, 1.0),
        layernorm: bool = True,
    ):
        super().__init__()
        self.encoder = copy.deepcopy(online_encoder)
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.momentum = tuple(momentum)
        self.layernorm = layernorm
        # Kept in a list so it is NOT registered as a submodule: otherwise the online
        # weights would appear twice in state_dict.
        self._online = [online_encoder]
        self.encoder.eval()

    def train(self, mode: bool = True):
        # The target must be deterministic (no dropout), even when the module is in train().
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def encode(self, plan: Plan, online_encoder: nn.Module) -> Tensor:
        tokens = self.encoder(plan.tgt_inputs)
        if self.layernorm:
            tokens = F.layer_norm(tokens, (tokens.shape[-1],))
        return _select(tokens, plan.tgt_idx)

    @torch.no_grad()
    def update(self, progress: float) -> None:
        m = momentum_at(progress, *self.momentum)
        for p_ema, p_online in zip(self.encoder.parameters(), self._online[0].parameters()):
            p_ema.mul_(m).add_(p_online.detach(), alpha=1.0 - m)

    def eval_encoder(self) -> nn.Module:
        # I-JEPA evaluates the averaged (target) encoder.
        return self.encoder


@register("target", "shared")
class SharedTarget(Target):
    """The online encoder is also the target. ``detach`` = stop-gradient."""

    def __init__(self, online_encoder: nn.Module, detach: bool = True):
        super().__init__()
        self.detach = detach
        self._online = [online_encoder]  # not registered: no duplicated weights

    def encode(self, plan: Plan, online_encoder: nn.Module) -> Tensor:
        tokens = online_encoder(plan.tgt_inputs)
        if self.detach:
            tokens = tokens.detach()
        return _select(tokens, plan.tgt_idx)

    def eval_encoder(self) -> nn.Module:
        return self._online[0]


@register("target", "frozen")
class FrozenTarget(Target):
    """A pretrained encoder, never trained. ``path`` is a state_dict to load."""

    def __init__(self, online_encoder: nn.Module, path: str | None = None):
        super().__init__()
        self.encoder = copy.deepcopy(online_encoder)
        self._online = [online_encoder]  # not registered: what gets trained, hence evaluated
        if path is not None:
            self.encoder.load_state_dict(torch.load(path, map_location="cpu"))
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        # Stay in eval mode even when the whole module is switched to train().
        super().train(mode)
        self.encoder.eval()
        return self

    @torch.no_grad()
    def encode(self, plan: Plan, online_encoder: nn.Module) -> Tensor:
        return _select(self.encoder(plan.tgt_inputs), plan.tgt_idx)

    def eval_encoder(self) -> nn.Module:
        # The frozen copy is only the teacher; the encoder being trained is the online one.
        return self._online[0]
