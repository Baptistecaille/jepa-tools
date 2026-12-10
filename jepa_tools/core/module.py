"""JEPAModule: holds the five slots and runs one training step."""

from __future__ import annotations

import json
import os

import torch
import torch.nn as nn

from .spec import RunSpec
from .types import StepOutputs

WEIGHTS_FILE = "pytorch_model.bin"
CONFIG_FILE = "config.json"


class JEPAModule(nn.Module):
    """sampler -> encoder -> target -> predictor -> objective.

    Built by ``jepa_tools.core.build.build``; the training loop only needs
    ``training_step``, ``after_step`` and ``eval_encoder``.
    """

    def __init__(self, sampler, encoder, target, predictor, objective, spec: RunSpec):
        super().__init__()
        self.sampler = sampler  # plain object (no parameters)
        self.encoder = encoder
        self.target = target
        self.predictor = predictor
        self.objective = objective
        self.spec = spec
        # Online embeddings of the last training_step (detached), for collapse diagnostics.
        self.last_emb: torch.Tensor | None = None

    def training_step(self, batch: dict, progress: float) -> tuple[torch.Tensor, dict[str, float]]:
        plan = self.sampler(batch)
        # The context encoder only sees the visible tokens (ctx_idx).
        emb = self.encoder(plan.ctx_inputs, plan.ctx_idx)
        self.last_emb = emb.detach()
        # The target decides by itself whether gradients flow (ema/frozen: never,
        # shared: only if detach is False).
        target = self.target.encode(plan, self.encoder)
        pred = self.predictor(emb, plan.ctx_idx, plan.tgt_idx)
        return self.objective(StepOutputs(pred=pred, target=target, emb=emb, progress=progress))

    def forward(self, batch: dict, progress: float) -> tuple[torch.Tensor, dict[str, float]]:
        # DistributedDataParallel only intercepts forward(), so route the step through it.
        return self.training_step(batch, progress)

    def after_step(self, progress: float) -> None:
        """Call after each optimizer step (EMA update)."""
        self.target.update(progress)

    def eval_encoder(self) -> nn.Module:
        """Encoder to evaluate (for ema: the averaged copy, as in the I-JEPA paper)."""
        return self.target.eval_encoder()

    # -- persistence --------------------------------------------------------
    def save_pretrained(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(directory, WEIGHTS_FILE))
        with open(os.path.join(directory, CONFIG_FILE), "w", encoding="utf-8") as f:
            json.dump(self.spec.to_dict(), f, indent=2)

    @classmethod
    def from_pretrained(
        cls, directory: str, example_batch: dict | None = None, map_location: str = "cpu"
    ) -> "JEPAModule":
        from .build import build  # local import: build imports this module

        with open(os.path.join(directory, CONFIG_FILE), "r", encoding="utf-8") as f:
            spec = RunSpec.from_dict(json.load(f))
        module = build(spec, example_batch=example_batch, shape_check=example_batch is not None)
        state = torch.load(os.path.join(directory, WEIGHTS_FILE), map_location=map_location)
        module.load_state_dict(state)
        return module
