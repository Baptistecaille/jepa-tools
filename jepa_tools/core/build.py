"""Turn a RunSpec into a JEPAModule, with early safety checks."""

from __future__ import annotations

import inspect
import warnings

import torch

import jepa_tools.slots  # noqa: F401  (runs every @register)
from jepa_tools.slots.objective import Objective
from jepa_tools.slots.target.target import SharedTarget

from . import registry
from .module import JEPAModule
from .spec import RunSpec
from .types import StepOutputs


def _instantiate(kind: str, section: dict, *args, inject: dict | None = None):
    """Create the piece named by ``section['name']`` with the other keys as parameters.

    ``inject`` values (grid, num_tokens, in_dim...) are added only when the
    constructor accepts them and the spec does not already set them.
    """
    if "name" not in section:
        raise ValueError(f"{kind}.name is required (available: {', '.join(registry.names(kind))})")
    cls = registry.get(kind, section["name"])
    params = {k: v for k, v in section.items() if k != "name"}
    accepted = inspect.signature(cls.__init__).parameters
    for key, value in (inject or {}).items():
        if key in accepted and key not in params:
            params[key] = value
    try:
        return cls(*args, **params)
    except TypeError as exc:
        raise ValueError(f"invalid {kind} spec {section['name']!r}: {exc}") from exc


def _check_collapse_guard(target, objective: Objective, allow_collapse_risk: bool) -> None:
    if not isinstance(target, SharedTarget) or objective.has_regularizer:
        return
    if target.detach:
        message = (
            "target 'shared' with detach=true and no regularizer collapses: the encoder can "
            "output a constant. Add a regularizer (objective.regularizer: vicreg or sigreg) or "
            "set allow_collapse_risk: true to force it."
        )
        if not allow_collapse_risk:
            raise ValueError(message)
        warnings.warn("allow_collapse_risk is set: " + message, UserWarning, stacklevel=3)
    else:
        warnings.warn(
            "target 'shared' without a regularizer risks representation collapse; "
            "watch the collapse diagnostics (std_mean, effective_rank).",
            UserWarning,
            stacklevel=3,
        )


def check_shapes(module: JEPAModule, batch: dict) -> None:
    """Run every slot once on a mini-batch; name the faulty piece on failure.

    Leaves the module and the global RNG untouched.
    """
    was_training = module.training
    module.eval()
    stage = "sampler"
    try:
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            plan = module.sampler(batch)
            stage = "encoder"
            emb = module.encoder(plan.ctx_inputs, plan.ctx_idx)
            stage = "target"
            target = module.target.encode(plan, module.encoder)
            stage = "predictor"
            pred = module.predictor(emb, plan.ctx_idx, plan.tgt_idx)
            if pred.shape != target.shape:
                raise ValueError(
                    f"predictor output {tuple(pred.shape)} does not match target {tuple(target.shape)}"
                )
            stage = "objective"
            module.objective(StepOutputs(pred=pred, target=target, emb=emb, progress=0.0))
    except Exception as exc:
        raise ValueError(f"shape check failed in {stage}: {exc}") from exc
    finally:
        module.train(was_training)


def _example_from_data(spec: RunSpec) -> dict | None:
    """Mini-batch from the data spec, once a DataModule exists (Task 11)."""
    if not spec.data:
        return None
    try:
        from jepa_tools.data import make_data
    except ImportError:
        return None
    return make_data(spec.data).example_batch()


def build(spec: RunSpec, example_batch: dict | None = None, shape_check: bool = True) -> JEPAModule:
    encoder = _instantiate("encoder", spec.encoder)
    # Values the encoder knows and the other slots need, so the YAML does not repeat them.
    inject = {
        "grid": getattr(encoder, "grid", None),
        "num_tokens": getattr(encoder, "num_tokens", None),
        "in_dim": getattr(encoder, "dim", None),
    }
    inject = {k: v for k, v in inject.items() if v is not None}
    target = _instantiate("target", spec.target, encoder)  # needs the online encoder
    sampler = _instantiate("sampler", spec.sampler, inject=inject)
    predictor = _instantiate("predictor", spec.predictor, inject=inject)
    try:
        objective = Objective(**spec.objective)
    except TypeError as exc:
        raise ValueError(f"invalid objective spec: {exc}") from exc

    _check_collapse_guard(target, objective, spec.allow_collapse_risk)
    module = JEPAModule(sampler, encoder, target, predictor, objective, spec)

    # shape_check=False: do not build the dataset only to get an example batch.
    batch = example_batch if example_batch is not None else (_example_from_data(spec) if shape_check else None)
    if batch is not None:
        check_shapes(module, batch)
    return module
