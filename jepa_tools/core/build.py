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


def _instance(kind:str, section:dict, *args, inject: dict | None = None):
    """Create the piece named by ``section['name']`` with the other keys as parameters.

    ``inject`` values (grid, num_tokens, in_dim...) are added only when the
    constructor accepts them and the spec does not already set them.
    """

    if "name" not in section:
        raise ValueError(f"{kind}.name is required (available: {', '.join(registry.names(kind))})")
    cls = registry.get(kind, section["name"]) # get the class
    params = {k: v for k, v in section.items() if k != "name"} # get the parameters
    accepted = inspect.signature(cls.__init__).parameters # get the constructor parameters
    for key, value in (inject or {}).items():
        if key not in params and key in accepted:
            params[key] = value
    try:
        return cls(*args, **params)
    except TypeError as exc:
        raise TypeError(f"Error constructing {kind} '{section['name']}': {exc}") from exc

def _check_collapse_guard(target, objective: Objective, allow_collapse_risk: bool) -> None:
    """ Guardrail agaisnt collapse risk """

    if not isinstance(target, SharedTarget) or objective.has_regularizer():
        return
    if target.detach:
        message = ("target 'shared' with detach=true and no regularizer collapses: the encoder can output a constant. Add a regularizer (objective.regularizer: vicreg or sigreg) or set allow_collapse_risk: true to force it.")

    if not allow_collapse_risk:
        raise ValueError(message)
    warnings.warn(message + " Proceeding because allow_collapse_risk: true is set.", UserWarning, stacklevel=3)
    
    else:
    warnings.warn("target 'shared' without a regularizer risks representation collapse; watch the collapse diagnostics (std_mean, effective_rank).", UserWarning, stacklevel=3)

def chack_shapes(module:JEPAModule)
        