"""Compatibility alias: the loggers now live in ``jepa_tools.loggers``."""

import importlib
import sys

from jepa_tools.loggers import *  # noqa: F401,F403
from jepa_tools.loggers import __all__  # noqa: F401

# Keep `jepa.loggers.base_logger`, `jepa.loggers.wandb_logger`... importable.
for _name in ("base_logger", "console_logger", "multi_logger", "tensorboard_logger", "wandb_logger"):
    sys.modules[f"{__name__}.{_name}"] = importlib.import_module(f"jepa_tools.loggers.{_name}")
