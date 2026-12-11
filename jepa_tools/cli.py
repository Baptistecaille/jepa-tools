"""``jepa-train spec.yaml encoder.depth=6 --out-dir runs/x``: train, then probe."""

from __future__ import annotations

import argparse
import json
import os
from typing import Sequence

import torch

from .core.build import build
from .core.spec import load_spec
from .data import make_data
from .eval.probe import linear_probe
from .train.loop import fit


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jepa-train", description="Train a JEPA from a run spec.")
    parser.add_argument("spec", help="path to a YAML run spec")
    parser.add_argument("overrides", nargs="*", help="overrides like encoder.depth=6")
    parser.add_argument("--out-dir", default="runs/default", help="checkpoints and metrics.json go here")
    parser.add_argument("--resume", default=None, help="checkpoint to continue from")
    args = parser.parse_intermixed_args(argv)  # overrides may come before or after options

    spec = load_spec(args.spec, args.overrides)
    seed = spec.trainer.get("seed")
    if seed is not None:
        torch.manual_seed(seed)  # same weights on every rank
    module = build(spec)
    if seed is not None:
        torch.manual_seed(seed + int(os.environ.get("RANK", "0")))  # different masks per rank
    data = make_data(spec.data)
    result = fit(module, data, spec.trainer, resume=args.resume, out_dir=args.out_dir)

    # Evaluate the frozen eval encoder (for ema: the averaged copy, as in I-JEPA).
    # Under torchrun every rank has the same weights; only rank 0 reports.
    metrics = dict(result)
    metrics["probe_acc"] = linear_probe(
        module.eval_encoder(), data.train_loader(0), data.val_loader(), data.num_classes,
        device=next(module.parameters()).device.type,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        module.save_pretrained(os.path.join(args.out_dir, "final"))
        print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
