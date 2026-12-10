"""Thin training loop. It only knows the JEPAModule API: training_step / after_step."""

from __future__ import annotations

import itertools
import os
import shutil
import warnings
from dataclasses import dataclass, fields

import torch
from torch.nn.parallel import DistributedDataParallel as DDP

from jepa_tools.eval.diagnostics import check_collapse, collapse_stats

from .checkpoint import load_checkpoint, save_checkpoint
from .dist import cleanup_dist, setup_dist
from .schedules import cosine_with_warmup, momentum_at


@dataclass
class TrainerConfig:
    epochs: int = 1
    lr: float = 1e-3
    lr_final: float = 0.0
    weight_decay: float = 0.05
    weight_decay_end: float | None = None  # None = constant; else linear weight_decay -> end
    warmup_steps: int = 0
    clip_grad: float | None = None
    amp: str = "none"  # "none" or "bf16"
    device: str | None = None  # None = cuda if available, else cpu
    log_every: int = 10
    diag_every: int = 0  # 0 = no collapse diagnostics
    diag_min_std: float = 0.01
    ckpt_every: int = 0  # 0 = no checkpoints
    max_steps: int | None = None  # stop early (the schedules still assume the full run)
    seed: int | None = None  # global RNG seed, applied by the CLI before build (None = unseeded)

    @classmethod
    def from_dict(cls, d: dict) -> "TrainerConfig":
        unknown = sorted(set(d) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown trainer key(s): {', '.join(unknown)}")
        cfg = cls(**d)
        if cfg.amp not in ("none", "bf16"):
            raise ValueError(f"trainer.amp must be 'none' or 'bf16', got {cfg.amp!r}")
        return cfg


def _to_device(obj, device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


def _pick_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
    return torch.device("cpu")


def fit(module, data, trainer_spec: dict, loggers=None, resume: str | None = None,
        out_dir: str = "runs/default") -> dict[str, float]:
    """Train ``module`` on ``data``. Returns per-epoch mean losses and the step count.

    Under torchrun every rank takes every ``world_size``-th batch, so all ranks do the
    same number of steps. Only rank 0 logs and writes checkpoints.
    """
    cfg = TrainerConfig.from_dict(trainer_spec)
    rank, world = setup_dist()
    main = rank == 0
    try:
        device = _pick_device(cfg.device)
        module.to(device)
        module.train()

        batches_per_epoch = len(data.train_loader(0))
        steps_per_epoch = batches_per_epoch // world
        if steps_per_epoch < 1:
            raise ValueError(
                f"no training batches: {batches_per_epoch} batch(es) per epoch for {world} "
                "process(es). Lower data.batch_size or add training data."
            )
        total_steps = cfg.epochs * steps_per_epoch
        stop_at = min(total_steps, cfg.max_steps) if cfg.max_steps is not None else total_steps
        wd_end = cfg.weight_decay if cfg.weight_decay_end is None else cfg.weight_decay_end

        named = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
        trainable = [p for _, p in named]
        # Like I-JEPA: biases, norm gains (1-D), positional embeddings and the mask token are not decayed.
        no_decay = [p for n, p in named if p.ndim <= 1 or any(k in n for k in ("bias", "pos_embed", "mask_token"))]
        decay = [p for p in trainable if not any(p is q for q in no_decay)]
        groups = [{"params": g, "decay": d} for g, d in ((decay, True), (no_decay, False)) if g]
        optimizer = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
        step = load_checkpoint(resume, module, optimizer, rank=rank) if resume else 0
        model = DDP(module, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else module

        if main and loggers is not None:
            loggers.log_hyperparameters(module.spec.to_dict())

        epoch_means: dict[int, float] = {}
        last_saved = step
        start_epoch, skip = divmod(step, steps_per_epoch)
        for epoch in range(start_epoch, cfg.epochs):
            batches = itertools.islice(iter(data.train_loader(epoch)), rank, steps_per_epoch * world, world)
            if epoch == start_epoch and skip:
                batches = itertools.islice(batches, skip, None)  # resume in the middle of an epoch
            losses = []
            for batch in batches:
                if step >= stop_at:
                    break
                progress = step / total_steps
                lr = cosine_with_warmup(step, total_steps, cfg.warmup_steps, cfg.lr, cfg.lr_final)
                wd = momentum_at(progress, cfg.weight_decay, wd_end)
                for group in optimizer.param_groups:
                    group["lr"], group["weight_decay"] = lr, (wd if group["decay"] else 0.0)

                batch = _to_device(batch, device)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=cfg.amp == "bf16"):
                    loss, logs = model(batch, progress)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss at step {step + 1}: {loss.item()}")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if cfg.clip_grad:
                    torch.nn.utils.clip_grad_norm_(trainable, cfg.clip_grad)
                optimizer.step()
                step += 1
                module.after_step(step / total_steps)  # EMA update, on the unwrapped module
                losses.append(logs["loss"])

                if main and loggers is not None and step % cfg.log_every == 0:
                    loggers.log_metrics({**logs, "lr": lr, "weight_decay": wd}, step=step, prefix="train")
                if main and cfg.diag_every and step % cfg.diag_every == 0 and module.last_emb is not None:
                    emb = module.last_emb
                    stats = collapse_stats(emb.reshape(-1, emb.shape[-1]))
                    if loggers is not None:
                        loggers.log_metrics(stats, step=step, prefix="diag")
                    alert = check_collapse(stats, min_std=cfg.diag_min_std)
                    if alert:
                        warnings.warn(f"step {step}: {alert}", UserWarning, stacklevel=2)
                if main and cfg.ckpt_every and step % cfg.ckpt_every == 0:
                    _save(out_dir, module, optimizer, step)
                    last_saved = step
            if losses:
                epoch_means[epoch] = sum(losses) / len(losses)
            if step >= stop_at:
                break
        if main and cfg.ckpt_every and step != last_saved:
            _save(out_dir, module, optimizer, step)  # final state
    finally:
        cleanup_dist()

    result = {f"loss_epoch_{e}": v for e, v in epoch_means.items()}
    if epoch_means:
        result["loss"] = epoch_means[max(epoch_means)]
    result["steps"] = float(step)
    return result


def _save(out_dir: str, module, optimizer, step: int) -> None:
    numbered = os.path.join(out_dir, f"ckpt_{step:06d}.pt")
    save_checkpoint(numbered, module, optimizer, step)
    last = os.path.join(out_dir, "last.pt")
    shutil.copyfile(numbered, last + ".tmp")
    os.replace(last + ".tmp", last)
