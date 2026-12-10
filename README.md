# jepa-tools

Slot-based Joint-Embedding Predictive Architectures in PyTorch. A JEPA is assembled from five
interchangeable pieces — **sampler, encoder, target, predictor, objective** — chosen by name in a
run spec. Three presets ship with the package:

| preset     | sampler       | encoder | target                  | predictor  | objective        |
|------------|---------------|---------|-------------------------|------------|------------------|
| `ijepa`    | `multiblock`  | `vit`   | `ema` (layernorm)       | `narrow_vit` | l2               |
| `temporal` | `temporal_pair` | `mlp` | `shared`, stop-gradient | `mlp`      | l2 + VICReg      |
| `lejepa`   | `multiview`   | `vit`   | `shared`, no stop-gradient | `identity` | l2 + SIGReg   |

Forked from [dipsivenkatesh/jepa](https://github.com/dipsivenkatesh/jepa) (MIT); see `NOTICE.md`.
This is a breaking rewrite: the old `jepa` API is gone (see `CHANGELOG.md`).

## Install

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or your CUDA build
pip install -e ".[dev]"
```

Optional extras: `vision` (CIFAR-10), `logging` (wandb, tensorboard), `hf`, `plot`.

## Quick start

Each preset has a small CPU example in `examples/`:

```bash
jepa-train examples/ijepa_fake.yaml    --out-dir runs/ijepa
jepa-train examples/temporal_toy.yaml  --out-dir runs/temporal
jepa-train examples/lejepa_fake.yaml   --out-dir runs/lejepa
```

A run spec names a preset and overrides what it needs; the user spec wins over the preset, and
`a.b=value` arguments win over both. Unknown keys are rejected.

```yaml
preset: ijepa
data: {name: cifar10, root: ./data, download: true}
encoder: {depth: 6}
```

```bash
jepa-train spec.yaml trainer.epochs=50 trainer.lr=1e-3 --out-dir runs/cifar
```

Training writes checkpoints (with the spec), `metrics.json` (final loss and linear-probe accuracy)
and a `final/` model that `JEPAModule.from_pretrained` reloads. Resume with `--resume <checkpoint>`;
use `torchrun` for several GPUs.

## Guard-rails

A shared encoder with stop-gradient and no regularizer collapses, so `build` refuses it unless the
spec sets `allow_collapse_risk: true`. Shared without stop-gradient and without a regularizer only
warns. Training logs collapse diagnostics (`diag_min_std`).

## Add a piece

Write one file under `jepa_tools/slots/<kind>/` and decorate the class:

```python
from jepa_tools.core.registry import register

@register("regularizer", "my_reg")
class MyReg:
    active = True
    def __call__(self, out):  # out: StepOutputs(pred, target, emb, progress)
        ...
```

It is picked up automatically; add a line for it in `tests/conformance/test_registry_conformance.py`.

## Tests

```bash
pytest tests -q   # CPU only, a few minutes
```
