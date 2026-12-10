# pico-llm

A small character-level decoder-only Transformer, written from scratch in PyTorch and trained on tinyshakespeare. The project includes:

- Its own layers: embedding, sinusoidal positions, causal MHA, pre-norm blocks, LayerNorm, softmax and dropout.
- Its own AdamW, cosine LR schedule with warmup, and gradient clipping.
- AMP (fp16) training on CUDA, checkpoints you can resume from, and saving of the best model.
- A per-layer forward/backward time and memory profiler, plus `torch.profiler` traces.
- Optional Weights & Biases logging: activation, grad and update-ratio stats, and histograms.

## Layout

```
configs/tinyshakespeare.yaml    run config (overrides the defaults in config.py)
src/pico_llm/
  config.py        default_cfg(), load_config(yaml, overrides)
  data.py          download, CharTokenizer, load_splits, get_batch
  model/           layers.py, attention.py, transformer.py (LLM)
  losses.py        llm_cross_entropy
  optim.py         AdamW, param_groups, cosine_annealing, clip_gradient
  checkpoint.py    save_checkpoint / load_checkpoint
  tracking/        LayerTracker (profiler + W&B), torch_profiler, RunLogger
  train.py         train()
  sample.py        generate(), load_for_sampling()
  cli.py           `pico-llm download | train | sample`
tests/
```

## Install

Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`.

```bash
uv sync                     # creates .venv with the package + dev group (pytest, ruff)
uv sync --group notebook    # + jupyter / ipykernel
uv add <pkg>                # add a runtime dependency (updates pyproject + lock)
uv add --group dev <pkg>    # add a dev-only dependency
```

On Colab, where torch is already installed:

```bash
!git clone <repo> && cd pico_llm && pip install -e .
```

## Use

```bash
pico-llm download                                   # -> data/tiny_shakespeare_data.txt (train also does this if missing)
pico-llm train -c configs/tinyshakespeare.yaml      # outputs in checkpoints/tinyshakespeare/<timestamp>/
pico-llm train -c configs/tinyshakespeare.yaml --set lr_max=3e-4 --set amp=true --set use_wandb=true --set wandb.mode=offline
pico-llm train -c configs/tinyshakespeare.yaml --set resume=true     # continue the latest run
pico-llm sample --ckpt checkpoints/tinyshakespeare/<run>/best.pt --prompt "ROMEO:" --temperature 0.8 --top-p 0.9
```

(Prefix with `uv run` if the venv isn't activated; `python -m pico_llm ...` also works.)

From Python or a notebook:

```python
from pico_llm import default_cfg, train
model, history = train(default_cfg(max_steps=500, torch_profile=None))
```

Each run directory holds `config.json`, `tokenizer.json`, `train_log.txt`, `last.pt` (full state for resuming), `best.pt` (lowest val loss), and the profiler outputs `layer_profile.txt`, `torch_profile.txt` and `torch_profile/` (traces you can open in Perfetto or TensorBoard).

## Develop

```bash
uv run pytest
uv run ruff check . && uv run ruff format .
```
