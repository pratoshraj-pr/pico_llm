"""Run configuration: a plain dict of defaults, optionally overridden by a YAML file and `key=value` strings."""

import re

import torch as t
import yaml


def default_device():
    if t.cuda.is_available():
        return "cuda"
    if t.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_cfg(**overrides):
    cfg = dict(
        # data: downloaded on first use if missing; vocab_size is set from the tokenizer at train time
        data_path="data/tiny_shakespeare_data.txt", val_frac=0.1,
        # model: pre-LN, 10.7M params (same size as nanoGPT shakespeare_char)
        n_layers=6, d_model=384, n_heads=6, d_ff=1536, seq_len=256, vocab_size=None,
        dropout=0.12,  # embeddings, attention probs, attention output, MLP output
        # optimizer + schedule: nanoGPT shakespeare_char recipe (linear warmup + cosine decay)
        lr_max=1e-3, lr_min=1e-4, warmup_steps=100, max_steps=5000,
        beta1=0.9, beta2=0.99, eps=1e-9, weight_decay=0.1, max_grad_norm=1.0,
        # run
        batch_size=64, eval_interval=250, eval_iters=100, log_interval=25, ckpt_interval=500,
        ckpt_dir="checkpoints/tinyshakespeare",  # on Colab: "/content/drive/MyDrive/..." so it survives disconnects
        run_name=None,  # run outputs go to <ckpt_dir>/<run_name>; None = new timestamped run (or latest run if resume)
        resume=False, amp=False, seed=1337,
        # LayerTracker part 1, layer profiler: per-layer fwd/bwd time + memory table -> <run_dir>/layer_profile.txt
        layer_profile=True,
        profile_steps=(10, 13),    # profile steps 10..12 of this run (counted from the resume point)
        # LayerTracker part 2, Weights & Biases. mode="offline" logs locally (`wandb sync <run_dir>/wandb/...` later)
        use_wandb=False,            # False: no wandb at all (scalars and stats)
        wandb=dict(project="cs336-tinyshakespeare", entity=None, mode="online"),
        wandb_stats_interval=100,  # the stats below run on step 1 and every N steps (hooks + extra GPU work)
        wandb_acts=True,           # per-layer activation mean / std / max|x| / fraction of zeros
        wandb_grads=True,          # per-param grad norm, param norm, grad/param ratio + total grad norm
        wandb_updates=True,        # per-param update-to-param ratio ||dp|| / ||p|| (copies params on stats steps)
        wandb_hist=True,           # 64-bin histograms of the tracked activations and grads
        peak_flops=26e11,  # T4: 65e12 fp16 (amp=True), 8.1e12 fp32. None disables the MFU print
        # t.profiler schedule (after the layer-profiler window so its syncs don't distort the trace)
        torch_profile=dict(skip_first=20, wait=1, warmup=2, active=3, repeat=1),  # None turns it off
        device=default_device(),
    )
    cfg.update(overrides)
    return cfg


# PyYAML follows YAML 1.1, where "3e-4" (no dot) is a string. Also read it as a float.
class _Loader(yaml.SafeLoader):
    pass


_Loader.add_implicit_resolver(
    "tag:yaml.org,2002:float",
    re.compile(r"^[-+]?(?:\d[\d_]*(?:\.[\d_]*)?|\.\d[\d_]*)[eE][-+]?\d+$"),
    list("-+0123456789."),
)


def parse_value(text):
    """'3e-4' -> 0.0003, 'true' -> True, 'null' -> None, '[10, 13]' -> [10, 13], 'cuda' -> 'cuda'."""
    return yaml.load(text, Loader=_Loader)


def parse_overrides(items):
    """['lr_max=3e-4', 'wandb.mode=offline'] -> {'lr_max': 0.0003, 'wandb': {'mode': 'offline'}}"""
    out = {}
    for item in items or []:
        key, sep, val = item.partition("=")
        if not sep or not key:
            raise ValueError(f"override must look like key=value, got {item!r}")
        *parents, leaf = key.strip().split(".")
        d = out
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = parse_value(val)
    return out


def deep_update(base, upd):
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None, overrides=None):
    """default_cfg() <- YAML file at `path` <- `overrides` (a dict, or a list of 'key=value' strings)."""
    cfg = default_cfg()
    layers = []
    if path:
        with open(path, encoding="utf-8") as f:
            layers.append(yaml.load(f, Loader=_Loader) or {})
    if overrides:
        layers.append(parse_overrides(overrides) if isinstance(overrides, (list, tuple)) else overrides)
    for layer in layers:
        unknown = set(layer) - set(cfg)
        if unknown:
            raise KeyError(f"unknown config keys: {sorted(unknown)}")
        deep_update(cfg, layer)
    return cfg
