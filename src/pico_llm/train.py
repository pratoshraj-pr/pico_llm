"""Training loop: data, model, AdamW + cosine schedule, AMP, eval, checkpoints, profiling and W&B."""

import json
import os
import time

import torch as t
from tqdm.auto import tqdm

from pico_llm.checkpoint import load_checkpoint, save_checkpoint
from pico_llm.data import download_tinyshakespeare, get_batch, load_splits
from pico_llm.losses import llm_cross_entropy
from pico_llm.model import LLM
from pico_llm.optim import AdamW, clip_gradient, cosine_annealing, param_groups
from pico_llm.tracking import LayerTracker, RunLogger, get_run_dir, torch_profiler


def train(cfg):
    """Train with config dict `cfg` (see config.default_cfg). Returns (model, history of eval losses)."""
    cfg = dict(cfg)  # vocab_size is filled in below; don't change the caller's dict
    t.manual_seed(cfg["seed"])

    if not os.path.exists(cfg["data_path"]):
        download_tinyshakespeare(cfg["data_path"])
    train_ids, val_ids, tokenizer = load_splits(cfg["data_path"], cfg["val_frac"])
    if cfg.get("vocab_size") not in (None, tokenizer.vocab_size):
        raise ValueError(f"cfg vocab_size={cfg['vocab_size']} but the data has {tokenizer.vocab_size} characters")
    cfg["vocab_size"] = tokenizer.vocab_size
    splits = {"train": train_ids, "val": val_ids}

    # everything for this run lives in run_dir: checkpoints, train_log.txt, profiler txt files + trace
    run_dir = get_run_dir(cfg)
    os.makedirs(run_dir, exist_ok=True)
    last_path = os.path.join(run_dir, "last.pt")   # full state, for resuming
    best_path = os.path.join(run_dir, "best.pt")   # weights only, lowest val loss
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)
    tokenizer.save(os.path.join(run_dir, "tokenizer.json"))

    with RunLogger(os.path.join(run_dir, "train_log.txt")) as log, LayerTracker(cfg, run_dir, log) as tracker:
        return _train(cfg, splits, tokenizer, run_dir, last_path, best_path, log, tracker)


def _train(cfg, splits, tokenizer, run_dir, last_path, best_path, log, tracker):
    device = cfg["device"]
    model = LLM.from_cfg(cfg, device=device)
    opt = AdamW(param_groups(model, cfg["weight_decay"]), lr=cfg["lr_max"], beta=cfg["beta1"],
                gamma=cfg["beta2"], eps=cfg["eps"])
    use_amp = cfg["amp"] and device.startswith("cuda")    # fp16 + loss scaling (T4 has no fast bf16)
    scaler = t.amp.GradScaler("cuda", enabled=use_amp)

    n_params = sum(p.numel() for p in model.parameters())
    flops_per_token = 6 * n_params + 12 * cfg["n_layers"] * cfg["seq_len"] * cfg["d_model"]
    log(f"run dir {run_dir}")
    log(f"params {n_params/1e6:.2f}M | {flops_per_token/1e6:.0f} MFLOPs/token (fwd+bwd) | amp={use_amp} | {device}")

    start, best_val = 0, float("inf")
    if cfg["resume"] and os.path.exists(last_path):
        start = load_checkpoint(last_path, model, opt, scaler, map_location=device)
        if os.path.exists(best_path):
            best_val = t.load(best_path, map_location="cpu")["val_loss"]
        log(f"resumed from step {start} (best val {best_val:.4f})")
    tracker.attach(model, start)  # layer profiler + wandb stats hooks

    history = []
    model.train()
    t0, excluded = time.time(), 0.0
    pbar = tqdm(range(start, cfg["max_steps"]), initial=start, total=cfg["max_steps"],
                desc="train", unit="step", dynamic_ncols=True)
    postfix = {}  # metrics shown on the bar; refreshed every log_interval (loss.item() syncs the GPU)
    loss_sum, n_loss = t.zeros((), device=device), 0  # train loss summed on device, averaged at each log
    with torch_profiler(cfg, run_dir, log) as prof:  # prof is None when cfg["torch_profile"] is None
        for step in pbar:
            it = step + 1
            lr = cosine_annealing(step, cfg["lr_max"], cfg["lr_min"], cfg["warmup_steps"], cfg["max_steps"])
            for g in opt.param_groups:
                g["lr"] = lr

            tracker.begin(step)                           # hooks on profiled / wandb stats steps
            x, y = get_batch(splits["train"], cfg["batch_size"], cfg["seq_len"], device)
            with t.autocast(device_type="cuda", dtype=t.float16, enabled=use_amp):
                logits = model(x)
            loss = llm_cross_entropy(logits.float(), y)   # loss in fp32 for stability

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)                          # clip the true (unscaled) gradients
            tracker.after_backward()                      # grad stats (before clipping), param snapshot
            clip_gradient(list(model.parameters()), cfg["max_grad_norm"])
            scaler.step(opt)                              # skips the step if grads overflowed
            scaler.update()
            tracker.end(step)                             # profile timing, update ratios, wandb.log
            loss_sum += loss.detach()
            n_loss += 1

            if it % cfg["log_interval"] == 0:
                tracker._sync()
                dt = (time.time() - t0 - excluded) / n_loss
                t0, excluded = time.time(), 0.0
                tok_s = cfg["batch_size"] * cfg["seq_len"] / dt
                loss_v = (loss_sum / n_loss).item()       # mean train loss since the last log
                loss_sum.zero_()
                n_loss = 0
                postfix.update(loss=f"{loss_v:.4f}", lr=f"{lr:.2e}", ms=f"{dt*1e3:.0f}", tok_s=f"{tok_s:,.0f}")
                metrics = {"train/loss": loss_v, "train/lr": lr, "perf/ms_per_step": dt * 1e3, "perf/tok_per_s": tok_s}
                mfu = ""
                if cfg.get("peak_flops"):
                    mfu_pct = 100 * tok_s * flops_per_token / cfg["peak_flops"]
                    postfix["mfu"] = f"{mfu_pct:.1f}%"
                    metrics["perf/mfu_pct"] = mfu_pct
                    mfu = f" | MFU {mfu_pct:.1f}%"
                pbar.set_postfix(postfix)
                tracker.log(it, metrics)
                log(f"step {it:5d} | loss {loss_v:.4f} | lr {lr:.2e} | {dt*1e3:.0f} ms/step | {tok_s:,.0f} tok/s{mfu}")

            if it % cfg["eval_interval"] == 0 or it == cfg["max_steps"]:
                pbar.set_description("eval")
                e0 = time.time()
                losses = estimate_loss(model, cfg, use_amp, splits)
                pbar.set_description("train")
                history.append({"step": it, **losses})
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    t.save({"model": model.state_dict(), "iteration": it, "val_loss": best_val, "config": cfg,
                            "tokenizer": tokenizer.to_dict()}, best_path)
                postfix.update(val=f"{losses['val']:.4f}", best_val=f"{best_val:.4f}")
                pbar.set_postfix(postfix)
                tracker.log(it, {"eval/train_loss": losses["train"], "eval/val_loss": losses["val"],
                                 "eval/best_val_loss": best_val})
                log(f"  eval step {it} | train {losses['train']:.4f} | val {losses['val']:.4f}"
                    f" | best val {best_val:.4f}")
                excluded += time.time() - e0

            if it % cfg["ckpt_interval"] == 0 or it == cfg["max_steps"]:
                tracker._sync()
                e0 = time.time()
                save_checkpoint(model, opt, it, last_path, scaler=scaler, config=cfg)
                excluded += time.time() - e0

            if prof is not None:
                prof.step()  # tells the schedule a training step finished

    pbar.close()

    log(f"done | best val {best_val:.4f} | outputs in {run_dir}")
    return model, history


@t.no_grad()
def estimate_loss(model, cfg, use_amp, splits):
    """Mean loss over cfg["eval_iters"] random batches of each split in `splits` ({"train": ids, "val": ids})."""
    model.eval()
    out = {}
    for split, data in splits.items():
        losses = t.zeros(cfg["eval_iters"])
        for i in range(cfg["eval_iters"]):
            x, y = get_batch(data, cfg["batch_size"], cfg["seq_len"], cfg["device"])
            with t.autocast(device_type="cuda", dtype=t.float16, enabled=use_amp):
                logits = model(x)
            losses[i] = llm_cross_entropy(logits.float(), y).item()
        out[split] = losses.mean().item()
    model.train()
    return out
