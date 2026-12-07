import os
import time
from collections import defaultdict

import numpy as np
import torch as t

from pico_llm.model.transformer import TransformerBlock


class LayerTracker:
    """Per-layer instrumentation for train(): a timing/memory profiler and Weights & Biases logging.

    Both work by hooking the model's layers on selected steps, so they share the layer list, the hook
    bookkeeping and the device helpers. Each part has its own switch in cfg:

    Layer profiler: cfg["layer_profile"] = True, on steps cfg["profile_steps"] = (first, last)
      (counted from this run's first step, so a resumed run is profiled too).
      Forward time, backward time and memory for every layer (leaf module), printed as a table and
      appended to <run_dir>/layer_profile.txt after the last profiled step.
        - each layer gets 4 hooks: before/after forward, before/after backward. Every hook first
          synchronizes the device, then reads the clock, so "after - before" is the time that layer's
          kernels really took.
        - mem kept = allocated memory after the layer's forward - before it: what the layer leaves
          behind, i.e. its output plus the tensors autograd saved for its backward.
      Syncing in every hook makes profiled steps slower than normal ones, so use the table to compare
      layers with each other, and the ms/step log for the real speed.

    W&B: cfg["use_wandb"] = True, init kwargs in cfg["wandb"] = dict(project, entity, mode).
      log(it, metrics) sends scalars (loss, lr, speed, eval). On stats steps (step 1 and every
      cfg["wandb_stats_interval"] steps) it also collects, each behind its own flag:
        wandb_acts:    forward hooks on every leaf module and every TransformerBlock (= residual stream
                       after the block): mean, std, max |x| and fraction of exact zeros (dead ReLUs) of the
                       output. Attention scores' masked -inf entries are left out.
        wandb_grads:   after backward, unscaled and before clipping, per parameter: grad norm, param norm,
                       grad/param norm ratio, and the total grad norm.
        wandb_updates: update-to-param ratio ||p_after - p_before|| / ||p_before|| per parameter: how much
                       one optimizer step (incl. weight decay) moved the weights. Roughly 1e-3 is healthy;
                       much lower = learning slowly, much higher = unstable. Copies the params on stats steps.
        wandb_hist:    a 64-bin histogram of every tracked activation and grad.
      Stats stay on the device until the end of the step, then move to the CPU in one transfer.

    Use per step:  begin(step) -> forward/backward -> after_backward() -> clip + optimizer -> end(step)
    """

    def __init__(self, cfg, run_dir, log=print):
        self.cfg, self.log_fn = cfg, log
        self.device = cfg["device"]
        self.profile_on = bool(cfg.get("layer_profile"))
        self.profile_file = os.path.join(run_dir, "layer_profile.txt")
        self.prof_handles, self.act_handles = [], []
        self.profiling = self.stats_step = False

        # profiler state
        self.prof_stats = defaultdict(lambda: {"fwd_ms": 0.0, "bwd_ms": 0.0, "mem_MB": 0.0})
        self.started, self.step_ms, self.n_prof = {}, 0.0, 0

        # wandb state
        self.run = None
        self.stats, self.hists, self.prev_params = {}, {}, {}
        if cfg.get("use_wandb"):
            self._init_wandb(cfg, run_dir)

    def _init_wandb(self, cfg, run_dir):
        import wandb
        self.wandb = wandb
        # the wandb run id is kept in run_dir, so resuming this run keeps logging to the same wandb run
        id_path = os.path.join(run_dir, "wandb_id.txt")
        if os.path.exists(id_path):
            with open(id_path) as f:
                run_id = f.read().strip()
        else:
            run_id = wandb.util.generate_id()
            with open(id_path, "w") as f:
                f.write(run_id)
        wcfg = cfg.get("wandb") or {}
        self.run = wandb.init(project=wcfg.get("project"), entity=wcfg.get("entity"), mode=wcfg.get("mode", "online"),
                              name=os.path.basename(run_dir), id=run_id, resume="allow", dir=run_dir, config=cfg)
        # x-axis = our own "step" field: logs with an old step after a resume are kept, not dropped
        self.run.define_metric("step")
        self.run.define_metric("*", step_metric="step")
        self.interval = cfg["wandb_stats_interval"]
        self.acts, self.grads, self.updates, self.hist = (
            cfg["wandb_acts"], cfg["wandb_grads"], cfg["wandb_updates"], cfg["wandb_hist"])

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *exc):
        self._remove(self.prof_handles)
        self._remove(self.act_handles)
        if self.run is not None:
            self.run.finish(exit_code=1 if exc_type else 0)

    def attach(self, model, start=0):
        """Pick the layers to hook. start = first step of this run (after a resume), for profile_steps."""
        leaves = {name: m for name, m in model.named_modules() if name and not list(m.children())}
        self.prof_layers = leaves  # leaves only: timing a block too would count its layers twice
        self.act_layers = {name: m for name, m in model.named_modules()
                           if name in leaves or isinstance(m, TransformerBlock)}
        self.params = dict(model.named_parameters())
        first, last = self.cfg.get("profile_steps") or (0, 0)
        self.prof_window = (start + first, start + last)

    # ---- shared helpers ----------------------------------------------------------------------------
    def _sync(self):
        if self.device.startswith("cuda"):
            t.cuda.synchronize()
        elif self.device == "mps":
            t.mps.synchronize()

    def _allocated(self):
        if self.device.startswith("cuda"):
            return t.cuda.memory_allocated()
        if self.device == "mps":
            return t.mps.current_allocated_memory()
        return 0  # CPU has no allocator counter: memory reads 0

    @staticmethod
    def _remove(handles):
        for h in handles:
            h.remove()
        handles.clear()

    # ---- step API ----------------------------------------------------------------------------------
    def begin(self, step):
        """Call before the forward pass of 0-based step `step`."""
        it = step + 1
        self.profiling = self.profile_on and self.prof_window[0] <= step < self.prof_window[1]
        self.stats_step = self.run is not None and (it == 1 or it % self.interval == 0)

        # profiler hooks go first, so on a step that does both, the activation stats run after a
        # layer's clock stops and are not counted in its time
        if self.profiling:
            for name, mod in self.prof_layers.items():
                self.prof_handles += [
                    mod.register_forward_pre_hook(lambda m, args, n=name: self._fwd_start(n)),
                    mod.register_forward_hook(lambda m, args, out, n=name: self._fwd_end(n)),
                    mod.register_full_backward_pre_hook(lambda m, grad_out, n=name: self._bwd_start(n)),
                    mod.register_full_backward_hook(lambda m, grad_in, grad_out, n=name: self._bwd_end(n)),
                ]
        if self.stats_step and self.acts:
            for name, mod in self.act_layers.items():
                self.act_handles.append(mod.register_forward_hook(lambda m, args, out, n=name: self._act(n, out)))

        if self.profiling:
            if self.device.startswith("cuda"):
                t.cuda.reset_peak_memory_stats()
            self._sync()
            self.t0 = time.perf_counter()

    def after_backward(self):
        """Call after backward (and scaler.unscale_), before clipping and the optimizer step."""
        self._remove(self.act_handles)  # forward is done
        if not self.stats_step:
            return
        if self.grads:
            sq = []
            for name, p in self.params.items():
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                gn, pn = g.norm(), p.detach().float().norm()
                self.stats[f"grad_norm/{name}"] = gn
                self.stats[f"param_norm/{name}"] = pn
                self.stats[f"grad_to_param/{name}"] = gn / (pn + 1e-12)
                sq.append(gn ** 2)
                if self.hist:
                    self._hist(f"grad_hist/{name}", g.flatten())
            if sq:
                self.stats["train/grad_norm"] = t.stack(sq).sum().sqrt()
        if self.updates:  # snapshot the weights; end() compares them with the weights after the step
            self.prev_params = {name: p.detach().clone() for name, p in self.params.items() if p.grad is not None}

    def end(self, step):
        """Call at the end of 0-based step `step`, after the optimizer step."""
        if self.profiling:
            self._sync()
            self.step_ms += (time.perf_counter() - self.t0) * 1e3
            self.n_prof += 1
            self._remove(self.prof_handles)
            if step == self.prof_window[1] - 1:
                self._report()
            self.profiling = False

        if self.stats_step:
            for name, old in self.prev_params.items():
                old = old.float()
                delta = (self.params[name].detach().float() - old).norm()
                self.stats[f"update_to_param/{name}"] = delta / (old.norm() + 1e-12)
            self.prev_params = {}
            self._flush(step + 1)
            self.stats_step = False

    def log(self, it, metrics):
        """Send scalars to wandb at step `it` (no-op when wandb is off)."""
        if self.run is not None:
            self.run.log({"step": it, **metrics})

    # ---- profiler hooks (they return None, so they never change a layer's inputs, outputs or grads)
    def _fwd_start(self, name):
        self._sync()
        self.started[name, "fwd"] = (time.perf_counter(), self._allocated())

    def _fwd_end(self, name):
        self._sync()
        t0, mem0 = self.started.pop((name, "fwd"))
        self.prof_stats[name]["fwd_ms"] += (time.perf_counter() - t0) * 1e3
        self.prof_stats[name]["mem_MB"] += (self._allocated() - mem0) / 1e6

    def _bwd_start(self, name):
        self._sync()
        self.started[name, "bwd"] = time.perf_counter()

    def _bwd_end(self, name):
        self._sync()
        t0 = self.started.pop((name, "bwd"), None)
        if t0 is not None:
            self.prof_stats[name]["bwd_ms"] += (time.perf_counter() - t0) * 1e3

    def _report(self):
        n, step_ms = self.n_prof, self.step_ms / self.n_prof
        lines = [f"\nper-layer profile | {self.device} | average of {n} training steps",
                 f"{'layer':<26}{'fwd ms':>9}{'bwd ms':>9}{'% step':>8}{'mem kept MB':>13}"]
        fwd = bwd = mem = 0.0
        for name, s in self.prof_stats.items():
            f, b, m = s["fwd_ms"] / n, s["bwd_ms"] / n, s["mem_MB"] / n
            fwd, bwd, mem = fwd + f, bwd + b, mem + m
            lines.append(f"{name:<26}{f:9.2f}{b:9.2f}{100 * (f + b) / step_ms:7.1f}%{m:13.1f}")
        lines.append(f"{'sum of layers':<26}{fwd:9.2f}{bwd:9.2f}{100 * (fwd + bwd) / step_ms:7.1f}%{mem:13.1f}")
        lines.append(f"{'whole training step':<26}{step_ms:18.2f}   (rest: residual adds, loss, clip, optimizer)")
        if self.device.startswith("cuda"):
            lines.append(f"peak memory during a step: {t.cuda.max_memory_allocated() / 1e6:.1f} MB")
        text = "\n".join(lines)
        self.log_fn(text)
        with open(self.profile_file, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    # ---- wandb stats -------------------------------------------------------------------------------
    def _act(self, name, out):
        if isinstance(out, (tuple, list)):  # mha.qkv returns (Q, K, V)
            for i, o in zip("qkv" if len(out) == 3 else range(len(out)), out):
                self._act(f"{name}.{i}", o)
            return
        x = out.detach().float()
        x = x[x.isfinite()]  # attention scores hold -inf where masked
        self.stats[f"act_mean/{name}"] = x.mean()
        self.stats[f"act_std/{name}"] = x.std()
        self.stats[f"act_absmax/{name}"] = x.abs().max()
        self.stats[f"act_frac_zero/{name}"] = (x == 0).float().mean()
        if self.hist:
            self._hist(f"act_hist/{name}", x)

    def _hist(self, key, x):
        self.hists[key] = (t.histc(x, bins=64), t.stack([x.min(), x.max()]))

    def _flush(self, it):
        out = {}
        if self.stats:
            keys = list(self.stats)
            out.update(zip(keys, t.stack([self.stats[k] for k in keys]).cpu().tolist()))
        if self.hists:
            keys = list(self.hists)
            counts = t.stack([self.hists[k][0] for k in keys]).cpu().numpy()
            ranges = t.stack([self.hists[k][1] for k in keys]).cpu().tolist()
            for k, c, (lo, hi) in zip(keys, counts, ranges):
                if lo == hi:  # histc widens a zero-width range to [lo-1, hi+1]
                    lo, hi = lo - 1, hi + 1
                out[k] = self.wandb.Histogram(np_histogram=(c, np.linspace(lo, hi, len(c) + 1)))
        self.stats.clear()
        self.hists.clear()
        self.log(it, out)
