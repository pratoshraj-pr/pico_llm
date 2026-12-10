import os
import json
from collections import defaultdict
import math
import time
import numpy as np
from tqdm.auto import tqdm  # notebook widget in Jupyter/Colab, text bar in a terminal
from contextlib import ExitStack, contextmanager

from einops import rearrange, einsum, reduce, repeat
import requests
import torch as t
from torch.profiler import profile, ProfilerActivity, record_function


input_path = '/Users/risheekgift/Desktop/PR/projects/cs336/cs336-assignment1-basics/data/tinyshakespeare/input.txt'
with open(input_path, 'r', encoding='utf-8') as f:
    data = f.read()

n = len(data)
train_data = data[:int(n*0.9)]
val_data = data[int(n*0.9):]

## ascii values for each char, so vocab will not be continous int (missing char from data) starting from 1
unique_chars = set()
for ch in train_data + val_data:
    unique_chars.add(ch)

vocab = dict(enumerate(sorted(unique_chars)))
## to encode
char2id = dict((ch, id) for id, ch in vocab.items())


train_data_tok = [char2id[ch] for ch in train_data]; len(train_data_tok)
val_data_tok = [char2id[ch] for ch in val_data]; len(val_data_tok)

def get_batch(B, S, device=None, split="train"):
    d = t.tensor(train_data_tok) if split == "train" else t.tensor(val_data_tok)
    ix = t.randint(len(d) - S - 1, (B,))          # leaves room for the shifted y
    x = t.stack([d[i     : i + S]     for i in ix])   # (B, T)
    y = t.stack([d[i + 1 : i + S + 1] for i in ix])   # (B, T)
    return x.to(device), y.to(device)


def init_weight(in_dim, out_dim, std=0.02, dtype=None, device=None):
    w = t.empty(out_dim, in_dim, dtype=dtype, device=device)
    w = t.nn.init.trunc_normal_(w, std=std, a=-3*std, b=3*std)
    return w


class Embedding(t.nn.Module):
    def __init__(self, num_emb, emb_dim, std=1.0, device=None, dtype=None):
        super().__init__()
        self.w = t.nn.Parameter(init_weight(emb_dim, num_emb, std=std, dtype=dtype, device=device))

    def forward(self, token_ids):
        return self.w[token_ids]


class Dropout(t.nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        drop = t.rand_like(x) < self.p
        return x.masked_fill(drop, 0.0) * (1.0 / (1.0 - self.p))


class PositionalEmbedding(t.nn.Module):
    def __init__(self, seq_len, d_model, dtype=None, device=None):
        super().__init__()
        theta_num = t.arange(0, seq_len)
        theta_num = rearrange(theta_num, "seq_len -> seq_len 1")
        theta_denom = t.exp(t.arange(0, d_model, 2) * -(math.log(10000))/d_model)
        pe = t.empty(seq_len, d_model, dtype=dtype, device=device)
        theta = theta_num * theta_denom
        pe[:, 0::2] = t.sin(theta)
        pe[:, 1::2] = t.cos(theta)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        out = self.pe[:x.size(1), :]
        return out


def _proj(x, w):
    return einsum(x, w, "... s d_in, d_out d_in -> ... s d_out")


class _QKV(t.nn.Module):
    def forward(self, x, w_q, w_k, w_v):
        return _proj(x, w_q), _proj(x, w_k), _proj(x, w_v)


class _Scores(t.nn.Module):
    def forward(self, q, k):
        S = q.size(-2)
        mask = t.tril(t.ones(S, S, device=q.device, dtype=t.bool))
        s = einsum(q, k, "... q d, ... k d -> ... q k") / math.sqrt(q.size(-1))
        return s.masked_fill(mask == 0, -t.inf)


class _AttnV(t.nn.Module):
    def forward(self, p, v):
        return einsum(p, v, "... q k, ... k d -> ... q d")


class _OutProj(t.nn.Module):
    def forward(self, x, w_o):
        return _proj(x, w_o)


class MultiHeadAttention(t.nn.Module):
    def __init__(self, d_model, n_heads, dropout=0.0, dtype=None, device=None):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model
        kw = dict(dtype=dtype, device=device)
        self.w_k = t.nn.Parameter(init_weight(d_model, d_model, **kw))
        self.w_v = t.nn.Parameter(init_weight(d_model, d_model, **kw))
        self.w_q = t.nn.Parameter(init_weight(d_model, d_model, **kw))
        self.w_o = t.nn.Parameter(init_weight(d_model, d_model, **kw))
        self.qkv, self.scores, self.softmax = _QKV(), _Scores(), Softmax()
        self.av, self.out_proj = _AttnV(), _OutProj()
        self.attn_drop = Dropout(dropout)    # on the attention probabilities
        self.resid_drop = Dropout(dropout)   # on the output, before it is added to the residual stream

    def forward(self, x):
        Q, K, V = self.qkv(x, self.w_q, self.w_k, self.w_v)
        Q, K, V = (rearrange(z, "... s (h d) -> ... h s d", h=self.n_heads) for z in (Q, K, V))
        out = self.av(self.attn_drop(self.softmax(self.scores(Q, K), dim=-1)), V)
        out = rearrange(out, "... h s d -> ... s (h d)")
        return self.resid_drop(self.out_proj(out, self.w_o))


class Linear(t.nn.Module):
    def __init__(self, in_feat, out_feat, device=None, dtype=None):
        super().__init__()
        w = init_weight(in_feat, out_feat, dtype=dtype, device=device)
        self.w = t.nn.Parameter(w)

    def forward(self, x):
        out = einsum(x, self.w, "... s d_in, d_out d_in -> ... s d_out")
        return out


class LayerNorm(t.nn.Module):
    def __init__(self, d_model, dtype=None, device=None, eps=1e-5):
        super().__init__()
        mn = t.zeros(d_model, dtype=dtype, device=device)
        std = t.ones(d_model, dtype=dtype, device=device)
        self.eps = eps
        self.mn = t.nn.Parameter(mn)
        self.std = t.nn.Parameter(std)

    def forward(self, x):
        x_mn = t.mean(x, dim=-1, keepdim=True)
        x_std = t.std(x, dim=-1, keepdim=True, unbiased=False)
        x = (x - x_mn) / (x_std + self.eps)
        x = (x * self.std) + self.mn
        return x


class Relu(t.nn.Module):
    def forward(self, x):
        return t.max(x, t.zeros_like(x))


class Softmax(t.nn.Module):
    def forward(self, x, dim):
        x = x - x.amax(dim=dim, keepdim=True)
        exp = t.exp(x)
        out = exp / t.sum(exp, dim=dim, keepdim=True)
        return out


class TransformerBlock(t.nn.Module):
    def __init__(self, d_model, seq_len, n_heads, d_ff=2048, dropout=0.0, n_layers=1, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        # resid_std = 0.02 / math.sqrt(2 * n_layers)
        self.mha = MultiHeadAttention(d_model, n_heads, dropout=dropout, **kw)
        self.norm0 = LayerNorm(d_model, **kw)
        self.l0 = Linear(d_model, d_ff, **kw)
        self.l1 = Linear(d_ff, d_model, **kw)
        self.relu = Relu()
        self.mlp_drop = Dropout(dropout)
        self.norm1 = LayerNorm(d_model, **kw)

    def forward(self, x):
        x = x + self.mha(self.norm0(x))
        out = x + self.mlp_drop(self.l1(self.relu(self.l0(self.norm1(x)))))
        return out


class LLM(t.nn.Module):
    def __init__(self, N, d_model, vocab_size, seq_len, n_heads, d_ff=2048, dropout=0.0, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.pe = PositionalEmbedding(seq_len, d_model, **kw)
        self.emb = Embedding(vocab_size, d_model, **kw)
        self.emb_drop = Dropout(dropout)
        self.tf_block = t.nn.ModuleList(
            [TransformerBlock(d_model, seq_len, n_heads, d_ff, dropout=dropout, n_layers=N, **kw) for i in range(N)]
        )
        self.norm = LayerNorm(d_model, **kw)
        self.l_out = Linear(d_model, vocab_size, **kw)
        # self.final = Softmax()

    def forward(self, x):
        x = self.emb_drop(self.emb(x) + self.pe(x))
        for tf in self.tf_block:
            x = tf(x)
        x = self.norm(x)
        out = self.l_out(x)
        # out = self.final(out)
        return out


def llm_cross_entropy(x, y):
    x = rearrange(x, "b s v -> (b s) v")
    y = rearrange(y, "b s -> (b s)")

    x = x - x.amax(dim=-1, keepdim=True)
    loss = x - t.log(t.sum(t.exp(x), dim=-1, keepdim=True))
    loss = loss[t.arange(y.size(0) ), y].mean()
    return -loss


def sample_next_token(logits, temperature=1.0, top_k=0, top_p=1.0):
    if temperature == 0:
        return logits.argmax(dim=-1)

    logits = logits / temperature

    sorted_logits, sorted_idx = t.sort(logits, dim=-1, descending=True)
    sorted_probs = sorted_logits.softmax(dim=-1)
    cum_probs = sorted_probs.cumsum(dim=-1)
    sorted_remove = (cum_probs - sorted_probs) > top_p
    remove = t.zeros_like(sorted_remove).scatter(-1, sorted_idx, sorted_remove)
    logits = logits.masked_fill(remove, -t.inf)

    probs = logits.softmax(dim=-1)
    return t.multinomial(probs, num_samples=1).squeeze(-1)


@t.no_grad()
def generate(model, idx, max_new_tokens, **sampling_kwargs):
    for _ in range(max_new_tokens):
        logits = model(idx)[:, -1, :]                  # (B, V)
        next_tok = sample_next_token(logits, **sampling_kwargs)
        idx = t.cat([idx, next_tok[:, None]], dim=1)
    return idx


@t.no_grad()
def generate_padded(model, idx, max_new_tokens, valid_toks=None, **sampling_kwargs):
    """idx is right-padded (B, S). Each row continues from its own last real token."""
    B, S = idx.shape
    lengths = valid_toks.sum(dim=1) if valid_toks is not None else t.full((B,), S, device=idx.device)
    buf = t.zeros(B, S + max_new_tokens, dtype=idx.dtype, device=idx.device)
    buf[:, :S] = idx
    rows = t.arange(B, device=idx.device)
    for _ in range(max_new_tokens):
        L = int(lengths.max())
        logits = model(buf[:, :L])[rows, lengths - 1]       # (B, V) at each row's last real token
        buf[rows, lengths] = sample_next_token(logits, **sampling_kwargs)
        lengths = lengths + 1
    return [buf[i, :lengths[i]] for i in range(B)]         # one tensor per prompt, different lengths


def cosine_annealing(step, lr_max, lr_min, wup_step, max_step):
    lr = (step/wup_step) * lr_max
    if step >= wup_step and step <= max_step:
        lr = lr_min + 0.5 * (1 + math.cos(((step - wup_step)/(max_step - wup_step)) * math.pi)) * (lr_max - lr_min)
    elif step > max_step:
        lr = lr_min
    return lr


def clip_gradient(params, max_norm, eps=1e-6):
    grads = [param.grad for param in params]
    n = t.sqrt(sum((g.detach() ** 2).sum() for g in grads))
    if n > max_norm:
        clip = max_norm/(n + eps)
        with t.no_grad():
            for g in grads:
                g.mul_(clip)
    return params


## Adamw with in-place ops to prevent additional tensor mem at each step
class AdamW(t.optim.Optimizer):
    def __init__(self, params, lr=1e-3, beta=0.9, gamma=0.999, lamda=0.01, eps=1e-8):
        assert lr > 0
        assert 0 <= beta < 1 and 0 <= gamma < 1
        assert eps > 0 or lamda > 0
        super().__init__(params, dict(lr=lr, beta=beta, gamma=gamma, lamda=lamda, eps=eps))

    @t.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with t.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, beta, gamma = group["lr"], group["beta"], group["gamma"]
            lamda, eps = group["lamda"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = t.zeros_like(p)
                    state["v"] = t.zeros_like(p)
                m, v = state["m"], state["v"]
                state["step"] += 1
                k = state["step"]

                m.mul_(beta).add_(p.grad, alpha=1 - beta)
                v.mul_(gamma).addcmul_(p.grad, p.grad, value=1 - gamma)
                m_hat = m / (1 - beta ** k)
                v_hat = v / (1 - gamma ** k)

                p.mul_(1 - lr * lamda)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss


def param_groups(model, weight_decay):
    """Weight decay only on matrices (Linear / attention / embedding weights).
    1-D params (LayerNorm gain `std` and shift `mn`, biases) get no decay: shrinking a gain toward 0
    or a shift/bias toward 0 is not regularization, it just fights the normalization."""
    decay, no_decay = [], []
    for p in model.parameters():
        if p.requires_grad:
            (decay if p.dim() >= 2 else no_decay).append(p)
    return [
        {"params": decay, "lamda": weight_decay},
        {"params": no_decay, "lamda": 0.0},
    ]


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


# ---------------------------------------------------------------------------
# t.profiler (CUDA / MPS): kernel-level trace + op tables
# ---------------------------------------------------------------------------

@contextmanager
def torch_profiler(cfg, run_dir, log=print):
    """Wrap the training loop; call prof.step() once per training step.

    cfg["torch_profile"] is the schedule, e.g. dict(skip_first=20, wait=1, warmup=2, active=3, repeat=1):
    skip the first 20 steps, then idle 1, warm up 2 (profiled but thrown away), record 3, stop.
    None turns it off (yields None).

      CUDA: t.profiler records CPU ops and the CUDA kernels they launch (time + memory).
      MPS:  t.profiler has no MPS activity, so it only sees the CPU side (op dispatch/launch time).
            t.mps.profiler adds OS signposts for every Metal kernel: record the run in
            Xcode Instruments (Logging / os_signpost template) to see GPU-side times.
      CPU:  CPU ops only.

    Output: a trace in <run_dir>/torch_profile/ (open in TensorBoard or https://ui.perfetto.dev) and two
    tables (top ops by time, top ops by memory they allocate), logged and saved to <run_dir>/torch_profile.txt.
    """
    sched = cfg.get("torch_profile")
    if not sched:
        yield None
        return

    device = cfg["device"]
    cuda = device.startswith("cuda")
    activities = [t.profiler.ProfilerActivity.CPU]
    if cuda:
        activities.append(t.profiler.ProfilerActivity.CUDA)
    out_dir = os.path.join(run_dir, "torch_profile")
    txt_path = os.path.join(run_dir, "torch_profile.txt")

    def on_trace_ready(prof):
        t.profiler.tensorboard_trace_handler(out_dir, worker_name="train")(prof)
        table = prof.key_averages()
        text = "\n".join([
            "\nt.profiler: top ops by time",
            table.table(sort_by="cuda_time_total" if cuda else "cpu_time_total", row_limit=15),
            "t.profiler: top ops by memory allocated",
            table.table(sort_by="self_cuda_memory_usage" if cuda else "self_cpu_memory_usage", row_limit=10),
            f"trace saved in {out_dir}",
        ])
        log(text)
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    with ExitStack() as stack:
        if device == "mps":  # signposts cost ~nothing unless Instruments is recording
            stack.enter_context(t.mps.profiler.profile(mode="interval", wait_until_completed=False))
        prof = stack.enter_context(t.profiler.profile(
            activities=activities,
            schedule=t.profiler.schedule(**sched),
            on_trace_ready=on_trace_ready,
            record_shapes=True,   # input shapes per op (see which matmul is which)
            profile_memory=True,  # memory allocated / freed per op
            acc_events=True,      # keep events across the cycle (silences a warning)
        ))
        yield prof


def save_checkpoint(model, optimizer, iteration, out, scaler=None, config=None):
    obj = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),   # AdamW m, v and per-param step
        "iteration": iteration,                # needed to resume the LR schedule
    }
    if scaler is not None:
        obj["scaler"] = scaler.state_dict()    # AMP loss scale
    if config is not None:
        obj["config"] = config
    if isinstance(out, (str, os.PathLike)):
        tmp = f"{os.fspath(out)}.tmp"
        t.save(obj, tmp)
        os.replace(tmp, out)  # atomic: a Colab disconnect mid-save can't corrupt the last good checkpoint
    else:
        t.save(obj, out)


def load_checkpoint(src, model, optimizer, scaler=None, map_location=None):
    ckpt = t.load(src, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt["iteration"]


class RunLogger:
    """Callable logger: prints a message above the tqdm bar and appends it to a text file."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")  # append, so a resumed run keeps its earlier log

    def __call__(self, msg=""):
        tqdm.write(msg)
        self.f.write(msg + "\n")
        self.f.flush()  # keep the file current even if the run crashes / Colab disconnects

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()


def get_run_dir(cfg):
    """<ckpt_dir>/<run_name>. run_name=None -> a new timestamped run, or with resume=True the latest run."""
    root, name = cfg["ckpt_dir"], cfg.get("run_name")
    if name is None and cfg["resume"] and os.path.isdir(root):
        runs = [d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "last.pt"))]
        name = max(runs, key=lambda d: os.path.getmtime(os.path.join(root, d, "last.pt")), default=None)
    return os.path.join(root, name or time.strftime("%Y%m%d-%H%M%S"))


def train(cfg):
    t.manual_seed(cfg["seed"])
    # assert int(train_data.max()) < cfg["vocab_size"] and int(val_data.max()) < cfg["vocab_size"], \
    #     "token ids must be in [0, vocab_size): remap ord(ch) ids to 0..vocab_size-1"

    # everything for this run lives in run_dir: checkpoints, train_log.txt, profiler txt files + trace
    run_dir = get_run_dir(cfg)
    os.makedirs(run_dir, exist_ok=True)
    last_path = os.path.join(run_dir, "last.pt")   # full state, for resuming
    best_path = os.path.join(run_dir, "best.pt")   # weights only, lowest val loss
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2, default=str)

    with RunLogger(os.path.join(run_dir, "train_log.txt")) as log, LayerTracker(cfg, run_dir, log) as tracker:
        return _train(cfg, run_dir, last_path, best_path, log, tracker)


def _train(cfg, run_dir, last_path, best_path, log, tracker):
    device = cfg["device"]
    model = LLM(cfg["n_layers"], cfg["d_model"], cfg["vocab_size"], cfg["seq_len"],
                cfg["n_heads"], cfg["d_ff"], dropout=cfg["dropout"], device=device)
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
            x, y = get_batch(cfg["batch_size"], cfg["seq_len"], device, "train")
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
                # t0 = time.time()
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
                losses = estimate_loss(model, cfg, use_amp)
                pbar.set_description("train")
                history.append({"step": it, **losses})
                if losses["val"] < best_val:
                    best_val = losses["val"]
                    t.save({"model": model.state_dict(), "iteration": it, "val_loss": best_val, "config": cfg}, best_path)
                postfix.update(val=f"{losses['val']:.4f}", best_val=f"{best_val:.4f}")
                pbar.set_postfix(postfix)
                tracker.log(it, {"eval/train_loss": losses["train"], "eval/val_loss": losses["val"], "eval/best_val_loss": best_val})
                log(f"  eval step {it} | train {losses['train']:.4f} | val {losses['val']:.4f} | best val {best_val:.4f}")
                excluded += time.time() - e0

            if it % cfg["ckpt_interval"] == 0 or it == cfg["max_steps"]:
                e0 = time.time()
                save_checkpoint(model, opt, it, last_path, scaler=scaler, config=cfg)
                excluded += time.time() - e0

            if prof is not None:
                prof.step()  # tells the schedule a training step finished

            t0 = time.time()

    pbar.close()

    log(f"done | best val {best_val:.4f} | outputs in {run_dir}")
    return model, history


def default_cfg(**overrides):
    cfg = dict(
        # model: pre-LN, 10.7M params (same size as nanoGPT shakespeare_char)
        n_layers=6, d_model=384, n_heads=6, d_ff=1536, seq_len=256, vocab_size=65,
        dropout=0.12,  # embeddings, attention probs, attention output, MLP output
        # optimizer + schedule: nanoGPT shakespeare_char recipe (linear warmup + cosine decay)
        lr_max=1e-3, lr_min=1e-4, warmup_steps=100, max_steps=5000,
        beta1=0.9, beta2=0.99, eps=1e-9, weight_decay=0.1, max_grad_norm=1.0,
        # run
        batch_size=64, eval_interval=250, eval_iters=20, log_interval=25, ckpt_interval=500,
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
        device="cuda" if t.cuda.is_available() else ("mps" if t.backends.mps.is_available() else "cpu"),
    )
    cfg.update(overrides)
    return cfg


@t.no_grad()
def estimate_loss(model, cfg, use_amp):
    model.eval()
    out = {}
    for split in ("train", "val"):
        losses = t.zeros(cfg["eval_iters"])
        for i in range(cfg["eval_iters"]):
            x, y = get_batch(cfg["batch_size"], cfg["seq_len"], cfg["device"], split)
            with t.autocast(device_type="cuda", dtype=t.float16, enabled=use_amp):
                logits = model(x)
            losses[i] = llm_cross_entropy(logits.float(), y).item()
        out[split] = losses.mean().item()
    model.train()
    return out


def pad_query(query: list[str], pad_tok=" ")-> tuple[list[str], list[list[int]]]:
    n = len(max(query, key=lambda x: len(x)))
    valid_idx = []
    for i in range(len(query)):
        valid_idx.append([1] * n)
        for j in range(len(query[i]), n):
            query[i] += pad_tok
            valid_idx[i][j] = 0
    return query, valid_idx


if __name__ == "__main__":
    config = default_cfg()
    model, history = train(config)
