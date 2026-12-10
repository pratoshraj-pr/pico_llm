"""Causal multi-head self-attention.

Each step (QKV projection, scores, softmax, attention x V, output projection) is its own small module so the
per-layer profiler and the W&B activation hooks see them as separate layers.
"""

import math

import torch as t
from einops import einsum, rearrange

from pico_llm.model.layers import Dropout, Softmax, init_weight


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
