"""Basic layers written from scratch (no torch.nn layers)."""

import math

import torch as t
from einops import einsum, rearrange


def init_weight(in_dim, out_dim, std=0.02, dtype=None, device=None):
    """(out_dim, in_dim) weight from a normal(0, std) truncated at +-3 std."""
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
    """Inverted dropout: zero each element with probability p in training and scale the rest by 1/(1-p),
    so eval (no dropout) needs no rescaling."""

    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        drop = t.rand_like(x) < self.p
        return x.masked_fill(drop, 0.0) * (1.0 / (1.0 - self.p))


class PositionalEmbedding(t.nn.Module):
    """Fixed sinusoidal positions for up to `seq_len` tokens."""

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
