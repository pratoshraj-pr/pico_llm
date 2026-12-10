"""Pre-norm Transformer block and the full decoder-only LM."""

import torch as t

from pico_llm.model.attention import MultiHeadAttention
from pico_llm.model.layers import Dropout, Embedding, LayerNorm, Linear, PositionalEmbedding, Relu


class TransformerBlock(t.nn.Module):
    """Pre-norm: x + mha(norm0(x)), then x + mlp(norm1(x)). The residual stream itself is never normalized."""

    def __init__(self, d_model, seq_len, n_heads, d_ff=2048, dropout=0.0, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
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
    """Returns logits (B, S, vocab_size). Inputs longer than `seq_len` are not supported (positional table size)."""

    def __init__(self, N, d_model, vocab_size, seq_len, n_heads, d_ff=2048, dropout=0.0, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.seq_len = seq_len
        self.pe = PositionalEmbedding(seq_len, d_model, **kw)
        self.emb = Embedding(vocab_size, d_model, **kw)
        self.emb_drop = Dropout(dropout)
        self.tf_block = t.nn.ModuleList(
            [TransformerBlock(d_model, seq_len, n_heads, d_ff, dropout=dropout, **kw) for i in range(N)]
        )
        self.norm = LayerNorm(d_model, **kw)  # pre-norm leaves the last block's output unnormalized
        self.l_out = Linear(d_model, vocab_size, **kw)

    def forward(self, x):
        x = self.emb_drop(self.emb(x) + self.pe(x))
        for tf in self.tf_block:
            x = tf(x)
        x = self.norm(x)
        out = self.l_out(x)
        return out

    @classmethod
    def from_cfg(cls, cfg, device=None):
        return cls(cfg["n_layers"], cfg["d_model"], cfg["vocab_size"], cfg["seq_len"],
                   cfg["n_heads"], cfg["d_ff"], dropout=cfg.get("dropout", 0.0), device=device)
