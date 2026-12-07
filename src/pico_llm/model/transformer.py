"""Post-norm Transformer block and the full decoder-only LM."""

import torch as t

from pico_llm.model.attention import MultiHeadAttention
from pico_llm.model.layers import Embedding, LayerNorm, Linear, PositionalEmbedding, Relu


class TransformerBlock(t.nn.Module):
    def __init__(self, d_model, seq_len, n_heads, d_ff=2048, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.mha = MultiHeadAttention(d_model, n_heads, **kw)
        self.norm0 = LayerNorm(d_model, **kw)
        self.l0 = Linear(d_model, d_ff, **kw)
        self.l1 = Linear(d_ff, d_model, **kw)
        self.relu = Relu()
        self.norm1 = LayerNorm(d_model, **kw)

    def forward(self, x):
        x = self.norm0(x + self.mha(x))
        out = self.norm1(x + self.l1(self.relu(self.l0(x))))
        return out


class LLM(t.nn.Module):
    """Returns logits (B, S, vocab_size). Inputs longer than `seq_len` are not supported (positional table size)."""

    def __init__(self, N, d_model, vocab_size, seq_len, n_heads, d_ff=2048, dtype=None, device=None):
        super().__init__()
        kw = dict(dtype=dtype, device=device)
        self.seq_len = seq_len
        self.pe = PositionalEmbedding(seq_len, d_model, **kw)
        self.emb = Embedding(vocab_size, d_model, **kw)
        self.tf_block = t.nn.ModuleList(
            [TransformerBlock(d_model, seq_len, n_heads, d_ff, **kw) for i in range(N)]
        )
        self.l_out = Linear(d_model, vocab_size, **kw)

    def forward(self, x):
        x = self.emb(x) + self.pe(x)
        for tf in self.tf_block:
            x = tf(x)
        out = self.l_out(x)
        return out

    @classmethod
    def from_cfg(cls, cfg, device=None):
        return cls(cfg["n_layers"], cfg["d_model"], cfg["vocab_size"], cfg["seq_len"],
                   cfg["n_heads"], cfg["d_ff"], device=device)
