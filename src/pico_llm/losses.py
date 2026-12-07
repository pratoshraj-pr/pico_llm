import torch as t
from einops import rearrange


def llm_cross_entropy(x, y):
    """Mean next-token cross-entropy. x: logits (B, S, V), y: target ids (B, S)."""
    x = rearrange(x, "b s v -> (b s) v")
    y = rearrange(y, "b s -> (b s)")

    x = x - x.amax(dim=-1, keepdim=True)
    loss = x - t.log(t.sum(t.exp(x), dim=-1, keepdim=True))
    loss = loss[t.arange(y.size(0)), y].mean()
    return -loss
