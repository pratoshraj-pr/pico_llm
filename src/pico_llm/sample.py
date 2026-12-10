"""Text generation from a trained model."""

import os

import torch as t

from pico_llm.data import CharTokenizer
from pico_llm.model import LLM


def sample_next_token(logits, temperature=1.0, top_p=1.0):
    """Sample one id per row of logits (B, V). temperature=0 is greedy; top_p keeps the smallest set of
    tokens whose probability reaches top_p. top_k is accepted but not used yet."""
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
def generate(model, idx, max_new_tokens, block_size=None, **sampling_kwargs):
    """Append max_new_tokens sampled ids to idx (B, S). The model sees at most the last block_size tokens
    (default: model.seq_len, the length of its positional table)."""
    block_size = block_size or getattr(model, "seq_len", None)
    for _ in range(max_new_tokens):
        ctx = idx if block_size is None else idx[:, -block_size:]
        logits = model(ctx)[:, -1, :]                  # (B, V)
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


def pad_query(query: list[str], pad_tok=" ") -> tuple[list[str], list[list[int]]]:
    """Right-pad every prompt to the longest one with pad_tok. Returns (padded prompts, valid mask) where
    valid[i][j] = 1 for real characters and 0 for padding (pass it as `valid_toks` to generate_padded)."""
    n = len(max(query, key=len))
    padded = [q + pad_tok * (n - len(q)) for q in query]
    valid = [[1] * len(q) + [0] * (n - len(q)) for q in query]
    return padded, valid


def load_for_sampling(ckpt_path, device="cpu"):
    """Build the model from a best.pt / last.pt checkpoint. Returns (model in eval mode, tokenizer, cfg)."""
    ckpt = t.load(ckpt_path, map_location=device)
    cfg = ckpt["config"]
    model = LLM.from_cfg(cfg, device=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    if "tokenizer" in ckpt:
        tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
    else:
        tokenizer = CharTokenizer.load(os.path.join(os.path.dirname(ckpt_path), "tokenizer.json"))
    return model, tokenizer, cfg
