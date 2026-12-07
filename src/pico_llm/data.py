"""Dataset download, character tokenizer, train/val split and random batches."""

import json
import os

import requests
import torch as t

TINYSHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download_tinyshakespeare(path, url=TINYSHAKESPEARE_URL, overwrite=False):
    """Fetch the dataset to `path` (skipped if it exists). Returns `path`."""
    if os.path.exists(path) and not overwrite:
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    resp = requests.get(url, timeout=60)
    resp.raise_for_status()
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(resp.text)
    os.replace(tmp, path)
    return path


def load_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


class CharTokenizer:
    """One id per distinct character, ids 0..vocab_size-1 in sorted character order."""

    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        try:
            return [self.stoi[ch] for ch in text]
        except KeyError as e:
            raise ValueError(f"character {e.args[0]!r} is not in the vocabulary") from None

    def decode(self, ids):
        if isinstance(ids, t.Tensor):
            ids = ids.tolist()
        return "".join(self.chars[i] for i in ids)

    def to_dict(self):
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, d):
        return cls(d["chars"])

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


def load_splits(path, val_frac=0.1, tokenizer=None):
    """Read `path`, tokenize it once and split it. Returns (train_ids, val_ids, tokenizer); ids are 1-D long tensors.
    The tokenizer is built from the whole text (train + val) unless one is given."""
    text = load_text(path)
    tokenizer = tokenizer or CharTokenizer.from_text(text)
    ids = t.tensor(tokenizer.encode(text), dtype=t.long)
    n_train = int(len(ids) * (1 - val_frac))
    return ids[:n_train], ids[n_train:], tokenizer


def get_batch(data, B, S, device=None):
    """B random windows of length S from the 1-D token tensor `data`; y is x shifted by one token."""
    ix = t.randint(len(data) - S - 1, (B,))          # leaves room for the shifted y
    x = t.stack([data[i     : i + S]     for i in ix])   # (B, T)
    y = t.stack([data[i + 1 : i + S + 1] for i in ix])   # (B, T)
    return x.to(device), y.to(device)
