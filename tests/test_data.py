from pathlib import Path

import pytest
import torch as t

from pico_llm.config import load_config, parse_overrides
from pico_llm.data import CharTokenizer, get_batch, load_splits

CONFIG = Path(__file__).parents[1] / "configs" / "tinyshakespeare.yaml"


def test_tokenizer_round_trip(tmp_path):
    tok = CharTokenizer.from_text("hello world")
    assert tok.vocab_size == len(set("hello world"))
    assert tok.decode(tok.encode("low hold")) == "low hold"
    tok.save(tmp_path / "tok.json")
    assert CharTokenizer.load(tmp_path / "tok.json").chars == tok.chars
    with pytest.raises(ValueError):
        tok.encode("z")


def test_load_splits(text_file):
    train_ids, val_ids, tok = load_splits(text_file, val_frac=0.1)
    n = len(text_file.read_text(encoding="utf-8"))
    assert len(train_ids) == int(n * 0.9) and len(train_ids) + len(val_ids) == n
    assert train_ids.dtype == t.long and int(train_ids.max()) < tok.vocab_size


def test_get_batch_shifted_by_one():
    data = t.arange(100)
    x, y = get_batch(data, B=8, S=10)
    assert x.shape == y.shape == (8, 10)
    assert t.equal(y, x + 1)


def test_overrides_are_typed():
    o = parse_overrides(["lr_max=3e-4", "use_wandb=true", "torch_profile=null", "wandb.mode=offline",
                         "profile_steps=[1, 3]", "device=cuda"])
    assert o == {"lr_max": 3e-4, "use_wandb": True, "torch_profile": None, "wandb": {"mode": "offline"},
                 "profile_steps": [1, 3], "device": "cuda"}


def test_load_config_yaml_and_overrides():
    cfg = load_config(CONFIG, ["max_steps=10", "wandb.mode=offline"])
    assert cfg["lr_max"] == 1e-3 and isinstance(cfg["eps"], float)
    assert cfg["max_steps"] == 10
    assert cfg["wandb"] == {"project": "cs336-tinyshakespeare", "entity": None, "mode": "offline"}
    with pytest.raises(KeyError):
        load_config(None, ["lr_maxx=1"])
