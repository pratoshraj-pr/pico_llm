import pytest
import torch as t

from pico_llm.config import default_cfg

TEXT = ("First Citizen:\nBefore we proceed any further, hear me speak.\n\nAll:\nSpeak, speak.\n" * 40)


@pytest.fixture
def text_file(tmp_path):
    path = tmp_path / "tiny.txt"
    path.write_text(TEXT, encoding="utf-8")
    return path


@pytest.fixture
def tiny_cfg(tmp_path, text_file):
    """A model small enough to train a few steps on CPU in about a second, with profilers and wandb off."""
    return default_cfg(
        data_path=str(text_file), n_layers=2, d_model=32, n_heads=2, d_ff=64, seq_len=16,
        batch_size=4, max_steps=6, warmup_steps=2, eval_interval=3, eval_iters=2, log_interval=2, ckpt_interval=3,
        ckpt_dir=str(tmp_path / "ckpt"), layer_profile=False, torch_profile=None, use_wandb=False,
        peak_flops=None, device="cpu",
    )


@pytest.fixture(autouse=True)
def _seed():
    t.manual_seed(0)
