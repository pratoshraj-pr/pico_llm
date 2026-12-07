import os

import torch as t

from pico_llm.sample import generate, load_for_sampling
from pico_llm.train import train


def test_train_resume_and_sample(tiny_cfg):
    model, history = train({**tiny_cfg, "run_name": "smoke"})
    run_dir = os.path.join(tiny_cfg["ckpt_dir"], "smoke")
    for name in ("last.pt", "best.pt", "config.json", "tokenizer.json", "train_log.txt"):
        assert os.path.exists(os.path.join(run_dir, name)), name
    assert [h["step"] for h in history] == [3, 6]

    # resume continues from the saved iteration
    _, history2 = train({**tiny_cfg, "run_name": "smoke", "resume": True, "max_steps": 9})
    assert [h["step"] for h in history2] == [9]

    # sampling past seq_len works because generate crops the context
    model, tok, cfg = load_for_sampling(os.path.join(run_dir, "best.pt"))
    idx = t.tensor([tok.encode("First")])
    out = generate(model, idx, max_new_tokens=cfg["seq_len"] + 5, temperature=0.8, top_p=0.9)
    assert out.shape == (1, 5 + cfg["seq_len"] + 5)
    assert isinstance(tok.decode(out[0]), str)


def test_layer_profiler_and_torch_profiler(tiny_cfg):
    cfg = {**tiny_cfg, "run_name": "prof", "layer_profile": True, "profile_steps": (1, 3),
           "torch_profile": dict(skip_first=1, wait=0, warmup=1, active=1, repeat=1)}
    train(cfg)
    run_dir = os.path.join(tiny_cfg["ckpt_dir"], "prof")
    with open(os.path.join(run_dir, "layer_profile.txt"), encoding="utf-8") as f:
        report = f.read()
    assert "tf_block.0.mha.scores" in report and "whole training step" in report
    assert os.path.exists(os.path.join(run_dir, "torch_profile.txt"))
