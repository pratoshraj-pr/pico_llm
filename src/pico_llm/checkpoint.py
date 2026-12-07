import os

import torch as t


def save_checkpoint(model, optimizer, iteration, out, scaler=None, config=None, tokenizer=None):
    obj = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),   # AdamW m, v and per-param step
        "iteration": iteration,                # needed to resume the LR schedule
    }
    if scaler is not None:
        obj["scaler"] = scaler.state_dict()    # AMP loss scale
    if config is not None:
        obj["config"] = config
    if tokenizer is not None:
        obj["tokenizer"] = tokenizer.to_dict()  # so sampling can decode without the dataset
    if isinstance(out, (str, os.PathLike)):
        tmp = f"{os.fspath(out)}.tmp"
        t.save(obj, tmp)
        os.replace(tmp, out)  # atomic: a Colab disconnect mid-save can't corrupt the last good checkpoint
    else:
        t.save(obj, out)


def load_checkpoint(src, model, optimizer, scaler=None, map_location=None):
    """Restore model, optimizer (and AMP scaler) state in place. Returns the saved iteration."""
    ckpt = t.load(src, map_location=map_location)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt["iteration"]
