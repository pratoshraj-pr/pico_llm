"""`pico-llm` command line: download | train | sample."""

import argparse

import torch as t

from pico_llm.config import default_cfg, default_device, load_config
from pico_llm.data import TINYSHAKESPEARE_URL, download_tinyshakespeare


def cmd_download(args):
    path = download_tinyshakespeare(args.out, url=args.url, overwrite=args.force)
    print(f"dataset at {path}")


def cmd_train(args):
    from pico_llm.train import train

    cfg = load_config(args.config, args.set)
    train(cfg)


def cmd_sample(args):
    from pico_llm.sample import generate, load_for_sampling

    if args.seed is not None:
        t.manual_seed(args.seed)
    device = args.device or default_device()
    model, tokenizer, _ = load_for_sampling(args.ckpt, device=device)
    idx = t.tensor([tokenizer.encode(args.prompt)], dtype=t.long, device=device)
    out = generate(model, idx, args.max_new_tokens, temperature=args.temperature, top_p=args.top_p)
    print(tokenizer.decode(out[0]))


def build_parser():
    p = argparse.ArgumentParser(prog="pico-llm", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="fetch the tinyshakespeare text")
    d.add_argument("--out", default=default_cfg()["data_path"], help="where to save it")
    d.add_argument("--url", default=TINYSHAKESPEARE_URL, help="source URL (default: karpathy/char-rnn)")
    d.add_argument("--force", action="store_true", help="download again even if the file exists")
    d.set_defaults(func=cmd_download)

    tr = sub.add_parser("train", help="train a model")
    tr.add_argument("--config", "-c", default=None, help="YAML file with config overrides")
    tr.add_argument("--set", "-s", action="append", default=[], metavar="KEY=VALUE",
                    help="override one config key, repeatable; dotted keys reach nested dicts (wandb.mode=offline)")
    tr.set_defaults(func=cmd_train)

    s = sub.add_parser("sample", help="generate text from a checkpoint")
    s.add_argument("--ckpt", required=True, help="path to best.pt or last.pt")
    s.add_argument("--prompt", default="\n")
    s.add_argument("--max-new-tokens", type=int, default=500)
    s.add_argument("--temperature", type=float, default=1.0, help="0 = greedy")
    s.add_argument("--top-p", type=float, default=1.0)
    s.add_argument("--device", default=None, help="default: cuda > mps > cpu")
    s.add_argument("--seed", type=int, default=None)
    s.set_defaults(func=cmd_sample)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
