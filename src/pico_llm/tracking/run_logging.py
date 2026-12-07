import os
import time

from tqdm.auto import tqdm  # notebook widget in Jupyter/Colab, text bar in a terminal


class RunLogger:
    """Callable logger: prints a message above the tqdm bar and appends it to a text file."""

    def __init__(self, path):
        self.f = open(path, "a", encoding="utf-8")  # append, so a resumed run keeps its earlier log

    def __call__(self, msg=""):
        tqdm.write(msg)
        self.f.write(msg + "\n")
        self.f.flush()  # keep the file current even if the run crashes / Colab disconnects

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.f.close()


def get_run_dir(cfg):
    """<ckpt_dir>/<run_name>. run_name=None -> a new timestamped run, or with resume=True the latest run."""
    root, name = cfg["ckpt_dir"], cfg.get("run_name")
    if name is None and cfg["resume"] and os.path.isdir(root):
        runs = [d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, "last.pt"))]
        name = max(runs, key=lambda d: os.path.getmtime(os.path.join(root, d, "last.pt")), default=None)
    return os.path.join(root, name or time.strftime("%Y%m%d-%H%M%S"))
