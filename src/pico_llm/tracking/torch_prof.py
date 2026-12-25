"""t.profiler (CUDA / MPS): kernel-level trace + op tables."""

import os
from contextlib import ExitStack, contextmanager

import torch as t


@contextmanager
def torch_profiler(cfg, run_dir, log=print):
    """Wrap the training loop; call prof.step() once per training step.

    cfg["torch_profile"] is the schedule, e.g. dict(skip_first=20, wait=1, warmup=2, active=3, repeat=1):
    skip the first 20 steps, then idle 1, warm up 2 (profiled but thrown away), record 3, stop.
    None turns it off (yields None).

      CUDA: t.profiler records CPU ops and the CUDA kernels they launch (time + memory).
      MPS:  t.profiler has no MPS activity, so it only sees the CPU side (op dispatch/launch time).
            t.mps.profiler adds OS signposts for every Metal kernel: record the run in
            Xcode Instruments (Logging / os_signpost template) to see GPU-side times.
      CPU:  CPU ops only.

    Output: a trace in <run_dir>/torch_profile/ (open in TensorBoard or https://ui.perfetto.dev) and two
    tables (top ops by time, top ops by memory they allocate), logged and saved to <run_dir>/torch_profile.txt.
    """
    sched = cfg.get("torch_profile")
    if not sched:
        yield None
        return

    device = cfg["device"]
    cuda = device.startswith("cuda")
    activities = [t.profiler.ProfilerActivity.CPU]
    if cuda:
        activities.append(t.profiler.ProfilerActivity.CUDA)
    out_dir = os.path.join(run_dir, "torch_profile")
    txt_path = os.path.join(run_dir, "torch_profile.txt")
    trace_path = os.path.join(run_dir, "trace.json")

    def on_trace_ready(prof):
        prof.export_chrome_trace(trace_path)
        t.profiler.tensorboard_trace_handler(out_dir, worker_name="train")(prof)
        table = prof.key_averages()
        text = "\n".join([
            "\nt.profiler: top ops by time",
            table.table(sort_by="cuda_time_total" if cuda else "cpu_time_total", row_limit=15),
            "t.profiler: top ops by memory allocated",
            table.table(sort_by="self_cuda_memory_usage" if cuda else "self_cpu_memory_usage", row_limit=10),
            f"trace saved in {out_dir}",
        ])
        log(text)
        with open(txt_path, "a", encoding="utf-8") as f:
            f.write(text + "\n")
        

    with ExitStack() as stack:
        if device == "mps":  # signposts cost ~nothing unless Instruments is recording
            stack.enter_context(t.mps.profiler.profile(mode="interval", wait_until_completed=False))
        prof = stack.enter_context(t.profiler.profile(
            activities=activities,
            schedule=t.profiler.schedule(**sched),
            on_trace_ready=on_trace_ready,
            record_shapes=True,   # input shapes per op (see which matmul is which)
            profile_memory=True,  # memory allocated / freed per op
            acc_events=True,      # keep events across the cycle (silences a warning)
        ))
        yield prof
