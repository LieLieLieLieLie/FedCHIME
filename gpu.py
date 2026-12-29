"""Keeps the whole card below 90 % of its memory, other programs included.

cap(workers) divides what the 90 % budget leaves after the other programs between
the given number of simultaneous experiment processes and limits this process to
its share. One card is used: the first one, or the one named by CUDA_VISIBLE_DEVICES.
"""
import os
import time

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")          # the same numbering in CUDA and NVML
import pynvml
import torch

LIMIT = 0.90
CTX_MB = 700          # CUDA context of one process, not counted by the allocator


def handle():
    pynvml.nvmlInit()
    d = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip() or "0"
    return pynvml.nvmlDeviceGetHandleByIndex(int(d)) if d.isdigit() else pynvml.nvmlDeviceGetHandleByUUID(d.encode())


def usage():
    m = pynvml.nvmlDeviceGetMemoryInfo(handle())
    return m.used / 2 ** 20, m.total / 2 ** 20


def cap(workers=None):
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: install the CUDA build of PyTorch from requirements.txt and check the driver")
    workers = workers or int(os.environ.get("CHIME_WORKERS", "1"))
    used, total = usage()
    other = float(os.environ.get("CHIME_OTHER_MB", used))         # measured once, before any worker starts
    share = (LIMIT * total - max(other, 1500) - 300 - CTX_MB * workers) / workers
    if share < 1500:
        raise SystemExit(f"not enough free GPU memory under the 90 % limit ({used:.0f} of {total:.0f} MB in use)")
    torch.cuda.set_per_process_memory_fraction(min(share / total, LIMIT))
    return share


def guard(limit=0.885, patience=180):
    """Called between runs: waits while the whole card, all programs included, is close to the limit."""
    for _ in range(patience):
        used, total = usage()
        if used < limit * total:
            return used / total
        torch.cuda.empty_cache()
        time.sleep(1)
    raise SystemExit("card stays close to the 90 % limit; restart with fewer workers")


def watch(path, stop, every=2.0):
    """Logs time, memory of the whole card (MB) and utilization (%) until `stop` is set."""
    h = handle()
    with open(path, "a") as f:
        while not stop.wait(every):
            m = pynvml.nvmlDeviceGetMemoryInfo(h)
            f.write(f"{time.time():.0f},{m.used / 2 ** 20:.0f},{m.total / 2 ** 20:.0f},{pynvml.nvmlDeviceGetUtilizationRates(h).gpu}\n")
            f.flush()
