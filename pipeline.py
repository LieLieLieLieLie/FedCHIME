"""Runs all experiments and writes all tables and figures:  python pipeline.py [--workers 2] [--first 0] [--last 9]

Stages: 0 main (trains the 225 networks), 1 same, 2 ablation, 3 events, 4 theory and figure data, 5 scale (trains
networks for other numbers of owners), 6 sweep, 7 Monte Carlo error, 8 timing, 9 bootstrap, tables, figures, numbers.

All workers share one budget: the card, other programs included, stays below 90 % of its memory. The memory of the
other programs is measured once before any worker starts. A watcher logs the whole card every two seconds; if three
samples in a row exceed the limit, or a worker fails, the stage continues with one worker less. run_all.py resumes,
so a restart computes nothing twice."""
import argparse
import os
import subprocess
import sys
import threading
import time

import torch

import data
import download_data
import gpu
from paths import HERE, LOG

S5, S3 = ["--seeds", "0", "1", "2", "3", "4"], ["--seeds", "0", "1", "2"]
suite = lambda name, *a: ["run_all.py", "--eval", "test", "--suite", name, *a]
STAGES = [                                   # one command: split into shards; list of commands: run as they are
    suite("main", *S5),
    suite("same", *S5),
    suite("ablation", *S5),
    suite("events", *S5),
    [["theory.py"], ["post.py"]],
    suite("scale", *S3, "--datasets", "METR-LA", "KnowAir"),
    suite("sweep", *S3),
    [["mc_error.py"]],
    [["cost.py"]],
    [["rescore.py"], ["infer.py"], ["tables.py"], ["plots.py"], ["facts.py"]],
]
ORDERED = {9}                                # commands of these stages need the results of the previous one


def prepare():
    """Checks the environment and builds the data cache before several processes read it."""
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device: install the CUDA build of PyTorch from requirements.txt and check the driver")
    for name in data.DATASETS:
        if not os.path.exists(os.path.join(data.CACHE, name + ".npz")):
            miss = [f for f in download_data.FILES if download_data.FILES[f][0] == name and not os.path.exists(os.path.join(data.RAW, f))]
            if miss:
                raise SystemExit(f"{name}: {', '.join(miss)} not found in data/raw; run python download_data.py")
            print(f"preparing {name}", flush=True)
            data.load(name)


def run(s, attempt, cmds, n, other):
    """Runs the commands, at most n at a time; returns those that failed."""
    env = dict(os.environ, CHIME_WORKERS=str(n), CHIME_OTHER_MB=other)
    wait, live, bad, over = list(enumerate(cmds)), [], [], 0
    while wait or live:
        while wait and len(live) < n:
            i, c = wait.pop(0)
            f = os.path.join(LOG, f"stage{s}_{i}_{attempt}")
            with open(f + ".log", "w") as o, open(f + ".err", "w") as e:
                p = subprocess.Popen([sys.executable, "-u"] + c, cwd=HERE, env=env, stdout=o, stderr=e, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            live.append((c, p, f))
        time.sleep(1)
        used, total = gpu.usage()
        over = over + 1 if used > gpu.LIMIT * total else 0
        if over >= 3 and len(live) > 1:
            live[-1][1].terminate()                                                  # own worker only
            over = 0
            print(f"stage {s}: {used:.0f} MB in use, one worker stopped", flush=True)
        for j in [j for j in live if j[1].poll() is not None]:
            live.remove(j)
            if j[1].returncode:
                bad.append(j[0])
                print(f"stage {s}: {' '.join(j[0])} failed, see {j[2]}.err", flush=True)
                if s in ORDERED:
                    return [j[0]] + [c for _, c in wait]
    return bad


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--workers", type=int, default=2, help="simultaneous processes, at most 8")
    a.add_argument("--first", type=int, default=0)
    a.add_argument("--last", type=int, default=len(STAGES) - 1)
    a = a.parse_args()
    prepare()
    other, stop = os.environ.get("CHIME_OTHER_MB") or str(int(gpu.usage()[0])), threading.Event()
    threading.Thread(target=gpu.watch, args=(os.path.join(LOG, "gpu.csv"), stop), daemon=True).start()
    try:
        for s in range(a.first, a.last + 1):
            stage, n, t0, todo = STAGES[s], min(max(a.workers, 1), 8), time.time(), None
            shards = isinstance(stage[0], str)
            for attempt in range(6):
                n = 1 if s in ORDERED else n
                todo = run(s, attempt, [stage + ["--shard", f"{i}/{n}"] for i in range(n)] if shards else todo or stage, n, other)
                print(f"stage {s} attempt {attempt}: {len(todo)} commands failed, {time.time() - t0:.0f} s", flush=True)
                if not todo:
                    break
                n = max(1, n - 1)
            else:
                raise SystemExit(f"stage {s} keeps failing")
    finally:
        stop.set()


if __name__ == "__main__":
    main()
