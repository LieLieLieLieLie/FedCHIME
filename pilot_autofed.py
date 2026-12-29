"""Which causal prompt normalization does AutoFed get? Compared by validation loss only, seed 0, all networks.

running: training-period statistics stored after every aggregation; origin: statistics over the owner's sensors
at one origin. The comparison selected fl.AUTOFED_NORM = "running". python pilot_autofed.py [i/n]
-> outputs/models/pilot_autofed"""
import json
import os
import sys

import gpu
gpu.cap()
import torch
import fl
from data import DATASETS, Panel
from paths import MOD

OUT = os.path.join(MOD, "pilot_autofed")
os.makedirs(OUT, exist_ok=True)
i, n = map(int, (sys.argv[1] if len(sys.argv) > 1 else "0/1").split("/"))
for ds, norm in [(d, m) for d in DATASETS for m in ("running", "origin")][i::n]:
    f = os.path.join(OUT, f"{ds}_{norm}.json")
    if os.path.exists(f):
        continue
    gpu.guard()
    net, info = fl.train(Panel(ds, seed=0), "AutoFed", seed=0, norm=norm)
    torch.save(dict(sd=net.state_dict(), info=info, norm=norm), os.path.join(OUT, f"{ds}_{norm}.pth"))
    json.dump(dict(dataset=ds, norm=norm, val=info["val"], train_s=info["train_s"], hist=info["hist"]), open(f, "w"))
    print(ds, norm, round(info["val"], 5), round(info["train_s"]), flush=True)
