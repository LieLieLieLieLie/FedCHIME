"""Folders. Everything the scripts produce goes to `outputs` next to the code; the environment variable CHIME_RESULTS
selects another folder (absolute, or relative to the repository). Missing folders are created on import."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.normpath(os.path.join(HERE, os.environ.get("CHIME_RESULTS") or "outputs"))
MOD, FIG, TAB, LOG = (os.path.join(RES, d) for d in ("models", "figures", "tables", "logs"))
CKPT, SERIES = os.path.join(MOD, "ckpt"), os.path.join(MOD, "series")
for _d in (CKPT, SERIES, FIG, TAB, LOG):
    os.makedirs(_d, exist_ok=True)
