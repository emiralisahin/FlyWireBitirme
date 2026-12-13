"""Strict false-positive check for one graded DNp01 setting (PROJECT_STATE 16.39). Same stimuli and trigger rule as
scripts/test_graded_dnp01_latency.py (item 31): dark disc 3 -> 60 deg half-angle over 500 ms then held, 600 ms adapted
to the first frame; escape = DNp01 rate > 0.5 (either side). Scales are applied in memory by GradedLoom (W unchanged).

    python scripts/test_graded_fp.py --inh 0.15 --lc 8 --pv 0.1
Appends one line per setting to outputs/clearance/strict_fp.txt."""
import argparse, sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.dual_brain import GradedLoom

ap = argparse.ArgumentParser()
ap.add_argument("--inh", type=float, default=0.15); ap.add_argument("--lc", type=float, default=2.0); ap.add_argument("--pv", type=float, default=1.0)
a = ap.parse_args()
gl = GradedLoom(warm_steps=120, inh_scale=a.inh, lc_scale=a.lc, pvlp010_scale=a.pv)
T, TL = 140, 100
rad = np.r_[np.linspace(3, 60, TL), np.full(T - TL, 60.0)]
LOOM = {"loom +45": lambda k: (45, 0, rad[k]), "loom -45": lambda k: (-45, 0, rad[k]), "loom 0": lambda k: (0, 0, rad[k])}
FP = {"recede +45": lambda k: (45, 0, rad[::-1][k] if k < TL else 3.0), "static 30 +45": lambda k: (45, 0, 30),
      "translating": lambda k: (-60 + 120 * k / T, 0, 12), "grey": lambda k: None}


def first(disc):
    gl.reset(gl.luminance(None, disc(0)))
    with torch.no_grad():
        for k in range(T):
            (dl, dr), _ = gl.loom_step(gl.luminance(None, disc(k)))
            if max(dl, dr) > 0.5:
                return k
    return None


cells = [f"{n}: " + ("-" if (k := first(f)) is None else f"{k * 5} ms ({rad[k]:.0f} deg)") for n, f in LOOM.items()]
fps = [n for n, f in FP.items() if first(f) is not None]
line = f"inh {a.inh} lc {a.lc} pv {a.pv}: " + "; ".join(cells) + f" | fires on: {', '.join(fps) or 'none'}"
print(line)
with open(Path(__file__).resolve().parent.parent / "outputs/clearance/strict_fp.txt", "a", encoding="utf-8") as fh:
    fh.write(line + "\n")
