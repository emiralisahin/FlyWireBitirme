"""Sum readout for the graded DNp01 trigger: x_L + x_R > theta (membranes), on GradedLoom(inh_scale 0.15, lc_scale 2).
Membranes are recorded once per stimulus (loom 3 -> 60 deg over 500 ms at az 0 / +45 / -45; recede, static 30 deg disc,
translating disc, grey; 600 ms adapted to the first frame) and thresholds applied afterwards.
Appends to outputs/graded_dnp01_latency.txt."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.dual_brain import GradedLoom

gl = GradedLoom(warm_steps=120, inh_scale=0.15, lc_scale=2.0); g = gl.g
T, TL = 140, 100
rad = np.r_[np.linspace(3, 60, TL), np.full(T - TL, 60.0)]
ST = {"loom 0": lambda k: (0, 0, rad[k]), "loom +45": lambda k: (45, 0, rad[k]), "loom -45": lambda k: (-45, 0, rad[k]),
      "recede +45": lambda k: (45, 0, rad[::-1][k] if k < TL else 3.0), "static 30 +45": lambda k: (45, 0, 30),
      "translating": lambda k: (-60 + 120 * k / T, 0, 12), "grey": lambda k: None}
S = {}
for n, f in ST.items():
    gl.reset(gl.luminance(None, f(0))); xs = []
    with torch.no_grad():
        for k in range(T):
            gl.loom_step(gl.luminance(None, f(k))); xs.append(sum(g.x[gl.dnp01[s], 0].mean().item() for s in "LR"))
    S[n] = np.array(xs)
lines = ["\n== sum readout x_L + x_R > theta (inh 0.15 + LPLC2/LC4 x 2) ==",
         "  x_L + x_R range: " + ", ".join(f"{n} {v.min():.0f}..{v.max():.0f}" for n, v in S.items() if not n.startswith("loom")),
         "  x_L + x_R during looms before 300 ms: " + ", ".join(f"{n} {v[:60].min():.0f}..{v[:60].max():.0f}" for n, v in S.items() if n.startswith("loom"))]
for th in (-200, -150, -100, -50, -40, -30, -20, 0):
    cells = []
    for n, v in S.items():
        h = np.where(v > th)[0]
        if n.startswith("loom"):
            cells.append(f"{n}: " + ("-" if not len(h) else f"{h[0] * 5} ms ({rad[h[0]]:.0f} deg)"))
    fps = [n for n, v in S.items() if not n.startswith("loom") and (v > th).any()]
    lines.append(f"  theta {th:5d}: " + "; ".join(cells) + f" | false positives: {', '.join(fps) or 'none'}")
print("\n".join(lines))
with open(OUTPUT_DIR / "graded_dnp01_latency.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
