"""Cross-excitation between the two DNp01 (in memory, after each graded step): x_L += k max(0, x_R), x_R += k max(0, x_L),
on GradedLoom(inh_scale 0.15, lc_scale 2). Loom 3 -> 60 deg over 500 ms (az 0 / +45 / -45) and the false-positive
stimuli of test_graded_dnp01_latency.py; escape = max(L, R) rate > 0.5. Also logs both DNp01 membranes during the
centred loom. Appends to outputs/graded_dnp01_latency.txt."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.dual_brain import GradedLoom

gl = GradedLoom(warm_steps=120, inh_scale=0.15, lc_scale=2.0); g = gl.g
L, R = gl.dnp01["L"], gl.dnp01["R"]
T, TL = 140, 100
rad = np.r_[np.linspace(3, 60, TL), np.full(T - TL, 60.0)]
ST = {"loom 0": lambda k: (0, 0, rad[k]), "loom +45": lambda k: (45, 0, rad[k]), "loom -45": lambda k: (-45, 0, rad[k]),
      "recede +45": lambda k: (45, 0, rad[::-1][k] if k < TL else 3.0), "static 30 +45": lambda k: (45, 0, 30),
      "translating": lambda k: (-60 + 120 * k / T, 0, 12), "grey": lambda k: None}


def run(disc, kx):
    gl.reset(gl.luminance(None, disc(0))); hit, xs = None, []
    with torch.no_grad():
        for k in range(T):
            gl.loom_step(gl.luminance(None, disc(k)))
            xl, xr = g.x[L, 0].mean().clamp(min=0), g.x[R, 0].mean().clamp(min=0)
            g.x[L, 0] += kx * xr; g.x[R, 0] += kx * xl
            r = g.rate()[:, 0]; xs.append((g.x[L, 0].mean().item(), g.x[R, 0].mean().item()))
            if hit is None and max(r[L].mean().item(), r[R].mean().item()) > 0.5:
                hit = k
    return hit, np.array(xs)


lines = ["\n== cross-excitation x_L += k max(0, x_R) (and back), inh 0.15 + LPLC2/LC4 x 2 =="]
for kx in (0.0, 0.05, 0.1, 0.2, 0.5):
    cells, fps = [], []
    for n, f in ST.items():
        h, xs = run(f, kx)
        if n.startswith("loom"):
            cells.append(f"{n}: " + ("-" if h is None else f"{h * 5} ms ({rad[h]:.0f} deg)"))
        elif h is not None:
            fps.append(n)
        if n == "loom 0":
            x0 = xs
    lines.append(f"  k {kx:<4}: " + "; ".join(cells) + f" | false positives: {', '.join(fps) or 'none'}")
lines.append("  centred loom, both DNp01 membranes every 50 ms (k 0.5): L " + " ".join(f"{v:.0f}" for v in x0[::10, 0])
             + " | R " + " ".join(f"{v:.0f}" for v in x0[::10, 1]))
print("\n".join(lines))
with open(OUTPUT_DIR / "graded_dnp01_latency.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
