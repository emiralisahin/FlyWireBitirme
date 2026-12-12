"""Diagnostic: do the flyvis graded T4/T5 outputs carry an expansion signal? (flyvis alone, no LIF)
Ideal radial readout (hand-built, NOT a model of LPLC2): each T4/T5 cell is weighted by the cosine between
its type's preferred direction (outputs/flyvis_graded_pd.npy, flyvis frame) and the outward radial direction
at its column; E = sum over cells and the 500 ms window of relu(v) x cosine. Expansion should give E > 0,
contraction E < 0. Stimuli as scripts/test_flyvis_graded.py. Appends to outputs/flyvis_graded.txt."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.flyvis_graded import FlyvisGraded
from flysim.looming_brain import bar, disc
from scripts.looming_brain_diagnostic import loom_radius
from scripts.test_lc_drive import T

f = FlyvisGraded(); xy = f.col_xy()
pdv = np.load(OUTPUT_DIR / "flyvis_graded_pd.npy", allow_pickle=True).item()
cells, w = [], []
col = {(u, v): k for k, (u, v) in enumerate(map(tuple, f.col_uv))}
for t, ang in pdv.items():
    for i in f.of_type(t):
        p = xy[col[(f.u[i], f.v[i])]]
        if np.hypot(*p) < 1:
            continue
        cells.append(i); w.append(np.cos(np.radians(ang) - np.arctan2(p[1], p[0])))
cells = torch.as_tensor(cells, device=f.dev); w = torch.as_tensor(np.array(w, np.float32), device=f.dev)
ST = {"baseline": lambda t: (lambda p, s: np.ones(len(p), np.float32)),
      "loom": lambda t: disc((0, 0), loom_radius(t)), "recede": lambda t: disc((0, 0), loom_radius(T - 1 - t)),
      "bar": lambda t: bar(-60 + 0.24 * t)}
lines = ["\n== ideal radial readout of flyvis T4/T5 (diagnostic; hand-built weights, not LPLC2) =="]
for c, at in ST.items():
    f.reset(); one = torch.ones(len(xy), device=f.dev)
    for _ in range(300):
        f.step(one)
    E = pos = neg = 0.0
    for t in range(T):
        a = torch.relu(f.step(torch.as_tensor(at(t)(xy, "left"), device=f.dev)))[cells]
        E += float((a * w).sum()); pos += float((a * w.clamp(min=0)).sum()); neg += float((a * (-w).clamp(min=0)).sum())
    lines.append(f"  {c:8s} E = {E:+10.1f}  (outward-preferring {pos:9.1f}, inward-preferring {neg:9.1f}, ratio {pos / neg:.3f})")
print("\n".join(lines))
with open(OUTPUT_DIR / "flyvis_graded.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
