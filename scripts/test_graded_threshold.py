"""Escape-threshold sweep for the graded DNp01 (flysim.dual_brain.GradedLoom). One run per stimulus records DNp01
L/R rate r = 10 tanh(relu(x)/10) and membrane x every 5 ms; thresholds are applied to the traces afterwards.
Loom: dark disc, half-angle 3 -> 60 deg linearly over 500 ms, then held 200 ms; 600 ms pre-adapted on the first
frame. Writes outputs/graded_threshold.txt."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.dual_brain import GradedLoom

gl = GradedLoom(warm_steps=120); g = gl.g
T, TL = 140, 100                                   # 700 ms; the loom grows during the first 100 steps
rad = np.r_[np.linspace(3, 60, TL), np.full(T - TL, 60.0)]
ST = {"loom az +45 (right)": lambda k: (45, 0, rad[k]), "loom az -45 (left)": lambda k: (-45, 0, rad[k]),
      "loom az 0 (centre)": lambda k: (0, 0, rad[k]), "loom az +20": lambda k: (20, 0, rad[k]),
      "loom az +80": lambda k: (80, 0, rad[k]), "loom az +45, el +30": lambda k: (45, 30, rad[k]),
      "recede az +45": lambda k: (45, 0, rad[::-1][k] if k < TL else 3.0),
      "static disc 30 deg az +45": lambda k: (45, 0, 30), "translating 12 deg disc": lambda k: (-60 + 120 * k / T, 0, 12),
      "grey": lambda k: None}
TH_R = (0.5, 0.3, 0.2, 0.1, 0.01)
TH_X = (-1.0, -50.0, -100.0, -150.0, -200.0, -250.0)                        # membrane x, the threshold below firing (r > 0 iff x > 0)
tr = {}
for name, disc in ST.items():
    f0 = gl.luminance(None, disc(0)); gl.reset(f0)
    xs = []
    with torch.no_grad():
        for k in range(T):
            gl.loom_step(gl.luminance(None, disc(k)))
            xs.append([g.x[gl.dnp01[s], 0].mean().item() for s in "LR"])
    tr[name] = np.array(xs)
rate = lambda x: 10 * np.tanh(np.maximum(x, 0) / 10)
lines = ["Graded DNp01 threshold sweep (first crossing, either side; loom half-angle 3 -> 60 deg over 500 ms)", ""]
lines.append("membrane x minimum-to-maximum over the whole 700 ms for non-loom stimuli: " + ", ".join(
    f"{n}: {v.min():.0f}..{v.max():.0f}" for n, v in tr.items() if not n.startswith("loom")))
lines.append("membrane x range before the loom reaches 30 deg (steps 0-47): " + ", ".join(
    f"{n.split(' (')[0]}: L {v[:47, 0].min():+.1f}..{v[:47, 0].max():+.1f} R {v[:47, 1].min():+.1f}..{v[:47, 1].max():+.1f}" for n, v in tr.items() if "loom" in n))
for kind, ths in (("rate r", TH_R), ("membrane x", TH_X)):
    lines.append(f"\n== threshold on {kind} ==")
    for th in ths:
        cells = []
        for name, x in tr.items():
            v = rate(x) if kind == "rate r" else x
            hit = np.where(v.max(1) > th)[0]
            if not len(hit):
                cells.append(f"{name}: -")
            else:
                k = hit[0]; side = "LR"[int(v[k].argmax())]
                cells.append(f"{name}: {k * 5} ms {side}" + (f" ({rad[k]:.0f} deg)" if name.startswith("loom") else ""))
        lines.append(f"  {th:+g}: " + "; ".join(cells))
print("\n".join(lines))
(OUTPUT_DIR / "graded_threshold.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
