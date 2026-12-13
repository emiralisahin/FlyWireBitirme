"""16.43: DNp01 L / R rate on a uniform grey field (no disc) after the 600 ms GradedLoom warm-up, VNC on vs off
(FLYSIM_NO_VNC=1). Appends to outputs/clearance/vnc_off/dnp01_grey.txt."""
import os, sys
from pathlib import Path
import torch
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT))
from flysim.dual_brain import GradedLoom
gl = GradedLoom(warm_steps=120, inh_scale=0.15, lc_scale=8.0); g = gl.g
grey = gl.luminance(None, None)[:, None]
with torch.no_grad():
    g.reset(1); rates = []
    for k in range(220):                                   # 600 ms warm-up + 500 ms more, grey only
        r = g.step(g.ext(grey))
        if k in (0, 40, 119, 219): rates.append((k * 5 + 5, *(float(r[gl.dnp01[s]].mean()) for s in "LR")))
line = f"{'VNC off' if os.environ.get('FLYSIM_NO_VNC') == '1' else 'VNC on'}: DNp01 rate on grey (t ms, L, R; theta {gl.theta}): " + \
       "; ".join(f"{t} ms {a:.2f} / {b:.2f}" for t, a, b in rates)
print(line); open(ROOT / "outputs/clearance/vnc_off/dnp01_grey.txt", "a", encoding="utf-8").write(line + "\n")
