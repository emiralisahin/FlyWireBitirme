"""Why a loom next to the light is missed (graded model of DualBrain). Left loom at az -45 (l/v 0.25, 1 s,
600 ms pre-adapted on the first frame) with no light, light at +20 (az -20, same eye) and light at -20 (other
eye), light luminance 1.0 / 0.75 / 0.6. Per condition: lamina L1 / L2 / L3 rate and membrane x in the left eye
(saturation check: r_max 10), T4 / T5 mean rate (left eye), LC4 / LPLC2 top-5 rate (left eye), DNp01L peak and
escape. Means over the last 300 ms (disc 22-70 deg). Appends to outputs/dual_brain.txt."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.dual_brain import DualBrain

DEG = math.pi / 180
db = DualBrain(); g = db.g
T = 200; t = np.arange(T) * 0.005
rad = np.clip(np.degrees(np.arctan(0.25 / np.maximum(1.02 - t, 1e-3))), 2, 70)
sd = np.array([s[:1].upper() for s in g.side])
grp = {k: torch.as_tensor(np.where(m)[0], device=g.dev) for k, m in {
    "L1": (g.types == "L1") & (sd == "L"), "L2": (g.types == "L2") & (sd == "L"), "L3": (g.types == "L3") & (sd == "L"),
    "T4": np.char.startswith(g.types.astype(str), "T4") & (sd == "L"), "T5": np.char.startswith(g.types.astype(str), "T5") & (sd == "L"),
    "LC4": (g.types == "LC4") & (sd == "L"), "LPLC2": (g.types == "LPLC2") & (sd == "L")}.items()}


def lum(lb, k, level):
    L = db.luminance(lb, (-45, 0, rad[k]))
    if lb is not None and level != 1.0:
        L[L == 1.0] = level
    return L


lines = ["\n== loom left (az -45) with the light: left-eye lamina / T4 / T5 / LC4 / LPLC2 over the last 300 ms =="]
for lb in (None, 20, -20):
    for level in ((1.0,) if lb is None else (1.0, 0.75, 0.6)):
        db.reset(); f0 = lum(lb, 0, level)
        for _ in range(120):
            db.loom_step(f0)
        acc = {k: [] for k in grp}; xs = {k: [] for k in ("L1", "L2", "L3")}; pk = 0.0; trig = None
        for k in range(T):
            (dl, dr), esc = db.loom_step(lum(lb, k, level))
            pk = max(pk, dl)
            if esc and trig is None:
                trig = k
            if k >= 140:
                r = g.rate()[:, 0]
                for n, u in grp.items():
                    acc[n].append(r[u].topk(5).values.mean().item() if n in ("LC4", "LPLC2") else r[u].mean().item())
                for n in xs:
                    xs[n].append(g.x[grp[n], 0].mean().item())
        lines.append(f"  light {str(lb):5s} lum {level:.2f}: " + ", ".join(f"{n} {np.mean(v):.3f}" for n, v in acc.items())
                     + " | lamina x " + " ".join(f"{n} {np.mean(v):+.2f}" for n, v in xs.items())
                     + f" | DNp01L peak {pk:.2f}, " + ("no escape" if trig is None else f"escape {1020 - trig * 5} ms before contact"))
print("\n".join(lines))
with open(OUTPUT_DIR / "dual_brain.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
