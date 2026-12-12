"""Follow-up to scripts/test_dual_brain.py: escape (DNp01 > 0.5) per scenario, with the graded brain warmed up on
grey (as before) or pre-adapted for 200 ms on the scenario's own first frame (no sudden appearance), and with the
light at different places. Appends to outputs/dual_brain.txt."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.dual_brain import DualBrain

db = DualBrain()
T = 200; t = np.arange(T) * 0.005
rad = np.clip(np.degrees(np.arctan(0.25 / np.maximum(1.02 - t, 1e-3))), 2, 70)
SC = []
for side, az in (("left", -45), ("right", 45)):
    for lb in (None, 20, -20, 60, -60):
        SC.append((f"loom {side}, light {lb}", lb, (lambda az: lambda k: (az, 0, rad[k]))(az)))
    for lb in (None, 20):
        SC.append((f"recede {side}, light {lb}", lb, (lambda az: lambda k: (az, 0, rad[::-1][k]))(az)))
lines = ["\n== follow-up: escape per scenario; warm-up grey (40 steps) | pre-adapted on the first frame (40 steps) =="]
for name, lb, disc in SC:
    res = []
    for pre in (False, True):
        db.reset()
        if pre:
            f0 = db.luminance(lb, disc(0))
            for _ in range(40):
                db.loom_step(f0)
        trig, pk = None, [0, 0]
        for k in range(T):
            (dl, dr), esc = db.loom_step(db.luminance(lb, disc(k)))
            pk = [max(pk[0], dl), max(pk[1], dr)]
            if esc and trig is None:
                trig = (k, "L" if dl >= dr else "R")
        res.append("none" if trig is None else f"{trig[0] * 5} ms DNp01{trig[1]}" + (f" ({1020 - trig[0] * 5} ms before contact)" if "loom" in name else ""))
        res[-1] += f" [peak L {pk[0]:.1f} R {pk[1]:.1f}]"
    lines.append(f"  {name:28s}: grey warm-up: {res[0]:44s} | pre-adapted: {res[1]}")
print("\n".join(lines))
with open(OUTPUT_DIR / "dual_brain.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
