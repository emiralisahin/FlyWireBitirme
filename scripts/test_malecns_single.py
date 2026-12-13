"""Single-connectome check: under FLYSIM_DATA=malecns the phototaxis LIF and the graded looming
model both load data_malecns/W.npz. Checks that running the graded model (with its in-memory DNp01 rescaling) does not
change the LIF's weights or its phototaxis turns.  FLYSIM_DATA=malecns python scripts/test_malecns_single.py"""
import math, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import DATA_DIR, MALECNS
from flysim.dual_brain import DualBrain, GradedLoom
assert MALECNS, "run with FLYSIM_DATA=malecns"
db = DualBrain()
B = (60, 20, 0, -20, -60)
w0 = db.lif.WT.values().clone()
def photo(): return [db.phototaxis(math.radians(b)) for b in B]
p0 = photo()
gl = GradedLoom(warm_steps=40, inh_scale=0.15, lc_scale=2.0)        # second graded copy with the tuned DNp01 rows
gl.reset()
for k in range(100):
    gl.loom_step(gl.luminance(20.0, (45.0, 0.0, 3 + 0.5 * k)))
p1 = photo()
print("data", DATA_DIR.name, "| LIF neurons", db.lif.N, "| graded units", len(gl.g.types) if hasattr(gl.g, "types") else "?")
print("LIF weights unchanged:", bool(torch.equal(w0, db.lif.WT.values())))
for b, (t0, a0), (t1, a1) in zip(B, p0, p1):
    print(f"bearing {b:+3d}: turn {t0:+.4f} -> {t1:+.4f}  AOTU019 L/R {a0[0]:.0f}/{a0[1]:.0f} Hz  identical={t0 == t1}")
