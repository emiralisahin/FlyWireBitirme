"""Open-loop: forward speed and turning vs CPG frequency (6000 steps)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.world import World
print("freq  amps(L,R)  dHeading(deg)  path  radius  z(height) fell?")
for f in (12, 16, 20, 24):
    for l, r in [(1.0, 1.0), (0.0, 1.0)]:
        w = World((1000, 1000, .8), cpg_freq=f); p0 = w.fly_pos(); h0 = w.heading(); zmin = 9
        for _ in range(6000):
            w.step(l, r); zmin = min(zmin, w.fly_pos()[2])
        dh = np.arctan2(np.sin(w.heading() - h0), np.cos(w.heading() - h0)); path = np.linalg.norm(w.fly_pos()[:2] - p0[:2])
        print(f"{f:4d}  ({l:.1f},{r:.1f})  {np.rad2deg(dh):+8.1f}  {path:5.2f}  {path/abs(dh) if abs(dh)>.05 else float('inf'):6.2f}  {w.fly_pos()[2]:.2f}  {'FELL' if zmin < 0.3 else 'ok'}")
        w.close()
