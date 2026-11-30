"""Open-loop: heading change, path length and turning radius for several (left_amp, right_amp)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.world import World
N = 6000
print("amps(L,R)    dHeading(deg)  path   radius")
for l, r in [(0.0, 1.0), (-0.3, 1.0), (-0.5, 1.0), (-0.5, 1.5), (0.0, 1.5), (-0.5, 0.5), (-0.5, 0.0)]:
    w = World((1000, 1000, 0.8)); p0 = w.fly_pos(); h0 = w.heading(); path = 0.0; prev = p0
    for _ in range(N):
        w.step(l, r)
    pos = w.fly_pos()
    dh = np.arctan2(np.sin(w.heading() - h0), np.cos(w.heading() - h0))
    path = np.linalg.norm(pos[:2] - p0[:2])
    rad = path / abs(dh) if abs(dh) > 0.05 else float("inf")
    print(f"({l:.2f},{r:.2f})   {np.rad2deg(dh):+8.1f}    {path:5.2f}   {rad:6.2f}")
    w.close()
