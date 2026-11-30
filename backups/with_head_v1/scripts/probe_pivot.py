"""Open loop: left side reversed, right side forward (pivot). Heading change rate and drift."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
from flysim.world import World
cfg = Config()
print("left right | deg/1000 steps | net drift over 3000 steps | path length")
for l, r in ((-0.6, 0.6), (-1.0, 1.0), (-0.4, 0.8), (0.0, 0.945), (-0.3, 0.3)):
    w = World((1000, 1000, 0.8), cfg.sim.light_radius, cpg_freq=cfg.sim.cpg_freq)
    for _ in range(300): w.step(0.0, 0.0)
    p0, h0, pl, last = w.fly_pos()[:2].copy(), w.heading(), 0.0, w.fly_pos()[:2].copy()
    for k in range(3000):
        w.step(l, r)
        if k % 50 == 0:
            q = w.fly_pos()[:2]; pl += np.linalg.norm(q - last); last = q.copy()
    dh = np.rad2deg((w.heading() - h0 + np.pi) % (2*np.pi) - np.pi)
    # unwrap not needed if < 180 per 3000 steps; report both ways
    drift = np.linalg.norm(w.fly_pos()[:2] - p0)
    print(f"{l:+.2f} {r:+.2f} | {dh/3:+7.1f} | {drift:5.2f} | {pl:5.2f}")
    w.close()
