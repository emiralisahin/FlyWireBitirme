"""Walk straight at a light ahead; print yellow area, d(area)/dt and tau vs TRUE distance."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
from flysim.vision import Eyes
from flysim.world import World
spd = float(sys.argv[1]) if len(sys.argv) > 1 else 0.75
cfg = Config()
w = World((5.0, 0.0, 0.8), cfg.sim.light_radius, enable_vision=True, cpg_freq=cfg.sim.cpg_freq)
e = Eyes(w, cfg)
hist = []
print(f"speed amp {spd}\n step   true_d   area    da/dt(per 50 steps, 4-sample avg)   tau=area/rate")
for step in range(40000):
    w.step(spd, spd)
    if step % 50 == 0:
        e.observe(); a = sum(e._area.values()); hist.append((w.dist_to_light(), a))
        if len(hist) > 4 and hist[-1][0] < 2.2 and step % 100 == 0:
            d = hist[-1][0]; rate = (hist[-1][1] - hist[-5][1]) / 4
            tau = hist[-1][1] / rate if abs(rate) > 1 else float("inf")
            print(f"{step:5d}  {d:6.2f}  {a:6d}   {rate:9.0f}   {tau:8.1f}")
        if hist[-1][0] < 0.45: break
