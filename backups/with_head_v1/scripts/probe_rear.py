"""Lit ommatidia + yellow area for a light dead behind (170-180 deg) vs head yaw and distance."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
from flysim.vision import Eyes
from flysim.world import World
cfg = Config()
w = World((1000, 1000, 0.8), cfg.sim.light_radius, enable_vision=True, cpg_freq=cfg.sim.cpg_freq, head=cfg.head)
e = Eyes(w, cfg)
o, h = w.fly_pos(), w.heading()
print("bearing yaw | (lit ommatidia / area) at d=3,5,8")
for yaw in (40, 50, 60, 70):
    w._head_max = np.deg2rad(90)
    w.set_head_yaw(np.deg2rad(yaw))
    for _ in range(300): w.step(0, 0)
    for bb in (180, 170):
        row = []
        for d in (3, 5, 8):
            a = h + np.deg2rad(bb)
            w.set_light([o[0] + d*np.cos(a), o[1] + d*np.sin(a), 0.8])
            obs = e.observe()
            row.append(f"{sum(n for n, _ in obs.values()):3d}/{sum(e._area.values()):5d}")
        print(f"{bb:+4d}  yaw{yaw:+3d} | " + "  ".join(row))
e.close(); w.close()
