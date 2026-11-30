"""Yellow pixel area vs distance for a light behind-left, head straight vs turned (self-occlusion test)."""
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
print("body_bearing head_yaw | area at d=2,3,4,5,6,8")
for yaw in (0, 30, 60):
    w.set_head_yaw(np.deg2rad(yaw))
    for _ in range(300): w.step(0, 0)
    for bb in (90, 135, 160):
        row = []
        for d in (2, 3, 4, 5, 6, 8):
            a = h + np.deg2rad(bb)
            w.set_light([o[0] + d*np.cos(a), o[1] + d*np.sin(a), 0.8]); e.observe()
            row.append(sum(e._area.values()))
        print(f"{bb:+5d}  yaw{yaw:+3d} | " + " ".join(f"{v:6d}" for v in row))
e.close(); w.close()
