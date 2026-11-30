"""With the head turned, does eye bearing (head frame) + head yaw equal the true body bearing?

Also shows which body bearings are visible per head yaw (the seeking area).
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
from flysim.vision import Eyes
from flysim.world import World

cfg = Config()
w = World((1000, 1000, 0.8), cfg.sim.light_radius, enable_vision=True, cpg_freq=cfg.sim.cpg_freq,
          head=cfg.head)
e = Eyes(w, cfg)
o, h = w.fly_pos(), w.heading()
wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
print("yaw_cmd  yaw_act | body_bearing -> seen head_b  body_b(=head_b+yaw)  err")
for cmd in (0, 40, -40, 60, -60):
    w.set_head_yaw(np.deg2rad(cmd))
    for _ in range(300):
        w.step(0.0, 0.0)
    psi = w.head_yaw()
    for bb in (0, 45, 90, 135, 160, 180, -135, -160):
        a = h + np.deg2rad(bb)
        w.set_light([o[0] + 3 * np.cos(a), o[1] + 3 * np.sin(a), 0.8])
        b, n = e.bearing()
        if b is None:
            print(f"{cmd:+5d} {np.rad2deg(psi):+7.1f} | {bb:+5d} -> unseen")
        else:
            body = wrap(b + psi)
            print(f"{cmd:+5d} {np.rad2deg(psi):+7.1f} | {bb:+5d} -> seen  {np.rad2deg(b):+6.0f}  "
                  f"{np.rad2deg(body):+6.0f}   {np.rad2deg(wrap(body - np.deg2rad(bb))):+5.0f}")
e.close(); w.close()
