"""Can the head yaw be steered by moving the neck spring's rest angle? Range, speed, and FOV.

Prints the neck joint range, then for several targets how far the head actually turns and how
many physics steps it takes, with the legs standing still.
"""
import sys
from pathlib import Path
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
from flysim.world import World

cfg = Config()
w = World((5.0, 0.0, 0.8), cfg.sim.light_radius, enable_vision=True, cpg_freq=cfg.sim.cpg_freq)
m, d = w.mj_m, w.mj_d
names = [m.joint(i).name for i in range(m.njnt)]
print("neck joints:", [n for n in names if "Head" in n])
jid = names.index(next(n for n in names if n.endswith("joint_Head_yaw")))
qadr, dadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
print(f"range deg: {np.rad2deg(m.jnt_range[jid])}  limited={m.jnt_limited[jid]}  "
      f"stiffness={m.jnt_stiffness[jid]}  damping={m.dof_damping[dadr]}  "
      f"springref={m.qpos_spring[qadr]}")
K = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
D = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
m.jnt_stiffness[jid] = K
m.dof_damping[dadr] = D
print(f"--- stiffness={K} damping={D}")
for _ in range(200):
    w.step(0.0, 0.0)
for tgt in (30, 60, -60, 90, 0):
    m.qpos_spring[qadr] = np.deg2rad(tgt)
    hist = []
    for k in range(300):
        w.step(0.0, 0.0)
        hist.append(np.rad2deg(d.qpos[qadr]))
    hist = np.array(hist)
    reach = next((i for i, v in enumerate(hist) if abs(v - tgt) < 0.1 * max(abs(tgt), 5) + 1), None)
    print(f"target {tgt:+4d} deg -> final {hist[-1]:+6.1f}  within 10% after {reach} control steps")
