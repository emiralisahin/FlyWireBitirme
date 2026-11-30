"""What does joint_Head_yaw actually rotate? Print joint axes and the eye camera's world direction."""
import sys
from pathlib import Path
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
from flysim.world import World

cfg = Config()
w = World((1000, 1000, 0.8), cfg.sim.light_radius, enable_vision=True, cpg_freq=cfg.sim.cpg_freq,
          head=cfg.head)
m, d = w.mj_m, w.mj_d
for i in range(m.njnt):
    n = m.joint(i).name
    if "Head" in n:
        print(n, "axis(local)", np.round(m.jnt_axis[i], 3), "body", m.body(m.jnt_bodyid[i]).name,
              "qpos", float(d.qpos[m.jnt_qposadr[i]]))
cams = {m.camera(c).name: c for c in range(m.ncam) if "Eye" in m.camera(c).name}
print("eye cams:", {k: m.body(m.cam_bodyid[v]).name for k, v in cams.items()})
hb = next(i for i in range(m.nbody) if m.body(i).name.endswith("/Head"))
print("Head body parent:", m.body(m.body_parentid[hb]).name)


def view():
    out = {}
    for k, c in cams.items():
        fwd = -d.cam_xmat[c].reshape(3, 3)[:, 2]          # camera looks along -z
        out[k] = fwd
    return out


def yaw_of(v):
    return np.rad2deg(np.arctan2(v[1], v[0])), np.rad2deg(np.arcsin(np.clip(v[2], -1, 1)))


for cmd in (0, 40, -40):
    w.set_head_yaw(np.deg2rad(cmd))
    for _ in range(300):
        w.step(0.0, 0.0)
    th = np.rad2deg(w.heading())
    mujoco.mj_forward(m, d)
    s = f"cmd {cmd:+3d} qpos {np.rad2deg(w.head_yaw()):+6.1f} heading {th:+6.1f}  "
    for k, v in view().items():
        az, el = yaw_of(v)
        s += f"{k.split('/')[-1]}: az {az - th:+7.1f} el {el:+6.1f}   "
    print(s)
w.close()
