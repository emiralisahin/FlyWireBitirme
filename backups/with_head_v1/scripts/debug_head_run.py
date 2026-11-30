"""Verbose head-enabled run; prints all neck joint angles + eye-cam elevation with each decision."""
import sys
from dataclasses import replace
from pathlib import Path
import mujoco
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
import flysim.sim as S
import flysim.policies as P

b, steps = float(sys.argv[1]), int(sys.argv[2])
cfg = Config()
x, y = 0.5 + 5 * np.cos(np.deg2rad(b)), 5 * np.sin(np.deg2rad(b))
cfg = replace(cfg, sim=replace(cfg.sim, light_pos=(x, y, cfg.sim.light_pos[2]), n_steps=steps))
if len(sys.argv) > 3: cfg = replace(cfg, head=replace(cfg.head, enabled=False))

orig = P.VisionPolicy.decide
def decide(self, world):
    d = orig(self, world)
    m, dd = world.mj_m, world.mj_d
    neck = {m.joint(i).name.split("_", 1)[1]: np.rad2deg(dd.qpos[m.jnt_qposadr[i]])
            for i in range(m.njnt) if "joint_Head" in m.joint(i).name}
    el = []
    for c in range(m.ncam):
        if "Eye" in m.camera(c).name:
            f = -dd.cam_xmat[c].reshape(3, 3)[:, 2]
            el.append(f"{m.camera(c).name[5:9]} az{np.rad2deg(np.arctan2(f[1], f[0])) - np.rad2deg(world.heading()):+.0f} el{np.rad2deg(np.arcsin(f[2])):+.0f}")
    self._n = getattr(self, '_n', 0) + 1
    if self._n <= 45: print(f'  upd {self._n:3d} step~{(self._n-1)*50:5d} {d.info[:60]} head_act={np.rad2deg(world.head_yaw()):+.0f}', flush=True)
    d.info += " | neck " + " ".join(f"{k}={v:+.0f}" for k, v in neck.items()) + " | " + " ".join(el)
    return d
P.VisionPolicy.decide = decide
S.run("vision", cfg, record=False, verbose=True)
