"""Run one (mode, light position) closed-loop trial and print a one-line JSON result.

    python scripts/eval_positions.py vision 4 3 [--kd 8] [--floor 0.3] [--tag t]
Launch several in parallel from the shell to compare positions.
"""
import argparse, json, sys
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
from flysim.sim import run

ap = argparse.ArgumentParser()
ap.add_argument("mode"); ap.add_argument("x", type=float); ap.add_argument("y", type=float)
ap.add_argument("--kd", type=float); ap.add_argument("--floor", type=float); ap.add_argument("--tag")
ap.add_argument("--steps", type=int)
ap.add_argument("--nohead", action="store_true", help="disable head scan/gaze (old body-spin search)")
ap.add_argument("--bearing", type=float, help="light 5 units from the start at this bearing (deg); x,y ignored")
a = ap.parse_args()
cfg = Config()
if a.nohead: cfg = replace(cfg, head=replace(cfg.head, enabled=False))
if a.bearing is not None:
    a.x, a.y = 0.5 + 5 * np.cos(np.deg2rad(a.bearing)), 5 * np.sin(np.deg2rad(a.bearing))
ctl = cfg.control
if a.kd is not None: ctl = replace(ctl, kd=a.kd)
if a.floor is not None: ctl = replace(ctl, speed_floor=a.floor)
sim = replace(cfg.sim, light_pos=(a.x, a.y, cfg.sim.light_pos[2]))
if a.steps: sim = replace(sim, n_steps=a.steps)
cfg = replace(cfg, control=ctl, sim=sim)
tag = a.tag or f"{a.mode}_{a.x:g}_{a.y:g}"
r = run(a.mode, cfg, tag=tag, record=True, verbose=False)
print("RESULT " + json.dumps(dict(mode=a.mode, light=[a.x, a.y], kd=ctl.kd, floor=ctl.speed_floor,
      start=round(r.start_dist, 2), end=round(r.final_dist, 2), stop_true=round(r.stop_true_dist, 2), stop_step=r.stop_step,
      head=not a.nohead, first_sight=r.first_sight_step,
      near_err_deg=round(r.near_bearing_err_deg, 1), dist_rel_err=round(r.dist_rel_err, 3))))
