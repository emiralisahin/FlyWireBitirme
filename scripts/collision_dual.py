"""Closed-loop collision test with the dual brain: phototaxis = default LIF + ridge decoder (geometric policy),
looming = DNp01 of the graded MaleCNS model (run_hybrid trigger "graded", escape = default Freeze + Jump).
Scenario of scripts/collision_test.py (fly from (0.5, 0) facing +x; virtual disc r 0.3 -> 3.6 over 0.5 s, gone at
0.55 s, centred at (5.5, +-1.5); 12000 physics steps = 1.2 s; collision = minimum clearance < 0), with the light at
8 bearings (0, +-45, +-90, +-135, 180 deg) 5 units from the start, threat on the L and R side: 16 trials per case.
Cases: control (no trigger), graded (dual brain), radial (hybrid_b front-end, the current default).
    python scripts/collision_dual.py [--cases control,graded,radial] [--out outputs/collision_dual]
"""
import argparse, sys, time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import Config
from flysim.looming import ThreatDisc
from flysim.sim_hybrid import HybridParams, run_hybrid

CASES = {"control": ("freeze", HybridParams(theta=1e9), None), "graded": ("graded", HybridParams(graded_inh_scale=1.0, graded_lc_scale=1.0), "jump"),
         "radial": ("hybrid_b", HybridParams(), "jump"),
         "graded_x250": ("graded", HybridParams(graded_theta_x=-250.0, graded_inh_scale=1.0, graded_lc_scale=1.0), "jump"),
         "graded_inh015": ("graded", HybridParams(graded_inh_scale=0.15, graded_lc_scale=1.0), "jump"), "graded_inh015_nothreat": ("graded", HybridParams(graded_inh_scale=0.15, graded_lc_scale=1.0), "jump"),
         "graded_best": ("graded", HybridParams(graded_inh_scale=0.15, graded_lc_scale=2.0), "jump"),
         "graded_best_nothreat": ("graded", HybridParams(graded_inh_scale=0.15, graded_lc_scale=2.0), "jump"),
         "graded_hyb": ("graded_hybrid", HybridParams(graded_inh_scale=0.15, graded_lc_scale=2.0), "jump"),
         "graded_hyb_nothreat": ("graded_hybrid", HybridParams(graded_inh_scale=0.15, graded_lc_scale=2.0), "jump"),
         "graded_hyb_mec": ("graded_hybrid", HybridParams(graded_inh_scale=0.15, graded_lc_scale=2.0), "mecanum"),
         "graded_hyb_mec_nothreat": ("graded_hybrid", HybridParams(graded_inh_scale=0.15, graded_lc_scale=2.0), "mecanum"),
         "radial_mec": ("hybrid_b", HybridParams(), "mecanum"), "radial_mec_nothreat": ("hybrid_b", HybridParams(), "mecanum")}
ap = argparse.ArgumentParser(); ap.add_argument("--cases", default="control,graded,radial")
ap.add_argument("--out", default="outputs/collision_dual"); ap.add_argument("--bearings", default="0,45,90,135,180,-135,-90,-45"); ap.add_argument("--sides", default="L,R")   # C = threat straight ahead at (5.5, 0)
ap.add_argument("--trials", default=None); ap.add_argument("--steps", type=int, default=12000)   # --trials "0:L,90:C,..." picks bearing:side pairs instead of the full grid
a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows = []
for case in a.cases.split(","):
    trig, hp, esc = CASES[case]
    for b in map(float, a.bearings.split(",")):
        cfg = Config(); light = (0.5 + 5 * np.cos(np.radians(b)), 5 * np.sin(np.radians(b)), cfg.sim.light_pos[2])
        cfg = replace(cfg, sim=replace(cfg.sim, light_pos=light))
        for side, cy in ((("-", 0.0),) if case.endswith("nothreat") else tuple((c, {"L": 1.5, "R": -1.5, "C": 0.0}[c]) for c in a.sides.split(","))):
            if a.trials and f"{int(b)}:{side}" not in a.trials.split(","): continue
            t0 = time.time()
            r = run_hybrid("geometric", cfg, None if case.endswith("nothreat") else ThreatDisc(center=(5.5, cy)), hp, n_steps=a.steps, trigger=trig, escape=esc)
            r.log.to_csv(out / f"{case}_{int(b)}_{side}.csv", index=False)
            fr = r.log.frozen.values.astype(int); on = np.where(np.diff(np.r_[0, fr]) == 1)[0]
            rows.append(dict(case=case, light_bearing=b, side=side, min_clearance=r.min_clearance, collided=bool(r.min_clearance < 0),
                             triggered=len(on) > 0, first_ms=None if not len(on) else round(r.log.t.values[on[0]] * 1000),
                             trigger_side=None if not len(on) else ("L" if r.log.M_L.values[on[0]] >= r.log.M_R.values[on[0]] else "R"),
                             tumble_cut=r.tumble_cutoff, wall_s=round(time.time() - t0)))
            x = rows[-1]
            print(f"{case:8s} light {b:+5.0f} threat {side}: clearance {x['min_clearance']:+.2f} {'COLLISION' if x['collided'] else 'ok'}; "
                  f"trigger {x['first_ms']} ms {x['trigger_side'] or ''}; {x['wall_s']} s", flush=True)
D = pd.DataFrame(rows); D.to_csv(out / "summary.csv", index=False)
print("\n" + D.groupby("case", sort=False).agg(collisions=("collided", "sum"), trials=("collided", "size"), triggered=("triggered", "sum"),
      mean_min_clearance=("min_clearance", "mean"), mean_first_ms=("first_ms", "mean")).to_string(float_format=lambda v: f"{v:.2f}"))
