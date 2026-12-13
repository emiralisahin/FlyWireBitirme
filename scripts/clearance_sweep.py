"""Clearance sweep for the looming trigger (PROJECT_STATE 16.38). Scenario of scripts/collision_dual.py: light at 8
bearings, threat L / C / R (24 trials, 6000 steps = 0.6 s; the disc is gone at 0.55 s) plus 8 no-threat runs
(12000 steps = 1.2 s) for false triggers. Default phototaxis (MaleCNS). One run per trial.

    python scripts/clearance_sweep.py --configs base,inh013_lc3 [--rep 0] [--no-nothreat]
Writes outputs/clearance/<config>[_rep<n>]/ (per-trial CSV logs, trials.csv)."""
import argparse, os, sys, time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim.sim_hybrid as sh
from flysim.config import Config
from flysim.looming import ThreatDisc
from flysim.sim_hybrid import HybridParams, run_hybrid


def cfg(trigger="graded_hybrid", inh=0.15, lc=2.0, band=15.0, v=150.0, el=15.0, freeze=0.1, pv=1.0):
    return dict(trigger=trigger, inh=inh, lc=lc, band=band, v=v, el=el, freeze=freeze, pv=pv)


CONFIGS = {"base": cfg(), "radial": cfg(trigger="hybrid_b"), "compete": cfg(trigger="graded_compete")}
for i in (0.15, 0.13, 0.12, 0.11):
    for l in (2, 3, 4, 6, 8):
        CONFIGS[f"inh{int(i * 100):03d}_lc{l}"] = cfg(inh=i, lc=float(l))
        for p in (10, 5, 2):                                     # 16.39: PVLP010 -> DNp01 x p/100 on top of inh
            CONFIGS[f"inh{int(i * 100):03d}_lc{l}_pv{p:03d}"] = cfg(inh=i, lc=float(l), pv=p / 100)
        for b in (10, 5):                                        # 16.39: narrower front-end band
            CONFIGS[f"inh{int(i * 100):03d}_lc{l}_band{b:02d}"] = cfg(inh=i, lc=float(l), band=float(b))
for b in (5, 10, 20, 30, 45):
    CONFIGS[f"band{b}"] = cfg(band=float(b))                     # scales overridden on the command line (--inh / --lc)
for v in (200, 250):
    CONFIGS[f"v{v}"] = cfg(v=float(v))
for e in (20, 25):
    CONFIGS[f"el{e}"] = cfg(el=float(e))
CONFIGS["vnc_off"] = cfg(inh=0.15, lc=8.0)                       # 16.43: run with FLYSIM_NO_VNC=1 (VNC removed in memory)
for fz in (50, 0):
    CONFIGS[f"freeze{fz}"] = cfg(freeze=fz / 1000)

ap = argparse.ArgumentParser()
ap.add_argument("--configs", required=True); ap.add_argument("--rep", type=int, default=0)
ap.add_argument("--inh", type=float); ap.add_argument("--lc", type=float); ap.add_argument("--band", type=float); ap.add_argument("--pv", type=float)
ap.add_argument("--trigger"); ap.add_argument("--no-nothreat", action="store_true"); ap.add_argument("--limit", type=int)   # --limit: smoke test
a = ap.parse_args()
root = Path("outputs/clearance")
for name in a.configs.split(","):
    c = dict(CONFIGS[name])
    assert (name == "vnc_off") == (os.environ.get("FLYSIM_NO_VNC") == "1"), "vnc_off needs FLYSIM_NO_VNC=1, and only it"
    for k in ("inh", "lc", "band", "trigger", "pv"):
        if getattr(a, k) is not None: c[k] = getattr(a, k)
    esc = f"jump_sweep_{name}"                                   # registered per config: (speed mm/s, elevation deg, zero spin, tumble cutoff)
    sh.JUMPS[esc] = (c["v"], c["el"], True, sh.TUMBLE_DEG); sh.ESCAPES += (esc,); sh.ESC_FREEZE_OVERRIDE[esc] = c["freeze"]
    hp = HybridParams(graded_inh_scale=c["inh"], graded_lc_scale=c["lc"], centre_deg=c["band"], graded_pvlp010_scale=c["pv"])
    out = root / (name + (f"_rep{a.rep}" if a.rep else "")); out.mkdir(parents=True, exist_ok=True)
    trials = [(b, s) for b in (0, 45, 90, 135, 180, -135, -90, -45) for s in "LCR"]
    if not a.no_nothreat:
        trials += [(b, "-") for b in (0, 45, 90, 135, 180, -135, -90, -45)]
    rows = []
    for b, side in trials[:a.limit]:
        conf = Config(); light = (0.5 + 5 * np.cos(np.radians(b)), 5 * np.sin(np.radians(b)), conf.sim.light_pos[2])
        conf = replace(conf, sim=replace(conf.sim, light_pos=light)); t0 = time.time(); err = ""
        threat = None if side == "-" else ThreatDisc(center=(5.5, {"L": 1.5, "R": -1.5, "C": 0.0}[side]))
        try:
            r = run_hybrid("geometric", conf, threat, hp, n_steps=6000 if threat else 12000, trigger=c["trigger"], escape=esc)
        except Exception as ex:                                  # physics crash: recorded, not hidden
            rows.append(dict(config=name, light=b, side=side, error=repr(ex)[:120])); print(name, b, side, "ERROR", ex, flush=True); continue
        L = r.log; L.to_csv(out / f"{b}_{side}.csv", index=False)
        fr = np.flatnonzero(L.frozen.values > 0); i = fr[0] if len(fr) else None
        if i is None: who = None
        elif c["trigger"] == "hybrid_b": who = "front-end"
        else: who = {1.0: "front-end", 0.5: "both"}.get(L.M_cum.values[i], "DNp01")
        sp = np.hypot(np.diff(L.x.values), np.diff(L.y.values)) / np.diff(L.t.values)
        rows.append(dict(config=name, light=b, side=side, min_clearance=r.min_clearance, collided=bool(r.min_clearance < 0),
                         first_ms=None if i is None else round(L.t.values[i] * 1000), decider=who,
                         clr_at_trigger=None if i is None else L.clearance.values[i],
                         x_at=None if i is None else L.x.values[i], y_at=None if i is None else L.y.values[i],
                         heading_at=None if i is None else np.degrees(L.heading.values[i]),
                         speed_at=None if i is None else sp[max(i - 1, 0)],
                         x100=L.x.values[np.searchsorted(L.t.values, 0.1)], y100=L.y.values[np.searchsorted(L.t.values, 0.1)],
                         max_tilt=float(np.nanmax(L.tilt_deg.values)), tumble_cut=r.tumble_cutoff,
                         nan_pos=bool(np.isnan(L.x.values).any()), wall_s=round(time.time() - t0), error=err))
        x = rows[-1]; print(f"{name} {b:+4d} {side}: clr {x['min_clearance']:+.2f} trig {x['first_ms']} {x['decider']} tilt {x['max_tilt']:.0f}", flush=True)
    pd.DataFrame(rows).to_csv(out / "trials.csv", index=False)
