"""Looming collision test (the verified scenario, reconstructed from the earlier logs in outputs/hybrid and outputs/freeze).

Fly starts at (0.5, 0) facing +x, phototaxis (geometric mode); a virtual disc grows from r = 0.3 to 3.6 over 0.5 s and is gone at 0.55 s, centred at (5.5, +1.5) on the L side and (5.5, -1.5)
on the R side; 12000 physics steps = 240 control steps = 1.2 s; collision = minimum clearance < 0 (the clearance is in the units of the arena).

    python scripts/collision_test.py [--trials 5] [--cases control,freeze,hybrid_b] [--out outputs/hybrid_b]
cases: control (no freeze), freeze (legacy: 50 ms front-end + FreezeTrigger), rate, cumulative, hybrid_b (default trigger of run_hybrid). NOTE: these five cases pass escape=None to run_hybrid on purpose (FREEZE-ONLY comparison groups, the numbers quoted in the README);
the DEFAULT looming response of run_hybrid is escape='jump' (FREEZE 100 ms -> JUMP 100 ms -> normal) and is measured by the case `jump`  (--cases jump). The escape of every case is printed.
Writes one CSV per trial and summary.csv; prints the table.
"""
import os; os.environ.setdefault("FLYSIM_DATA", "flywire")   # Demos 1-5 stay on FlyWire (PROJECT_STATE 16.37)
import argparse, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import Config
from flysim.looming import ThreatDisc
from flysim.sim_hybrid import HybridParams, run_hybrid

CASES = {"control": ("freeze", HybridParams(theta=1e9)), "freeze": ("freeze", HybridParams()), "rate": ("rate", HybridParams()),
         "cumulative": ("cumulative", HybridParams()), "hybrid_b": ("hybrid_b", HybridParams())}
ESC = {"freeze_back": "backward", "freeze_swerve": "swerve", "swerve90": "swerve90", "swerve90_fast": "swerve90_fast", "jump": "jump", "jump_fast": "jump_fast", "jump_legacy": "jump_legacy"}          # hybrid_b trigger + the two-stage escape of sim_hybrid (100 ms freeze, then 500 ms backward / 180-deg swerve)
for _c, _e in ESC.items(): CASES[_c] = ("hybrid_b", HybridParams())
DT = 0.005                                                           # one control step


def episodes_of(fr):
    f = np.r_[0, fr.astype(int), 0]; on = np.where(np.diff(f) == 1)[0]; off = np.where(np.diff(f) == -1)[0]; return [(a * DT, (b - a) * DT) for a, b in zip(on, off)]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--trials", type=int, default=5); ap.add_argument("--cases", default="control,freeze,hybrid_b"); ap.add_argument("--out", default="outputs/hybrid_b")
    ap.add_argument("--steps", type=int, default=12000); a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows = []
    for case in a.cases.split(","):
        trig, hp = CASES[case]
        print(f"case {case}: trigger {trig}, escape {ESC.get(case) or 'None = FREEZE-ONLY comparison group (the default Freeze + Jump is case jump)'}", flush=True)
        for side, cy in (("L", 1.5), ("R", -1.5)):
            for k in range(a.trials):
                t0 = time.time(); res = run_hybrid("geometric", Config(), ThreatDisc(center=(5.5, cy)), hp, n_steps=a.steps, trigger=trig, escape=ESC.get(case)); res.log.to_csv(out / f"{case}_{side}_{k}.csv", index=False)
                ep = episodes_of(res.log.frozen.values); rel = ep[-1][0] + ep[-1][1] if ep else None
                rows.append(dict(case=case, side=side, trial=k, min_clearance=res.min_clearance, collided=bool(res.min_clearance < 0), n_freezes=len(ep), first_freeze_ms=None if not ep else round(ep[0][0] * 1000),
                                 frozen_s=sum(d for _, d in ep), longest_s=max([d for _, d in ep], default=0.0), released_at_s=rel, wall_s=time.time() - t0))
                r = rows[-1]; print(f"{case:10s} {side} {k}: min clearance {r['min_clearance']:+.2f} {'COLLISION' if r['collided'] else 'ok'} | freezes {r['n_freezes']} first {r['first_freeze_ms']} ms, frozen {r['frozen_s']:.2f} s, longest {r['longest_s']:.2f} s, released at {r['released_at_s']} | {r['wall_s']:.0f} s", flush=True)
    D = pd.DataFrame(rows); D.to_csv(out / "summary.csv", index=False)
    g = D.groupby("case", sort=False).agg(collisions=("collided", "sum"), trials=("collided", "size"), mean_min_clearance=("min_clearance", "mean"), worst_clearance=("min_clearance", "min"), mean_frozen_s=("frozen_s", "mean"), mean_longest_s=("longest_s", "mean"), mean_first_freeze_ms=("first_freeze_ms", "mean"))
    print("\n" + g.to_string(float_format=lambda x: f"{x:.2f}"))
    print("\nper side:\n" + D.groupby(["case", "side"], sort=False).agg(collisions=("collided", "sum"), trials=("collided", "size"), mean_min_clearance=("min_clearance", "mean")).to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()
