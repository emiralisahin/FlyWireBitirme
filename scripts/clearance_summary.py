"""Summarise outputs/clearance/*/trials.csv per config (PROJECT_STATE 16.38)."""
import sys, glob, os, re
import numpy as np
import pandas as pd


def ownable(folder, light, side, band, t_min, t_trig):
    """True if the threat is outside +-band deg of the heading at some logged step in [t_min, t_trig] ms: a DNp01 that fires at
    t_min or later could have decided it. False: inside the band the whole time, so the front-end decides whatever DNp01 does."""
    L = pd.read_csv(os.path.join(folder, f"{light}_{side}.csv"))
    b = np.degrees(np.arctan2({"L": 1.5, "R": -1.5}[side] - L.y.values, 5.5 - L.x.values) - L.heading.values)
    t = L.t.values * 1000; w = (t >= t_min - 1e-6) & (t <= (t[-1] if pd.isna(t_trig) else t_trig) + 1e-6)
    return bool((np.abs((b[w] + 180) % 360 - 180) > band).any())


files = sorted(glob.glob("outputs/clearance/*/trials.csv"))
alld = {f: pd.read_csv(f) for f in files}
# fastest DNp01 trigger on any side loom in any config: DNp01 cannot fire earlier, so a side loom that enters the
# front-end band before this time can never be DNp01's (16.39 ceiling)
t_min = min(d[(d.side.isin(["L", "R"])) & (d.decider == "DNp01")].first_ms.min() for d in alld.values() if "decider" in d)
print(f"ceil: side looms outside the band at some step in [t_min, own trigger], t_min = {t_min:.0f} ms (fastest DNp01 side trigger, all configs)")
rows = []
for f in files:
    d = alld[f]; folder = os.path.dirname(f); m = re.search(r"band(\d+)", os.path.basename(folder))
    band = float(m.group(1)) if m else 15.0
    thr, no = d[d.side != "-"], d[d.side == "-"]
    side, cen = thr[thr.side.isin(["L", "R"])], thr[thr.side == "C"]
    dn = lambda x: f"{(x.decider == 'DNp01').sum()}/{len(x)}"
    ceil = sum(ownable(folder, r.light, r.side, band, t_min, r.first_ms) for r in side.itertuples())
    rows.append(dict(config=os.path.basename(os.path.dirname(f)), n=len(thr),
        coll=int(thr.collided.sum()), min_clr=thr.min_clearance.min(), min_side=side.min_clearance.min(),
        mean_clr=thr.min_clearance.mean(), trig_ms=thr.first_ms.mean(), trig_side=side.first_ms.mean(),
        min_cen=cen.min_clearance.min(), trig_cen=cen.first_ms.mean(),
        dn_side=dn(side), ceil=f"{ceil}/{len(side)}", gap=ceil - int((side.decider == 'DNp01').sum()), dn_centre=dn(cen), fp=f"{no.first_ms.notna().sum()}/{len(no)}" if len(no) else "-",
        tilt=thr.max_tilt.max(), tilt45=int((thr.max_tilt > 45).sum()),
        nan=int(thr.nan_pos.sum()) if "nan_pos" in thr else 0, err=int(d.error.notna().sum())))
pd.set_option("display.width", 200)
print(pd.DataFrame(rows).round(2).to_string(index=False))
