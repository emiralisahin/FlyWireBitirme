"""Why does hybrid B detect later than the legacy trigger? Signals of the legacy front-end (50 ms average) and the radial channels (rate 120 ms, cumulative) along the logged
control trajectories of the collision test (outputs/hybrid_b/control_*_*.csv), clean scene, with the thresholds used by run_hybrid.
Run: PYTHONPATH=. python outputs/hybrid_b/exp_latency.py"""
import numpy as np, pandas as pd
from flysim.looming import LoomingFrontEnd, ThreatDisc, observe
from flysim.looming_radial import RadialLoomingFrontEnd
from flysim.sim_hybrid import HybridParams, channel_thresholds
thr, thc = channel_thresholds(HybridParams(), 5.0); print(f"radial thresholds (equal false-positive margin): rate {thr:.4f}, cumulative {thc:.4f}; legacy theta 0.05")
rng = np.random.default_rng(0); rows = []
for side, cy in (("L", 1.5), ("R", -1.5)):
    for k in range(5):
        d = pd.read_csv(f"outputs/hybrid_b/control_{side}_{k}.csv"); th = ThreatDisc(center=(5.5, cy)); old = LoomingFrontEnd(dt_ms=5.0); rad = RadialLoomingFrontEnd(dt_ms=5.0, tau_ms=120.0); r_ = []
        for _, r in d.iterrows():
            geo, clr = th.geometry(r.t, (r.x, r.y), r.heading); e = observe(None if geo is None else geo[0], 0.0 if geo is None else geo[1], r.t, rng); fo = old.update(e); fr = rad.update(e); r_.append((r.t, fo["avg"], fr["avg"], fr["cum"]))
        R = np.array(r_); i1 = int(np.argmin(np.abs(R[:, 0] - 0.1)))
        first = lambda c, v: R[np.argmax(R[:, c] > v), 0] * 1000 if (R[:, c] > v).any() else np.nan
        rows.append(dict(side=side, trial=k, legacy_at_0p1s=R[i1, 1], rate_at_0p1s=R[i1, 2], legacy_peak=R[:, 1].max(), rate_peak=R[:, 2].max(), cum_peak=R[:, 3].max(), legacy_cross_ms=first(1, 0.05), rate_cross_ms=first(2, thr), cum_cross_ms=first(3, thc)))
D = pd.DataFrame(rows); m = D.drop(columns=["side", "trial"]).mean()
print(f"mean over the 10 control trajectories: at t = 0.1 s legacy {m.legacy_at_0p1s:.3f} vs rate {m.rate_at_0p1s:.3f} (legacy/rate = {m.legacy_at_0p1s / m.rate_at_0p1s:.0f}x); peak legacy {m.legacy_peak:.2f} vs rate {m.rate_peak:.2f} (legacy/rate = {m.legacy_peak / m.rate_peak:.1f}x), cumulative peak {m.cum_peak:.3f}")
print(f"first threshold crossing (ms): legacy {m.legacy_cross_ms:.0f}, rate {m.rate_cross_ms:.0f}, cumulative {m.cum_cross_ms:.0f}")
D.to_csv("outputs/hybrid_b/latency_analysis.csv", index=False)
