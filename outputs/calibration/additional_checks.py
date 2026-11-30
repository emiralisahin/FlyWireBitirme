import numpy as np, pandas as pd
from flysim.calibration import run_trigger, episodes
TH = 8.78e-4
for k in "AB":
    L = pd.read_csv(f"outputs/camera/clip_{k}_log.csv"); fz, _ = run_trigger(L.t.values, L.M_avg.values, TH); L["frozen"] = fz; L["turn_cmd"] = np.where(fz, 0.0, L.turn_raw)
    print(k, "episodes (onset s, duration s):", episodes(L.t.values, fz))
    if k == "A":
        m = L[(L.t > 0.5) & (L.t < 7.0)]; exp = -np.sin(np.deg2rad(m.azimuth_of_max)); big = m.azimuth_of_max.abs() > 5
        print(" frozen frames", int(fz.sum()), "| turn_cmd == turn_raw on all frames:", bool((L.turn_cmd == L.turn_raw).all()))
        print(" corr(turn_cmd, -sin az) %.3f | sign correct %.3f" % (np.corrcoef(exp, m.turn_cmd)[0, 1], (np.sign(m.turn_cmd[big]) == np.sign(exp[big])).mean()))
        for a, b in ((0, 1), (2, 3), (4, 5), (6, 7), (7, 8)):
            s = L[(L.t >= a) & (L.t < b)]; print(f"  t {a}-{b}s: light az {s.azimuth_of_max.mean():+.0f} deg, mean turn_cmd {s.turn_cmd.mean():+.2f}")
    else:
        for a, b in ((0, 1), (1, 2.3), (2.3, 3.0), (3.0, 4.0), (4.0, 5), (5, 8)):
            s = L[(L.t >= a) & (L.t < b)]; print(f"  t {a}-{b}s: frozen {s.frozen.mean():.0%}, mean turn_raw {s.turn_raw.mean():+.2f}, mean turn_cmd {s.turn_cmd.mean():+.2f}")
        print("  M_avg at t=4.5..8 max %.2e (threshold release %.2e)" % (L[L.t > 4.5].M_avg.max(), 0.7 * TH))
