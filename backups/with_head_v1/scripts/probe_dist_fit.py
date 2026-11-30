"""Off-grid accuracy of area->distance: linear-in-area vs log-log interpolation."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
from flysim.vision import Eyes
from flysim.world import World
cfg = Config(); w = World(cfg.sim.light_pos, cfg.sim.light_radius, enable_vision=True); e = Eyes(w, cfg)
o, h = w.fly_pos(), w.heading()
G, B, T = e._dist_grid, e._dist_bearings, e._dist_areas
def est(area, b, mode):
    ab = abs(b); curve = np.array([np.interp(ab, B, T[:, i]) for i in range(len(G))])
    if mode == "lin": return float(np.interp(area, curve[::-1], G[::-1]))
    return float(np.exp(np.interp(np.log(area), np.log(curve[::-1]), np.log(G[::-1]))))
errs = {"lin": [], "log": []}
print(" b   d_true   lin    log")
for bd in (0, 20, 50, 100):
    for d in (1.1, 1.4, 1.8, 2.25, 2.7, 3.3, 4.2, 5.5, 7.0, 9.5):
        a = np.deg2rad(bd); w.set_light([o[0]+d*np.cos(h+a), o[1]+d*np.sin(h+a), .8])
        for n in e.cams: e._lit_ommatidia(n)
        area = sum(e._area.values())
        if area < cfg.vision.min_area: continue
        r = {m: est(area, a, m) for m in errs}
        for m in errs: errs[m].append(abs(r[m] - d) / d)
        print(f"{bd:3d} {d:6.2f}  {r['lin']:5.2f}  {r['log']:5.2f}")
for m in errs: print(m, "median rel err", round(float(np.median(errs[m])), 3), "p90", round(float(np.percentile(errs[m], 90)), 3), "n", len(errs[m]))
