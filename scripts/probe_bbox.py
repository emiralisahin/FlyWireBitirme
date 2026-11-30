"""Close-range sizing cues: yellow pixel area vs bbox diagonal, per eye, plus leg-leak check."""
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
def stats(cam):
    r = e.renderers[cam]; r.update_scene(w.mj_d, camera=e.cams[cam]); im = r.render().astype(int)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    y = np.minimum(R, G) - B - 1.5 * np.abs(R - G); m = y > e.vp.yellow_threshold
    if not m.any(): return 0, 0.0, 0.0
    rows, cols = np.where(m)
    diag = np.hypot(rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)
    # amber-leg leak: pixels amber (R>>G>>B) that the mask accepted
    amber = (R > 150) & (G > 80) & (G < 0.8 * R) & (B < 80)
    return int(m.sum()), float(diag), float((m & amber).sum())
print("bearing 0: dist  areaL  diagL  areaR  diagR  legLeak   log10(area)")
for d in (0.7, 0.8, 0.9, 1.0, 1.2, 1.6, 2, 3, 4, 6, 8, 12):
    w.set_light([o[0] + d * np.cos(h), o[1] + d * np.sin(h), .8])
    a = [stats(n) for n in e.cams]
    print(f"{d:5.1f}  {a[0][0]:6d} {a[0][1]:6.1f}  {a[1][0]:6d} {a[1][1]:6.1f}  {int(a[0][2]+a[1][2]):4d}   {np.log10(max(a[0][0]+a[1][0],1)):.2f}")
