"""Walk straight for N steps, then dump what each eye sees and which ommatidia are 'lit'."""
import sys
from pathlib import Path
import numpy as np, mujoco, imageio.v2 as imageio
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config, OUTPUT_DIR
from flysim.vision import Eyes
from flysim.world import World

N = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
cfg = Config()
w = World(cfg.sim.light_pos, cfg.sim.light_radius, enable_vision=True)
eyes = Eyes(w, cfg)
for _ in range(N):
    w.step(0.75, 0.75)
print("pos", w.fly_pos(), "heading deg", np.rad2deg(w.heading()), "true bearing deg", np.rad2deg(w.bearing_to_light()))
print("observe", eyes.observe(), "bearing", eyes.bearing())
out = OUTPUT_DIR / "debug_vision"; out.mkdir(parents=True, exist_ok=True)
row = []
for name in eyes.cams:
    r = eyes.renderers[name]; r.update_scene(w.mj_d, camera=eyes.cams[name]); img = r.render()
    y = np.minimum(img[:, :, 0].astype(int), img[:, :, 1]) - img[:, :, 2]
    print(name, "pixels yellow>120:", int((y > 120).sum()), " yellowness pctl 99/99.9/max:", np.percentile(y, [99, 99.9]), y.max())
    row.append(img)
imageio.imwrite(out / f"eyes_{N}.png", np.concatenate(row, axis=1))
