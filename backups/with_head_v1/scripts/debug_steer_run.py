"""Run a vision trial and print Steering state (escape flag, amps) every few brain updates."""
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
import flysim.sim as S
import flysim.control as C

b, steps, every = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
cfg = Config()
x, y = 0.5 + 5.4 * np.cos(np.deg2rad(b)), 5.4 * np.sin(np.deg2rad(b))
cfg = replace(cfg, sim=replace(cfg.sim, light_pos=(x, y, cfg.sim.light_pos[2]), n_steps=steps))
orig, n = C.Steering.update, [0]
def upd(self, turn, dist, bearing=0.0):
    out = orig(self, turn, dist, bearing)
    n[0] += 1
    if n[0] % every == 1:
        print(f"  upd {n[0]:4d} step~{(n[0]-1)*50:5d} bearing {np.rad2deg(bearing):+6.0f} dist {dist:5.2f} "
              f"raw_turn {turn:+.2f} ema {self.turn_ema:+.2f} escaping={self.escaping!s:5} "
              f"L {out[0]:.2f} R {out[1]:.2f}", flush=True)
    return out
C.Steering.update = upd
S.run("vision", cfg, record=False, verbose=False)
