"""Per color: false positives with the light far away; bearing/distance estimates with it near."""
import sys
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import COLORS, Config
from flysim.vision import Eyes
from flysim.world import World
for color in COLORS:
    cfg = Config(); cfg = replace(cfg, sim=replace(cfg.sim, light_color=color))
    w = World((1000, 1000, .8), cfg.sim.light_radius, enable_vision=True, color=color)
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        e = Eyes(w, cfg)
    o, h = w.fly_pos(), w.heading()
    w.set_light([1000, 1000, .8]); b0, n0 = e.bearing(); fp = sum(e._area.values())
    rows = []
    for bd, d in ((0, 3.0), (40, 3.0), (-40, 3.0), (90, 2.5), (0, 6.0)):
        a = np.deg2rad(bd); w.set_light([o[0] + d*np.cos(h+a), o[1] + d*np.sin(h+a), .8])
        b, n = e.bearing(); dd = e.distance(b)
        rows.append(f"{bd:+4d}deg/{d:.1f}m -> " + ("unseen" if b is None else f"b={np.rad2deg(b):+5.0f} d={dd:.2f}"))
    print(f"{color:8s} false-pos area (light far)={fp:4d} lit={n0:3d} | " + " | ".join(rows))
    e.close(); w.close()
