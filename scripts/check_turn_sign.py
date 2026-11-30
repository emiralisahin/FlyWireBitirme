"""Open-loop check: which (left_amp, right_amp) asymmetry turns the fly left (heading increases)?

    python scripts/check_turn_sign.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim  # noqa: F401
from flysim.world import World

for name, (l, r) in {"left_amp<right_amp": (0.2, 1.0), "left_amp>right_amp": (1.0, 0.2),
                     "equal": (0.7, 0.7)}.items():
    w = World((1000, 1000, 0.8))
    h0 = w.heading()
    for _ in range(1500):
        w.step(l, r)
    dh = np.rad2deg(np.arctan2(np.sin(w.heading() - h0), np.cos(w.heading() - h0)))
    print(f"{name:20s} -> heading change {dh:+7.1f} deg  (+ = turned LEFT)  "
          f"displacement {np.linalg.norm(w.fly_pos()[:2]):.2f}")
    w.close()
