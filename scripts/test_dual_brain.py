"""Dual brain (flysim.dual_brain): looming via the graded MaleCNS model, phototaxis via the spiking FlyWire LIF.
1. No conflict: decoder turn from DualBrain.phototaxis == LIFBrain.snapshot + decoder (the default policy's
   arithmetic), before and after 1,000 graded steps, bearings +-60 / +-20 / 0.
2. Scenarios, 1 s each (200 graded steps of 5 ms; a phototaxis decision every 200 ms): light alone; light + loom
   on either side; light + recede; light + translating disc; light on one side + loom on the other.
   Loom: dark disc, half-angle atan(0.25 s / (1.02 s - t)), 2-70 deg; recede = time reverse; translating:
   12 deg disc sweeping 60 deg. Escape when either DNp01 > 0.5 (model units).
Writes outputs/dual_brain.txt.
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR, WARMUP_STEPS
from flysim.dual_brain import DualBrain

DEG = math.pi / 180
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
db = DualBrain()


def snap_turn(be):
    return float(np.clip(db.dec.predict(db.lif.snapshot(db.retino.current(be * DEG), warmup=WARMUP_STEPS).cpu().numpy()), -1, 1))


out("== 1. no conflict: turn (default policy arithmetic) vs dual brain, before / after 1,000 graded steps ==")
BEAR = (60, 20, 0, -20, -60)
ref = {be: snap_turn(be) for be in BEAR}
lum = db.luminance(20, (-45, 0, 30))
for _ in range(1000):
    db.loom_step(lum)
after = {be: db.phototaxis(be * DEG) for be in BEAR}
for be in BEAR:
    out(f"  bearing {be:+3d}: default {ref[be]:+.4f}, dual {after[be][0]:+.4f}, identical {ref[be] == after[be][0]}; "
        f"AOTU019 L {after[be][1][0]:.0f} / R {after[be][1][1]:.0f} Hz")

T = 200; t = np.arange(T) * 0.005; tc = 1.02
rad = np.clip(np.degrees(np.arctan(0.25 / np.maximum(tc - t, 1e-3))), 2, 70)
SC = [("light +20 alone", 20, lambda k: None), ("light -20 alone", -20, lambda k: None),
      ("light +20, loom left (az -45)", 20, lambda k: (-45, 0, rad[k])),
      ("light -20, loom right (az +45)", -20, lambda k: (45, 0, rad[k])),
      ("light +20, loom right (az +45)", 20, lambda k: (45, 0, rad[k])),
      ("light +20, recede left (az -45)", 20, lambda k: (-45, 0, rad[::-1][k])),
      ("light +20, translating disc left", 20, lambda k: (-45 + (t[k] / 1.0 - 0.5) * 60, 0, 12))]
out("\n== 2. scenarios (1 s; phototaxis turn every 200 ms, < 0 = left; escape when DNp01 > 0.5) ==")
tg, tl = [], []
for name, be, disc in SC:
    db.reset(); trig = None; peak = [0.0, 0.0]; turns = []
    for k in range(T):
        t0 = time.perf_counter()
        (dl, dr), esc = db.loom_step(db.luminance(be, disc(k)))
        tg.append(time.perf_counter() - t0)
        peak = [max(peak[0], dl), max(peak[1], dr)]
        if esc and trig is None:
            trig = (k, "L" if dl >= dr else "R")
        if k % 40 == 39:
            t0 = time.perf_counter(); turns.append(db.phototaxis(be * DEG)[0]); tl.append(time.perf_counter() - t0)
    ok = all((x < 0) == (be > 0) for x in turns)
    e = "no escape" if trig is None else (f"ESCAPE at {trig[0] * 5} ms by DNp01{trig[1]}"
                                         + (f", {1020 - trig[0] * 5} ms before contact, disc {rad[trig[0]]:.0f} deg" if "loom" in name else ""))
    out(f"  {name:34s}: {e}; DNp01 peak L {peak[0]:.2f} R {peak[1]:.2f}; turns " + " ".join(f"{x:+.2f}" for x in turns)
        + f" (sign correct: {ok})")
out(f"\n  time per graded step {1000 * np.median(tg):.1f} ms (5 ms simulated); per phototaxis decision "
    f"{1000 * np.median(tl):.0f} ms ({WARMUP_STEPS + db.lif.p.snapshot_steps} LIF steps); "
    f"GPU memory peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
(OUTPUT_DIR / "dual_brain.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
