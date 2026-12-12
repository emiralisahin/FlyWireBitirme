"""Sweep retinotopic input gain x snapshot length; score the ridge decoder by block-held-out R2.

    python scripts/sweep_decoder.py

One LIF run per (gain, angle) is read out at several durations (cumulative spike counts), so the
whole grid costs one run per gain. Held-out = each 60-degree bearing block is predicted by a
decoder that never saw that block.
"""
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim  # noqa: F401
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, RESEARCH, RetinotopyParams
from flysim.decoder import TurnDecoder
from flysim.retinotopy import Retinotopy

GAINS = [1, 2, 3, 5, 8, 12, 20, 30, 45, 60]
STEPS = [25, 50, 100, 200, 400]
N_ANGLES = 180

brain = LIFBrain()
angs = np.linspace(-np.pi, np.pi, N_ANGLES, endpoint=False)
y = -np.sin(angs)
groups = ((np.rad2deg(angs) + 180) // 60).astype(int)
rows = []

for gain in GAINS:
    retino = Retinotopy(brain, replace(RetinotopyParams(), gain=float(gain)))
    X = {s: [] for s in STEPS}
    for a in angs:
        I = retino.current(a)
        brain.reset()
        acc = torch.zeros(len(brain.out_idx), device=brain.dev)
        for t in range(1, max(STEPS) + 1):
            acc += brain.step(I)[brain.outT]
            if t in X:
                X[t].append((acc / t).cpu().numpy())
    for s in STEPS:
        r2, sign = TurnDecoder.cross_validate(np.array(X[s]), y, groups, verbose=False)
        rows.append(dict(gain=gain, steps=s, r2=round(r2, 3), sign=round(sign, 3),
                         mean_rate=round(float(np.mean(X[s])), 4)))
        print(f"gain={gain:3d} steps={s:3d}  R2={r2:+.3f}  sign={sign:.2f}  "
              f"mean_rate={rows[-1]['mean_rate']}", flush=True)

OUTPUT_DIR.mkdir(exist_ok=True)
# the research preset (FLYSIM_RESEARCH=1) writes its own file so the original sweep is kept
with open(OUTPUT_DIR / ("decoder_sweep_research.csv" if RESEARCH else "decoder_sweep.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)

print("\nheld-out R2 (rows=gain, cols=steps)")
print("gain " + "".join(f"{s:>8d}" for s in STEPS))
for g in GAINS:
    print(f"{g:4d} " + "".join(f"{r['r2']:>+8.2f}" for r in rows if r["gain"] == g))
