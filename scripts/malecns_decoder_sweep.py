"""MaleCNS decoder gain sweep, same protocol as scripts/malecns_train_decoder.py (360 bearings, WARMUP_STEPS
warm-up, snapshot_steps readout, 60-degree held-out blocks by bearing). The LIF has no noise source, so the three
"draws" per gain shift the 360 training bearings by a seeded random offset inside one 1-degree step (draw 0 = the
original grid). Saves no decoder.   FLYSIM_DATA=malecns python scripts/malecns_decoder_sweep.py [--gains 20,30]
Appends rows to outputs/malecns/decoder_sweep_retrain.csv."""
import argparse, csv, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import MALECNS, OUTPUT_DIR, WARMUP_STEPS, RetinotopyParams
from flysim.decoder import TurnDecoder
from flysim.retinotopy import Retinotopy
assert MALECNS, "run with FLYSIM_DATA=malecns"
ap = argparse.ArgumentParser(); ap.add_argument("--gains", default="20,30,40,50,60,80,100"); ap.add_argument("--draws", type=int, default=3)
a = ap.parse_args()
brain = LIFBrain(); out = OUTPUT_DIR / "decoder_sweep_retrain.csv"; new = not out.exists()
for gain in map(float, a.gains.split(",")):
    retino = Retinotopy(brain, replace(RetinotopyParams(), gain=gain))
    for draw in range(a.draws):
        t0 = time.time()
        off = 0.0 if draw == 0 else np.random.default_rng(draw).uniform(0, 2 * np.pi / 360)
        angs = np.linspace(-np.pi, np.pi, 360, endpoint=False) + off
        X = np.array([brain.snapshot(retino.current(x), warmup=WARMUP_STEPS).cpu().numpy() for x in angs])
        groups = ((np.rad2deg((angs + np.pi) % (2 * np.pi) - np.pi) + 180) // 60).astype(int)
        r2, sign = TurnDecoder.cross_validate(X, -np.sin(angs), groups, verbose=False)
        row = dict(gain=gain, draw=draw, offset_deg=round(np.degrees(off), 3), r2=round(r2, 4), sign=round(sign, 4), wall_s=round(time.time() - t0))
        print(row, flush=True)
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=row.keys())
            if new: w.writeheader(); new = False
            w.writerow(row)
