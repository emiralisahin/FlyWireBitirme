"""Re-score the best gains from the research sweep the way the closed loop reads the brain
(WARMUP_STEPS = 30 discarded, then 200 steps, 360 bearings), with and without warm-up.
Run with FLYSIM_RESEARCH=1. Writes outputs/research_gain_scores.txt."""
from dataclasses import replace
import sys
import numpy as np

from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, WARMUP_STEPS, RetinotopyParams
from flysim.decoder import TurnDecoder
from flysim.retinotopy import Retinotopy

gains = [float(g) for g in sys.argv[1:]] or [12.0, 20.0, 30.0]
b = LIFBrain()
assert b.research, "run with FLYSIM_RESEARCH=1"
angs = np.linspace(-np.pi, np.pi, 360, endpoint=False)
y, groups = -np.sin(angs), ((np.rad2deg(angs) + 180) // 60).astype(int)
lines = []
for g in gains:
    r = Retinotopy(b, replace(RetinotopyParams(), gain=g))
    for warm in (WARMUP_STEPS, 0):
        X = np.array([b.snapshot(r.current(a), warmup=warm).cpu().numpy() for a in angs])
        r2, sign = TurnDecoder.cross_validate(X, y, groups, verbose=False)
        lines.append(f"gain {g:4.0f}, warm-up {warm:2d}: R2 {r2:+.3f}, sign correct {sign:.2f}")
        print(lines[-1], flush=True)
(OUTPUT_DIR / "research_gain_scores.txt").write_text("\n".join(lines), encoding="utf-8")
