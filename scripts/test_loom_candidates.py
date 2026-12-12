"""Stress test of the loom candidates from outputs/loom_population_test.txt (default model =
research preset, W unchanged, no injected current into any readout).

Candidates: l-LNv #6593 and C3 #33459 (stock: photoreceptor drive only), LPC1 (164 neurons,
Reichardt T4/T5 input = HYBRID). Stimuli are in each eye's own frame (both eyes centred on (0, 0),
range about +-75 deg), so "centre" puts a disc in the middle of both eyes. Every stimulus starts
after 100 ms of bright background (so a sudden spot is a real onset); window = stimulus duration.
Looms: tan(r) law from 3 to 60 deg (scripts/looming_brain_diagnostic.loom_radius), then held.
5 runs per stimulus (seeds 1000-1004). Reports rate, spike count range and first-spike latency.
Writes outputs/loom_candidates_stress.txt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR
from flysim.looming_brain import ColumnModel, LoomingBrain, disc
from scripts.looming_brain_diagnostic import loom_radius

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
b = LIFBrain(); cm = ColumnModel(b)
BRIGHT = lambda xy, s: np.ones(len(xy), np.float32)


def loom(c=(0, 0), dur=500, eye=None, hold=0):
    def at(t):
        f = disc(c, loom_radius(min(t, dur), T=dur))
        return f if eye is None else (lambda xy, s: f(xy, s) if s == eye else BRIGHT(xy, s))
    return at, dur + hold


def recede(dur=500):
    return (lambda t: disc((0, 0), loom_radius(dur - min(t, dur), T=dur))), dur


def spot(r, dur=500):
    return (lambda t: disc((0, 0), r)), dur


def moving(r=15, dur=500):
    return (lambda t: disc((-60 + 120 * t / dur, 0), r)), dur


def dim(dur=500):
    return (lambda t: (lambda xy, s: np.full(len(xy), disc((0, 0), loom_radius(min(t, dur), T=dur))(xy, s).mean(),
                                               np.float32))), dur


STIM = {
    "baseline": ((lambda t: BRIGHT), 500),
    "loom centre 500 ms": loom(),
    "loom fast 250 ms (+250 hold)": loom(dur=250, hold=250),
    "loom slow 1000 ms": loom(dur=1000),
    "loom +30 deg x": loom((30, 0)),
    "loom -30 deg x": loom((-30, 0)),
    "loom +30 deg y (top)": loom((0, 30)),
    "loom -30 deg y (bottom)": loom((0, -30)),
    "loom left eye only": loom(eye="left"),
    "loom right eye only": loom(eye="right"),
    "recede": recede(),
    "sudden spot 10 deg": spot(10),
    "sudden spot 30 deg": spot(30),
    "sudden spot 60 deg": spot(60),
    "moving spot 15 deg": moving(),
    "dim (luminance-matched)": dim(),
}
GROUPS = {False: {"l-LNv #6593": [6593], "C3 #33459": [33459], "LPC1 (164)": list(np.where(cm.type_of == "LPC1")[0])},
          True: {"LPC1 (164)": list(np.where(cm.type_of == "LPC1")[0])}}
for reich, groups in GROUPS.items():
    lb = LoomingBrain(b, cm, reichardt=reich)
    idx = {k: torch.as_tensor(v, device=b.dev) for k, v in groups.items()}
    out(f"\n== {'Reichardt T4/T5 input (HYBRID: Python motion detector -> T4/T5)' if reich else 'stock (photoreceptors only)'} ==")
    out(f"  {'stimulus':30s} " + " ".join(f"{k + ': Hz, spikes/run, 1st spike ms':>44s}" for k in groups))
    for name, (at, D) in STIM.items():
        res = {k: [] for k in groups}
        for sd in range(1000, 1005):
            lb.reset()
            g = torch.Generator(device=b.dev).manual_seed(sd)
            b.v += torch.rand(b.N, generator=g, device=b.dev) * (b.p.thr - b.p.v_rest)
            for _ in range(100):
                lb.step(BRIGHT)
            tr = {k: [] for k in groups}
            for t in range(D):
                s = lb.step(at(t))
                for k, i in idx.items():
                    tr[k].append(float(s[i].sum()))
            for k in groups:
                x = np.array(tr[k]); res[k].append((x.sum(), int(np.argmax(x > 0)) if x.any() else None))
        cells = []
        for k in groups:
            n = np.array([r[0] for r in res[k]]); fs = [r[1] for r in res[k] if r[1] is not None]
            hz = 1000 * n.mean() / D / len(groups[k])
            cells.append(f"{hz:7.1f} Hz, {int(n.min()):4d}-{int(n.max()):<4d}, "
                         + (f"{int(np.median(fs)):4d} ({len(fs)}/5 fire)" if fs else "   - (0/5 fire)"))
        out(f"  {name:30s} " + " ".join(f"{c:>44s}" for c in cells))
(OUTPUT_DIR / "loom_candidates_stress.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
