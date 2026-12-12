"""Upstream readouts instead of DNp01 / the ridge decoder (default model = research preset,
warm-up 0). W unchanged, no injected current.

Test 1, LPLC2 population readout for looming: mean rate of all LPLC2 per 1-ms step, smoothed over
50 ms. Conditions as scripts/test_lc_drive.py (baseline, loom, recede, bar; 100 ms warm-up on the
first frame, 500 ms), photoreceptor drive, stock and with Reichardt T4/T5 input (ds_gain 60, the
looming_brain default), 5 runs (random start voltages, seeds 1000-1004).
Trigger: smoothed LPLC2 rate > 2 x the baseline condition's mean rate at any time in the window.
Test 2, AOTU019 left / right for phototaxis: Retinotopy.current at +60, +20, -20, -60 deg and no
light, WARMUP_STEPS then snapshot_steps, 5 runs; rule turn = k * (AOTU019_L - AOTU019_R) [Hz].
Writes outputs/upstream_readout.txt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, RESEARCH, WARMUP_STEPS
from flysim.looming_brain import ColumnModel, LoomingBrain
from flysim.retinotopy import Retinotopy
from scripts.test_lc_drive import CONDS, N_RUNS, T, stim

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
out(f"model: research preset {RESEARCH}, warm-up {WARMUP_STEPS}")
b = LIFBrain()
cm = ColumnModel(b)
lplc2 = torch.as_tensor(np.where(cm.type_of == "LPLC2")[0], device=b.dev)
aotu = {s: torch.as_tensor(np.where((cm.type_of == "AOTU019") & (cm.side_of == s))[0], device=b.dev)
        for s in ("left", "right")}


def rand_reset(reset, seed):
    reset()
    g = torch.Generator(device=b.dev).manual_seed(seed)
    b.v += torch.rand(b.N, generator=g, device=b.dev) * (b.p.thr - b.p.v_rest)


# ---------------- Test 1 ----------------
SMOOTH = 50
for reich in (False, True):
    lb = LoomingBrain(b, cm, reichardt=reich)
    tr = {}
    for c in CONDS:
        tr[c] = []
        for r in range(N_RUNS):
            rand_reset(lb.reset, 1000 + r)
            st = stim(c, cm)
            for _ in range(100):
                lb.step(st(0))
            x = np.array([float(lb.step(st(t))[lplc2].sum()) for t in range(T)]) * 1000 / len(lplc2)
            tr[c].append(np.convolve(x, np.ones(SMOOTH) / SMOOTH, mode="valid"))   # Hz, 50 ms window
    base = np.mean([t.mean() for t in tr["baseline"]])
    thr = 2 * base
    out(f"\n== Test 1, LPLC2 population ({len(lplc2)} neurons), "
        f"{'Reichardt T4/T5 input (ds_gain 60)' if reich else 'stock (photoreceptor drive only)'} ==")
    out(f"  {'cond':9s} {'mean Hz (runs)':>16s} {'peak 50-ms Hz':>14s} {'trigger > ' + f'{thr:.2f} Hz':>18s}")
    det = {}
    for c in CONDS:
        m = np.array([t.mean() for t in tr[c]]); pk = np.array([t.max() for t in tr[c]])
        det[c] = int((pk > thr).sum())
        out(f"  {c:9s} {m.mean():8.2f} +- {m.std():4.2f} {pk.mean():8.2f} +- {pk.std():4.2f} {det[c]:>14d}/{N_RUNS}")
    lm = np.mean([t.mean() for t in tr["loom"]]); rm = np.mean([t.mean() for t in tr["recede"]])
    out(f"  loom / recede (mean rate): {lm / rm:.2f}; detection loom {det['loom']}/{N_RUNS}, recede "
        f"{det['recede']}/{N_RUNS}, bar {det['bar']}/{N_RUNS}, baseline {det['baseline']}/{N_RUNS} "
        f"(target loom > 80%, recede / baseline < 20%)")

# ---------------- Test 2 ----------------
retino = Retinotopy(b)
out(f"\n== Test 2, AOTU019 (left {len(aotu['left'])}, right {len(aotu['right'])} neurons), "
    f"{WARMUP_STEPS} warm-up + {b.p.snapshot_steps} steps, {N_RUNS} runs ==")
out(f"  {'bearing':>8s} {'AOTU019_L Hz':>14s} {'AOTU019_R Hz':>14s} {'L - R Hz':>14s} {'target -sin':>12s}")
I0 = torch.zeros(b.N, device=b.dev); I0[b.inL] = b.p.base_current; I0[b.inR] = b.p.base_current
LR = {}
for bear in (60.0, 20.0, -20.0, -60.0, None):
    I = retino.current(np.radians(bear)) if bear is not None else I0
    vals = []
    for r in range(N_RUNS):
        rand_reset(b.reset, 1000 + r)
        for _ in range(WARMUP_STEPS):
            b.step(I)
        c = {s: 0.0 for s in aotu}
        for _ in range(b.p.snapshot_steps):
            sp_ = b.step(I)
            for s_, ix in aotu.items():
                c[s_] += float(sp_[ix].mean())
        vals.append([1000 * c["left"] / b.p.snapshot_steps, 1000 * c["right"] / b.p.snapshot_steps])
    v = np.array(vals); d = v[:, 0] - v[:, 1]
    LR[bear] = d
    tgt = -np.sin(np.radians(bear)) if bear is not None else 0.0
    out(f"  {str(bear):>8s} {v[:, 0].mean():8.1f} +- {v[:, 0].std():4.1f} {v[:, 1].mean():8.1f} +- {v[:, 1].std():4.1f} "
        f"{d.mean():+8.1f} +- {d.std():4.1f} {tgt:+12.2f}")
b4 = np.array([LR[x].mean() for x in (60.0, 20.0, -20.0, -60.0)])
tg = -np.sin(np.radians([60, 20, -20, -60]))
corr = float(np.corrcoef(b4, tg)[0, 1])
out(f"  correlation of mean L - R with the target -sin(bearing) over the 4 bearings: {corr:+.2f}")
out(f"  sign split: +60/+20 vs -20/-60 means {b4.round(1).tolist()}; consistent with the target "
    f"{'yes' if np.all(np.sign(b4) == np.sign(tg)) else 'no'}, with the opposite polarity "
    f"{'yes' if np.all(np.sign(b4) == -np.sign(tg)) else 'no'}")
for k in (0.01, 0.05, 0.1, 0.5, 1.0):
    turns = {x: np.clip(k * LR[x], -1, 1) for x in LR}
    out(f"  k {k:<5g}: turn mean " + ", ".join(f"{str(x)}: {turns[x].mean():+.2f}" for x in LR))
(OUTPUT_DIR / "upstream_readout.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
