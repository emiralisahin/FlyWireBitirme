"""Step 2: flyvis graded optic lobe bridged into the spiking FlyWire LIF (W unchanged).

Every FlyWire neuron of a flyvis cell type (R1-6 <- flyvis R1, R7, R8, lamina, medulla, T1-T5, Tm/TmY;
Am1 <- Am, TmY9q(_perp) <- TmY9, CT1 <- mean of CT1(Lo1)) is replaced by spikes generated from the
graded flyvis activity: rate = K x relu(v) Hz (capped at 1000), the neuron's own column = the nearest
flyvis column of that type in the eye frame (photoreceptors: column of their lamina targets), or the
type's mean when FlyWire gives it no column. The flyvis grid is aligned with each FlyWire eye by the
hex symmetry that best matches the T4/T5 preferred directions (60 deg x 2 rotation, mirrored; both
eyes). Spikes: A Poisson (p = rate x 1 ms), B deterministic (phase accumulator, random start phase).
The LIF gets no other input (no photoreceptor current, nothing into any readout); the forced spikes
propagate through the unchanged W to LPC1, LPLC2, LC4, DNp01 and the rest. Default model (research
preset). Test 2: baseline / loom / recede / bar (scripts/test_lc_drive.stim), 300 ms bright background
first, 500 ms window, 5 runs. K is not given by flyvis (its activity has no unit): 100 and 30 Hz per unit.
Writes outputs/flyvis_bridge.txt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR
from flysim.flyvis_graded import FlyvisGraded
from flysim.looming_brain import ColumnModel
from scripts.test_lc_drive import CONDS, T, stim

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
f = FlyvisGraded()
b = LIFBrain(); cm = ColumnModel(b)
ROT, FLIP = 2, True
fxy = f.col_xy(rot=ROT, flip=FLIP)
TY = cm.type_of.astype(str)
FW2FV = {t: t for t in f.types if t in set(TY)}
FW2FV.update({"R1-6": "R1", "Am1": "Am", "TmY9q": "TmY9", "TmY9q__perp": "TmY9"})

# positions of every FlyWire neuron in the eye frame
pos = cm.xy.copy()
pos[cm.pr_idx] = cm.pr_xy
src, col_src = [], []          # bridged FlyWire neuron -> flyvis neuron index (or -1 - type for the type mean)
n_col = n_mean = 0
fv_col = {(u, v): k for k, (u, v) in enumerate(map(tuple, f.col_uv))}
for fw_t, fv_t in FW2FV.items():
    cand = f.of_type(fv_t)
    cxy = fxy[[fv_col[(f.u[i], f.v[i])] for i in cand]]
    for i in np.where(TY == fw_t)[0]:
        src.append(i)
        if not np.isnan(pos[i, 0]):
            col_src.append(int(cand[np.argmin(((cxy - pos[i]) ** 2).sum(1))])); n_col += 1
        else:
            col_src.append(-1 - f.types.index(fv_t)); n_mean += 1
ct1 = np.where(TY == "CT1")[0]
src += list(ct1); col_src += [-1 - f.types.index("CT1(Lo1)")] * len(ct1); n_mean += len(ct1)
src = torch.as_tensor(src, device=b.dev); col_src = np.array(col_src)
by_col = torch.as_tensor(np.where(col_src >= 0)[0], device=b.dev)
fv_of = torch.as_tensor(col_src[col_src >= 0], device=b.dev)
by_mean = torch.as_tensor(np.where(col_src < 0)[0], device=b.dev)
mean_type = -1 - col_src[col_src < 0]
type_members = [torch.as_tensor(f.of_type(t), device=b.dev) for t in f.types]
out(f"bridged FlyWire neurons: {len(src)} ({n_col} by own column, {n_mean} by type mean); "
    f"flyvis frame: rotation {ROT} x 60 deg, mirrored {FLIP}")

RD = ["LPC1", "LPLC2", "LC4", "DNp01", "T4a", "T5a", "Mi1"]
idx = {k: torch.as_tensor(np.where(TY == k)[0], device=b.dev) for k in RD}
I0 = torch.zeros(b.N, device=b.dev)


def bridged_rates(v, K):
    a = torch.relu(v)
    r = torch.empty(len(src), device=b.dev)
    r[by_col] = a[fv_of]
    tm = torch.stack([a[m].mean() for m in type_members])
    r[by_mean] = tm[torch.as_tensor(mean_type, device=b.dev)]
    return (K * r).clamp(max=1000.0)


def run(cond, seed, K, mode):
    gen = torch.Generator(device=b.dev).manual_seed(seed)
    f.reset(); b.reset()
    b.v += torch.rand(b.N, generator=gen, device=b.dev) * (b.p.thr - b.p.v_rest)
    phase = torch.rand(len(src), generator=gen, device=b.dev)
    at = stim(cond, cm)
    acc = {k: 0.0 for k in RD}
    for t in range(-300, T):
        f_ = (lambda p, s: np.ones(len(p), np.float32)) if t < 0 else at(t)
        v = f.step(torch.as_tensor(f_(fxy, "left"), device=f.dev))
        r = bridged_rates(v, K) / 1000.0                         # spikes per 1 ms step
        if mode == "poisson":
            sp_ = (torch.rand(len(src), generator=gen, device=b.dev) < r).float()
        else:
            phase += r; sp_ = (phase >= 1).float(); phase -= sp_
        b.step(I0)
        b.s[src] = sp_                                           # forced spikes propagate on the next step
        if t >= 0:
            for k, i in idx.items():
                acc[k] += float(b.s[i].sum())
    assert torch.isfinite(b.v).all(), "numerical explosion"
    return acc


results = {}
for K in (100.0, 30.0):
    for mode in ("poisson", "deterministic"):
        res = {c: [run(c, 1000 + r, K, mode) for r in range(5)] for c in CONDS}
        results[(K, mode)] = res
        out(f"\n== K {K:g} Hz per unit, {mode} spikes ==")
        for k in RD:
            n_ = {c: np.array([x[k] for x in res[c]]) for c in CONDS}
            other = np.concatenate([n_[c] for c in CONDS if c != "loom"])
            out(f"  {k:6s} Hz " + ", ".join(f"{c} {1000 * n_[c].mean() / T / len(idx[k]):.2f}" for c in CONDS)
                + f"; loom/recede {(n_['loom'].sum() + 1) / (n_['recede'].sum() + 1):.2f}; "
                f"every loom run above every other run: {'yes' if n_['loom'].min() > other.max() else 'no'}")
np.save(OUTPUT_DIR / "flyvis_bridge_counts.npy", {f"{k[0]}_{k[1]}": v for k, v in results.items()}, allow_pickle=True)
(OUTPUT_DIR / "flyvis_bridge.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
