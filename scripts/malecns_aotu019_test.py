"""MaleCNS Test 1 with R7/R8 columns from Janelia's table vs the earlier derived columns.
Run with FLYSIM_DATA=malecns (default MaleCNS model; W unchanged). Bearings +60 / +20 / -20 / -60 (+ = light on
the LEFT) and no light (base current only); WARMUP_STEPS then snapshot_steps; 5 runs, random start voltages.
Reports R7/R8 drive per eye, AOTU019 / DNa01 / DNa02 left and right rates, and AOTU019's input by presynaptic
type (signed synapses x presynaptic rate, light at +20). Writes outputs/malecns/aotu019_columns.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import DATA_DIR, MALECNS, OUTPUT_DIR, WARMUP_STEPS, RetinotopyParams
from flysim.retinotopy import Retinotopy

assert MALECNS, "run with FLYSIM_DATA=malecns"
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
b = LIFBrain(); p = b.p
cls = b.classification
tt = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
TY = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(cls.root_id).fillna("").to_numpy(dtype=str)
SIDE = cls.side.fillna("?").to_numpy(dtype=str)
W = sp.load_npz(DATA_DIR / "W.npz").tocsc()
GR = {f"{t} {s[0].upper()}": np.where((TY == t) & (SIDE == s))[0] for t in ("AOTU019", "DNa01", "DNa02", "R7", "R8") for s in ("left", "right")}
BEAR = (60.0, 20.0, -20.0, -60.0, None)


def run(retino, bearing, seed):
    I = retino.current(np.radians(bearing)) if bearing is not None else b.zero_current() * 0
    if bearing is None:
        I[b.inL] = p.base_current; I[b.inR] = p.base_current
    b.reset()
    g = torch.Generator(device=b.dev).manual_seed(seed)
    b.v += torch.rand(b.N, generator=g, device=b.dev) * (p.thr - p.v_rest)
    for _ in range(WARMUP_STEPS):
        b.step(I)
    r = torch.zeros(b.N, device=b.dev)
    for _ in range(p.snapshot_steps):
        r += b.step(I)
    return (r / p.snapshot_steps * 1000).cpu().numpy(), I.cpu().numpy()


for name, cf in (("derived columns (earlier build)", "column_assignment.csv.gz"),
                 ("Janelia table columns", "column_assignment_r78.csv.gz")):
    retino = Retinotopy(b, RetinotopyParams(column_file=cf))
    out(f"\n== {name}: R7/R8 driven by the bump: left eye {len(retino._L[0])}, right eye {len(retino._R[0])} ==")
    res = {be: [run(retino, be, 1000 + k) for k in range(5)] for be in BEAR}
    for be in BEAR:
        r = np.mean([x[0] for x in res[be]], 0); I = res[be][0][1]
        aL = [x[0][GR["AOTU019 L"]].mean() for x in res[be]]; aR = [x[0][GR["AOTU019 R"]].mean() for x in res[be]]
        d = np.array(aL) - np.array(aR)
        out(f"  bearing {'none' if be is None else f'{be:+.0f}'}: input current R7/R8 mean L {I[GR['R7 L']].mean():.1f} / R {I[GR['R7 R']].mean():.1f}; "
            + ", ".join(f"{k} {r[GR[k]].mean():.1f}" for k in ("R7 L", "R7 R", "AOTU019 L", "AOTU019 R", "DNa01 L", "DNa01 R", "DNa02 L", "DNa02 R"))
            + f" Hz; AOTU019 L-R {d.mean():+.1f} +- {d.std():.1f}")
    r = np.mean([x[0] for x in res[20.0]], 0)
    for s in ("left", "right"):
        post = np.where((TY == "AOTU019") & (SIDE == s))[0]
        w = np.asarray(W[:, post].sum(1)).ravel()
        c = pd.Series(w * r / 1000).groupby(TY).sum()
        nsyn = pd.Series(w).groupby(TY).sum()
        rate = pd.Series(r).groupby(TY).mean()
        top = c.reindex(c.abs().sort_values(ascending=False).index).head(8)
        out(f"  AOTU019 {s} inputs at +20 (synapses x presyn. rate, per ms): total exc {c[c > 0].sum():+.1f}, inh {c[c < 0].sum():+.1f}; "
            f"input synapses exc {nsyn[nsyn > 0].sum():+.0f}, inh {nsyn[nsyn < 0].sum():+.0f}; top: "
            + "; ".join(f"{t or '?'} {v:+.1f} ({nsyn[t]:+.0f} syn, {rate[t]:.1f} Hz)" for t, v in top.items()))
(OUTPUT_DIR / "aotu019_columns.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

# Upper bound that needs no column -> angle mapping: every R7/R8 of one eye at base + gain, the other at base.
retino = Retinotopy(b, RetinotopyParams(column_file="column_assignment_r78.csv.gz"))
out(f"\n== one eye fully lit (all its R7/R8 at base + gain {retino.p.gain:g}), 5 runs ==")
for eye, (ids, _), tgt in (("left", retino._L, b.inL), ("right", retino._R, b.inR)):
    I = torch.zeros(b.N, device=b.dev); I[b.inL] = p.base_current; I[b.inR] = p.base_current
    I[tgt[ids]] = p.base_current + retino.p.gain
    rs = []
    for k in range(5):
        b.reset(); g = torch.Generator(device=b.dev).manual_seed(1000 + k)
        b.v += torch.rand(b.N, generator=g, device=b.dev) * (p.thr - p.v_rest)
        r = torch.zeros(b.N, device=b.dev)
        for t in range(WARMUP_STEPS + p.snapshot_steps):
            s_ = b.step(I)
            if t >= WARMUP_STEPS:
                r += s_
        rs.append((r / p.snapshot_steps * 1000).cpu().numpy())
    r = np.mean(rs, 0)
    out(f"  {eye} eye lit: " + ", ".join(f"{k} {r[GR[k]].mean():.1f}" for k in ("R7 L", "R7 R", "AOTU019 L", "AOTU019 R", "DNa01 L", "DNa01 R", "DNa02 L", "DNa02 R")) + " Hz")
(OUTPUT_DIR / "aotu019_columns.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
