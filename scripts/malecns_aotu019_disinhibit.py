"""MaleCNS only (FLYSIM_DATA=malecns): weaken the inhibition onto AOTU019 in memory and re-run Test 1.
Scaled edges: negative W edges from LT52, LT51, LAL046, AOTU009, AVLP590 onto AOTU019 (both sides), x s for
s in 1 / 0.1 / 0.01 / 0.001; plus, as an upper bound, ALL inhibitory edges onto AOTU019 x 0.01 and x 0.
W on disk and topology unchanged. Retinotopy with the Janelia R7/R8 columns (column_assignment_r78.csv.gz).
Bearings +60 / +20 / -20 / -60 (+ = light on the LEFT) and no light; 5 runs, random start voltages.
Writes outputs/malecns/aotu019_disinhibit.txt.
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import DATA_DIR, MALECNS, OUTPUT_DIR, WARMUP_STEPS, RetinotopyParams

assert MALECNS, "run with FLYSIM_DATA=malecns"
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
_load = sp.load_npz
W0 = _load(DATA_DIR / "W.npz").tocoo()
cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
tt = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
TY = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(cls.root_id).fillna("").to_numpy(dtype=str)
SIDE = cls.side.fillna("?").to_numpy(dtype=str)
AOTU = np.where(TY == "AOTU019")[0]
NAMED = ("LT52", "LT51", "LAL046", "AOTU009", "AVLP590")
GR = {f"{t} {s[0].upper()}": np.where((TY == t) & (SIDE == s))[0] for t in ("AOTU019", "DNa01", "DNa02", "R7") for s in ("left", "right")}
BEAR = (60.0, 20.0, -20.0, -60.0, None)


def scaled(s, named=True):
    m = np.isin(W0.col, AOTU) & (W0.data < 0)
    if named:
        m &= np.isin(TY[W0.row], NAMED)
    d = W0.data.astype(np.float32).copy(); d[m] *= s
    return sp.csr_matrix((d, (W0.row, W0.col)), shape=W0.shape), int(m.sum()), float(W0.data[m].sum())


VARIANTS = [(f"named inhibitors x {s:g}", s, True) for s in (1.0, 0.1, 0.01, 0.001)] + \
           [("ALL inhibitory inputs x 0.01 (upper bound)", 0.01, False), ("ALL inhibitory inputs x 0 (upper bound)", 0.0, False)]
for name, s, named in VARIANTS:
    W, n, syn = scaled(s, named)
    sp.load_npz = lambda p, *a, **k: W if Path(p).name == "W.npz" else _load(p, *a, **k)
    from flysim.brain import LIFBrain
    from flysim.retinotopy import Retinotopy
    b = LIFBrain(); p = b.p
    sp.load_npz = _load
    retino = Retinotopy(b, RetinotopyParams(column_file="column_assignment_r78.csv.gz"))
    out(f"\n== {name}: {n} edges onto AOTU019 ({syn:+.0f} synapses) scaled ==")
    for be in BEAR:
        if be is None:
            I = torch.zeros(b.N, device=b.dev); I[b.inL] = p.base_current; I[b.inR] = p.base_current
        else:
            I = retino.current(np.radians(be))
        rs = []
        for k in range(5):
            b.reset(); g = torch.Generator(device=b.dev).manual_seed(1000 + k)
            b.v += torch.rand(b.N, generator=g, device=b.dev) * (p.thr - p.v_rest)
            r = torch.zeros(b.N, device=b.dev)
            for t in range(WARMUP_STEPS + p.snapshot_steps):
                s_ = b.step(I)
                if t >= WARMUP_STEPS:
                    r += s_
            assert torch.isfinite(b.v).all(), "numerical explosion"
            rs.append((r / p.snapshot_steps * 1000).cpu().numpy())
        d = np.array([x[GR["AOTU019 L"]].mean() - x[GR["AOTU019 R"]].mean() for x in rs])
        r = np.mean(rs, 0)
        out(f"  bearing {'none' if be is None else f'{be:+.0f}'}: " + ", ".join(
            f"{k} {r[GR[k]].mean():.1f}" for k in ("AOTU019 L", "AOTU019 R", "DNa01 L", "DNa01 R", "DNa02 L", "DNa02 R"))
            + f" Hz; AOTU019 L-R {d.mean():+.1f} +- {d.std():.1f}")
    del b, retino; gc.collect(); torch.cuda.empty_cache()
(OUTPUT_DIR / "aotu019_disinhibit.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
