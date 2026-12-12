"""Targeted scaling of the medulla inhibition (diagnostic; W on disk unchanged, topology unchanged).

Only two edge sets are scaled, in memory, when LIFBrain / ColumnModel load data/W.npz:
L1 -> Mi1 and CT1 -> T5a/b/c/d, by s in {1 (reference), 0.01, 0.001, 0.0001}.
Slow Mi9 -> T4, Tm9 -> T5 synapses (tau 30 ms, LIFBrain.set_slow_synapses). No Python correlator,
no current into T4/T5 or any readout: the only input is photoreceptor current.
Retina drive: tonic (existing, 2 + 12 * lum) and tonic + high-pass (g 60, tau_lp 30 ms; see
scripts/test_retina_dynamics.py). Default model (research preset).
Step 2: dark bar swept along the T4a axis both ways (0.1 deg/ms, 1200 ms, seed 1000).
Step 3: baseline / loom / recede / bar (scripts/test_lc_drive.stim), 5 runs (seeds 1000-1004).
Writes outputs/medulla_scaling.txt.
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import DATA_DIR, OUTPUT_DIR
from flysim.looming_brain import bar
from scripts.test_lc_drive import CONDS, T, stim

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
BRIGHT = lambda xy, s: np.ones(len(xy), np.float32)
_load = sp.load_npz
W0 = _load(DATA_DIR / "W.npz").tocsr()
cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
tt = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
TY = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(cls.root_id).fillna("").to_numpy(dtype=str)
L1, MI1, CT1 = (np.where(TY == t)[0] for t in ("L1", "Mi1", "CT1"))
T5 = np.where(np.char.startswith(TY, "T5"))[0]


def scaled_W(s):
    W = W0.tocoo()
    m = (np.isin(W.row, L1) & np.isin(W.col, MI1)) | (np.isin(W.row, CT1) & np.isin(W.col, T5))
    d = W.data.astype(np.float32).copy(); d[m] *= s
    return sp.csr_matrix((d, (W.row, W.col)), shape=W.shape), int(m.sum()), float(W.data[m].sum())


class Retina:
    def __init__(self, b, cm, hp=0.0, tau_lp=30.0):
        self.b, self.cm, self.hp, self.a = b, cm, hp, 1.0 / tau_lp
        self.pr = torch.as_tensor(cm.pr_idx, device=b.dev)
        self.I0 = torch.zeros(b.N, device=b.dev)
        self.I0[torch.as_tensor(b.in_left, device=b.dev)] = b.p.base_current
        self.I0[torch.as_tensor(b.in_right, device=b.dev)] = b.p.base_current
        self.lp = None

    def reset(self):
        self.b.reset(); self.lp = None

    def step(self, f):
        lum = np.empty(len(self.cm.pr_idx), np.float32)
        for side in ("left", "right"):
            m = self.cm.pr_hemi == side
            lum[m] = f(self.cm.pr_xy[m], side)
        lum = torch.from_numpy(lum).to(self.b.dev)
        if self.lp is None:
            self.lp = lum.clone()
        self.lp += self.a * (lum - self.lp)
        I = self.I0.clone()
        I[self.pr] += 12.0 * lum + self.hp * (lum - self.lp)
        return self.b.step(I)


def run(rt, at, D, seed, idx):
    rt.reset()
    g = torch.Generator(device=rt.b.dev).manual_seed(seed)
    rt.b.v += torch.rand(rt.b.N, generator=g, device=rt.b.dev) * (rt.b.p.thr - rt.b.p.v_rest)
    for _ in range(100):
        rt.step(BRIGHT)
    acc = torch.zeros(rt.b.N, device=rt.b.dev)
    for t in range(D):
        acc += rt.step(at(t))
    assert torch.isfinite(rt.b.v).all(), "numerical explosion"
    return {k: float(acc[i].sum()) for k, i in idx.items()}


TYPES = ["L1", "Mi1", "Tm3", "Mi9", "Tm9", "CT1", "T4a", "T4b", "T5a", "T5b", "LPC1", "LPLC2", "LC4", "DNp01"]
for s in (1.0, 0.01, 0.001, 0.0001):
    W, n, syn = scaled_W(s)
    sp.load_npz = lambda p, *a, **k: W if Path(p).name == "W.npz" else _load(p, *a, **k)
    from flysim.brain import LIFBrain
    from flysim.looming_brain import ColumnModel
    b = LIFBrain(); cm = ColumnModel(b)
    b.set_slow_synapses([(np.where(TY == "Mi9")[0], np.where(np.char.startswith(TY, "T4"))[0]),
                         (np.where(TY == "Tm9")[0], T5)], 30.0)
    sp.load_npz = _load
    idx = {k: torch.as_tensor(np.where(TY == k)[0], device=b.dev) for k in TYPES}
    pd_a = cm.ds_pd[TY[cm.ds_idx] == "T4a"].mean(0); pd_a /= np.linalg.norm(pd_a)
    out(f"\n==================== scale {s:g} on {n} edges ({syn:+.0f} synapses: L1 -> Mi1, CT1 -> T5) ====================")
    for name, hp in (("tonic (existing)", 0.0), ("tonic + high-pass g=60", 60.0)):
        rt = Retina(b, cm, hp=hp)
        sw = {sg: run(rt, (lambda sg: lambda t: bar(sg * (-60 + 0.1 * t), axis=pd_a))(sg), 1200, 1000, idx) for sg in (1, -1)}
        hz = lambda k, r: 1000 * r[k] / 1200 / len(idx[k])
        dsi = lambda k, sg: (sw[1][k] - sw[-1][k]) * sg / max(sw[1][k] + sw[-1][k], 1e-9)
        out(f"\n-- retina drive: {name}")
        out("  bar +a, Hz per neuron: " + ", ".join(f"{k} {hz(k, sw[1]):.1f}" for k in TYPES))
        out("  direction index: " + ", ".join(f"{k} {dsi(k, sg):+.2f}" for k, sg in
                                              (("T4a", 1), ("T4b", -1), ("T5a", 1), ("T5b", -1))))
        res = {c: [run(rt, stim(c, cm), T, sd, idx) for sd in range(1000, 1005)] for c in CONDS}
        for k in ("LPC1", "LPLC2", "LC4", "DNp01"):
            n_ = {c: np.array([r[k] for r in res[c]]) for c in CONDS}
            other = np.concatenate([n_[c] for c in CONDS if c != "loom"])
            out(f"  {k:5s} Hz " + ", ".join(f"{c} {1000 * n_[c].mean() / T / len(idx[k]):.2f}" for c in CONDS)
                + f"; loom/recede {(n_['loom'].sum() + 1) / (n_['recede'].sum() + 1):.2f}; "
                f"loom runs above every other run: {'yes' if n_['loom'].min() > other.max() else 'no'}")
    del b, cm, rt; gc.collect(); torch.cuda.empty_cache()
(OUTPUT_DIR / "medulla_scaling.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
