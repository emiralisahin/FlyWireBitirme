"""flyvis bridge, part 2 (setup as scripts/test_flyvis_bridge.py; W topology unchanged).

Step 1: why LPLC2 is silent. Absolute bridge (K 100, deterministic spikes), loom, run 0: presynaptic
spikes x W onto LPLC2, summed per presynaptic type over the 500 ms window (signed synaptic events per
LPLC2 neuron), with those types' rates, and LPLC2's mean membrane potential. Then every inhibitory
(negative) W edge onto LPLC2 is scaled by 0.01, in memory (no other edge changes), and Test 2 is re-run.
Step 2: baseline-subtracted bridge: rate = K x max(0, relu(v) - relu(v_base)), v_base = the flyvis state
after 300 ms of the static bright background (the blank stimulus every condition starts from).
K 100 and 300, deterministic spikes, with and without the LPLC2 disinhibition.
Test 2: baseline / loom / recede / bar, 300 ms bright first, 500 ms window, 5 runs.
Writes outputs/flyvis_bridge2.txt.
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
from flysim.flyvis_graded import FlyvisGraded
from scripts.test_lc_drive import CONDS, T, stim

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
_load = sp.load_npz
W0 = _load(DATA_DIR / "W.npz").tocsr()
cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
tt = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
TY = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(cls.root_id).fillna("").to_numpy(dtype=str)
LPLC2 = np.where(TY == "LPLC2")[0]


def lplc2_disinhibited(s=0.01):
    W = W0.tocoo()
    m = np.isin(W.col, LPLC2) & (W.data < 0)
    d = W.data.astype(np.float32).copy(); d[m] *= s
    return sp.csr_matrix((d, (W.row, W.col)), shape=W.shape), int(m.sum()), float(W.data[m].sum())


f = FlyvisGraded()
ROT, FLIP = 2, True
fxy = f.col_xy(rot=ROT, flip=FLIP)
ONE = torch.ones(len(fxy), device=f.dev)
f.reset()
for _ in range(300):
    f.step(ONE)
BASE = torch.relu(f.state.clone())                     # blank (static bright) flyvis activity


class Bridge:
    def __init__(self, W, swap_t4_t5=False):
        sp.load_npz = lambda p, *a, **k: W if Path(p).name == "W.npz" else _load(p, *a, **k)
        from flysim.brain import LIFBrain
        from flysim.looming_brain import ColumnModel
        self.b = b = LIFBrain(); self.cm = cm = ColumnModel(b)
        sp.load_npz = _load
        FW2FV = {t: t for t in f.types if t in set(TY)}
        FW2FV.update({"R1-6": "R1", "Am1": "Am", "TmY9q": "TmY9", "TmY9q__perp": "TmY9"})
        if swap_t4_t5:   # diagnostic only: FlyWire T4x <- flyvis T5x and T5x <- T4x (ON/OFF swapped)
            FW2FV.update({f"T4{x}": f"T5{x}" for x in "abcd"}); FW2FV.update({f"T5{x}": f"T4{x}" for x in "abcd"})
        pos = cm.xy.copy(); pos[cm.pr_idx] = cm.pr_xy
        fv_col = {(u, v): k for k, (u, v) in enumerate(map(tuple, f.col_uv))}
        src, col_src = [], []
        for fw_t, fv_t in FW2FV.items():
            cand = f.of_type(fv_t); cxy = fxy[[fv_col[(f.u[i], f.v[i])] for i in cand]]
            for i in np.where(TY == fw_t)[0]:
                src.append(i)
                col_src.append(int(cand[np.argmin(((cxy - pos[i]) ** 2).sum(1))]) if not np.isnan(pos[i, 0])
                               else -1 - f.types.index(fv_t))
        for i in np.where(TY == "CT1")[0]:
            src.append(i); col_src.append(-1 - f.types.index("CT1(Lo1)"))
        col_src = np.array(col_src)
        self.src = torch.as_tensor(src, device=b.dev)
        self.by_col = torch.as_tensor(np.where(col_src >= 0)[0], device=b.dev)
        self.fv_of = torch.as_tensor(col_src[col_src >= 0], device=b.dev)
        self.by_mean = torch.as_tensor(np.where(col_src < 0)[0], device=b.dev)
        self.mean_type = torch.as_tensor(-1 - col_src[col_src < 0], device=b.dev)
        self.members = [torch.as_tensor(f.of_type(t), device=b.dev) for t in f.types]
        self.I0 = torch.zeros(b.N, device=b.dev)

    def rates(self, v, K, delta):
        a = torch.relu(v)
        if delta:
            a = (a - BASE).clamp(min=0)
        r = torch.empty(len(self.src), device=self.b.dev)
        r[self.by_col] = a[self.fv_of]
        r[self.by_mean] = torch.stack([a[m].mean() for m in self.members])[self.mean_type]
        return (K * r).clamp(max=1000.0) / 1000.0

    def run(self, cond, seed, K, delta, record=False):
        b = self.b
        gen = torch.Generator(device=b.dev).manual_seed(seed)
        f.reset(); b.reset()
        b.v += torch.rand(b.N, generator=gen, device=b.dev) * (b.p.thr - b.p.v_rest)
        phase = torch.rand(len(self.src), generator=gen, device=b.dev)
        at = stim(cond, self.cm)
        acc = torch.zeros(b.N, device=b.dev); vsum = 0.0
        lp = torch.as_tensor(LPLC2, device=b.dev)
        for t in range(-300, T):
            fn = (lambda p, s: np.ones(len(p), np.float32)) if t < 0 else at(t)
            v = f.step(torch.as_tensor(fn(fxy, "left"), device=f.dev))
            phase += self.rates(v, K, delta)
            sp_ = (phase >= 1).float(); phase -= sp_
            b.step(self.I0)
            b.s[self.src] = sp_
            if t >= 0:
                acc += b.s
                vsum += float(b.v[lp].mean())
        assert torch.isfinite(b.v).all(), "numerical explosion"
        return acc.cpu().numpy(), vsum / T


RD = ["LPLC2", "LPC1", "LC4", "DNp01", "T4a", "T5a"]
IX = {k: np.where(TY == k)[0] for k in RD}


def test2(br, K, delta, title):
    res = {c: [br.run(c, 1000 + r, K, delta)[0] for r in range(5)] for c in CONDS}
    out(f"\n-- {title}")
    for k in RD:
        n_ = {c: np.array([x[IX[k]].sum() for x in res[c]]) for c in CONDS}
        other = np.concatenate([n_[c] for c in CONDS if c != "loom"])
        out(f"  {k:6s} Hz " + ", ".join(f"{c} {1000 * n_[c].mean() / T / len(IX[k]):.2f}" for c in CONDS)
            + f"; loom/recede {(n_['loom'].sum() + 1) / (n_['recede'].sum() + 1):.2f}; "
            f"every loom run above every other run: {'yes' if n_['loom'].min() > other.max() else 'no'}")


if __name__ == "__main__":
    # ---------- Step 1: inputs onto LPLC2 under the absolute bridge
    br = Bridge(W0)
    cnt, vm = br.run("loom", 1000, 100.0, False)
    w_in = np.asarray(W0[:, LPLC2].sum(1)).ravel()                      # synapses from each neuron onto all LPLC2
    contrib = pd.Series(cnt * w_in).groupby(TY).sum() / len(LPLC2)
    nz = pd.Series(np.abs(w_in)).groupby(TY).sum() / len(LPLC2)
    ntype = pd.Series(1, index=TY).groupby(level=0).sum()
    rate = pd.Series(cnt).groupby(TY).sum() / ntype * 1000 / T
    syn = pd.Series(w_in).groupby(TY).sum() / len(LPLC2)
    out("== Step 1: LPLC2 inputs, absolute bridge (K 100, deterministic), loom, run 0 ==")
    out(f"  LPLC2 mean membrane potential {vm:.1f} mV (rest -52, threshold -45, E_inh -70); "
        f"net synaptic events per LPLC2 neuron {contrib.sum():+.0f} (excitatory {contrib[contrib > 0].sum():+.0f}, "
        f"inhibitory {contrib[contrib < 0].sum():+.0f}) over 500 ms")
    for title, sel in (("largest inhibitory", contrib.sort_values().head(8)), ("largest excitatory", contrib.sort_values(ascending=False).head(8))):
        out(f"  {title}: " + "; ".join(f"{t or '?'} {v:+.0f} events ({syn[t]:+.1f} synapses/LPLC2, {rate[t]:.1f} Hz, "
                                        f"{'bridged' if t in set(TY[br.src.cpu().numpy()]) else 'LIF'})" for t, v in sel.items()))
    del br; gc.collect(); torch.cuda.empty_cache()

    Wd, n_in, s_in = lplc2_disinhibited()
    out(f"\n  LPLC2 disinhibition: {n_in} inhibitory edges onto LPLC2 ({s_in:+.0f} synapses) scaled by 0.01")
    brd = Bridge(Wd)
    test2(brd, 100.0, False, "Step 1: absolute bridge K 100, LPLC2 inhibition x 0.01")
    # ---------- Step 2: baseline-subtracted bridge
    for K in (100.0, 300.0):
        test2(brd, K, True, f"Step 2: baseline-subtracted bridge K {K:g}, LPLC2 inhibition x 0.01")
    del brd; gc.collect(); torch.cuda.empty_cache()
    br = Bridge(W0)
    for K in (100.0, 300.0):
        test2(br, K, True, f"Step 2: baseline-subtracted bridge K {K:g}, W unchanged")
    (OUTPUT_DIR / "flyvis_bridge2.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
