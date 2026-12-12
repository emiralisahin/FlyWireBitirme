"""Three proposed DNp01 calibrations, run on the default model (research preset: full conductance,
two-compartment DNp01/DNa, no warm-up). No injected current anywhere. W on disk is never changed:
every W edit is applied in memory when LIFBrain loads data/W.npz.

Step 1, weight scaling (rules as given in the request; no published source found for them):
  prune |W| < 6 synapses -> 0; inter-areal edges x 0.02, where "areas" are optic lobe (super_class
  optic / visual_projection / visual_centrifugal + photoreceptors R1-6, R7, R8) vs everything else;
  inputs onto pooling cells (LC4, LPLC2, LPi*, HS*, VS*, H1, H2) x 0.001.
Step 2, DNp01 biophysics on the default W: leak factor (membrane resistance x rm) and resting
  potential, LIFBrain.set_intrinsic on the two-compartment DNp01. The model has no Ohm or
  capacitance units, so "50-100 MOhm" cannot be set literally; rm is swept both ways.
Step 3, AN08B098 (FlyWire AN_GNG_187) feedback: MaleCNS edges DNp06 -> AN08B098 (221 synapses),
  DNp11 -> AN08B098 (1), AN08B098 -> DNp01 (399), all cholinergic, added to W in memory, split
  per FlyWire neuron so each target keeps the MaleCNS mean input per neuron (type level). These add edges (a
  topology change, required by the step). In the two-compartment DNp01 they land like any
  synapse (soma_frac 0.3 on the soma), not on a separate axon compartment.
Stimulus: photoreceptor drive as in looming_brain_diagnostic.py (stock, no Reichardt), 100 ms
warm-up on the first frame, 500 ms per condition, 5 runs (random start voltages, seeds 1000-1004).
Writes outputs/calibration_tests.txt.
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import DATA_DIR, OUTPUT_DIR, RESEARCH
from scripts.test_lc_drive import CONDS, N_RUNS, T, stim

assert RESEARCH, "meant for the default research preset"
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
_load = sp.load_npz
W0 = _load(DATA_DIR / "W.npz").tocsr()
cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
tt = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
TY = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(cls.root_id).fillna("").values
SIDE = cls.side.fillna("?").values
ix = lambda t: np.where(TY == t)[0]


def step1_W():
    W = W0.copy().tocoo()
    keep = np.abs(W.data) >= 6
    pre, post, w = W.row[keep], W.col[keep], W.data[keep].astype(np.float32)
    optic = np.isin(cls.super_class.values, ["optic", "visual_projection", "visual_centrifugal"]) | \
        np.isin(TY, ["R1-6", "R7", "R8"])
    inter = optic[pre] != optic[post]
    pool = pd.Series(TY).str.match(r"^(LC4|LPLC2|LPi.*|HS[NES]|VS\d+|H1|H2)$").values
    w[inter] *= 0.02
    w[pool[post]] *= 0.001
    out(f"  Step 1 W: pruned {int((~keep).sum())} edges (< 6 synapses) of {W.nnz}; inter-areal x0.02: "
        f"{int(inter.sum())} edges; inputs onto {int(pool.sum())} pooling cells x0.001: {int(pool[post].sum())} edges")
    for a, b in (("LC4", "DNp01"), ("LPLC2", "DNp01")):
        m = np.isin(pre, ix(a)) & np.isin(post, ix(b))
        out(f"    {a} -> {b}: {W0[ix(a)][:, ix(b)].sum():.0f} synapses -> {w[m].sum():.1f} after scaling")
    return sp.csr_matrix((w, (pre, post)), shape=W.shape)


def step3_W():
    """Add the MaleCNS DNp06/DNp11 -> AN08B098 -> DNp01 edges (type level, per side)."""
    # MaleCNS total synapses S and target count m_B: each FlyWire target keeps the MaleCNS mean
    # input S / m_B, spread evenly over the FlyWire source neurons of type A (type level, all-to-all)
    add = {("DNp06", "AN_GNG_187"): (221, 10), ("DNp11", "AN_GNG_187"): (1, 10), ("AN_GNG_187", "DNp01"): (399, 2)}
    rows, cols, vals = [], [], []
    for (a, b), (syn, m_b) in add.items():
        A, B = ix(a), ix(b)
        for i in A:
            for j in B:
                rows.append(i); cols.append(j); vals.append(syn / m_b / len(A))
    extra = sp.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=W0.shape)
    out(f"  Step 3 W: +{extra.nnz} edges, +{extra.sum():.0f} synapses (DNp06 {len(ix('DNp06'))}, "
        f"DNp11 {len(ix('DNp11'))}, AN_GNG_187 {len(ix('AN_GNG_187'))}, DNp01 {len(ix('DNp01'))} neurons)")
    return (W0 + extra).tocsr()


def make_brain(W):
    sp.load_npz = lambda p, *a, **k: W if Path(p).name == "W.npz" else _load(p, *a, **k)
    try:
        from flysim.brain import LIFBrain
        return LIFBrain()
    finally:
        sp.load_npz = _load


def test2(brain, label, intrinsic=None):
    from flysim.looming_brain import ColumnModel, LoomingBrain
    cm = ColumnModel(brain)
    lb = LoomingBrain(brain, cm, reichardt=False)
    if intrinsic:
        brain.set_intrinsic(ix("DNp01"), **intrinsic)
    g = {n: torch.as_tensor(ix(n), device=brain.dev) for n in ("DNp01", "LC4", "LPLC2", "DNp06", "AN_GNG_187")}
    res = {}
    for c in CONDS:
        acc = {n: [] for n in g}
        vmin = []
        for r in range(N_RUNS):
            lb.reset()
            gen = torch.Generator(device=brain.dev).manual_seed(1000 + r)
            brain.v += torch.rand(brain.N, generator=gen, device=brain.dev) * (brain.p.thr - brain.p.v_rest)
            st = stim(c, cm)
            for _ in range(100):
                lb.step(st(0))
            cnt = {n: 0.0 for n in g}
            vm = 1e9
            for t in range(T):
                s = lb.step(st(t))
                for n, i in g.items():
                    cnt[n] += float(s[i].sum())
                vm = min(vm, float(brain.v[g["DNp01"]].min()))
            assert torch.isfinite(brain.v).all(), "numerical explosion"
            for n in g:
                acc[n].append(1000 * cnt[n] / T / len(g[n]))
            vmin.append(vm)
        res[c] = ({n: (np.mean(v), np.std(v)) for n, v in acc.items()}, min(vmin))
    out(f"  -- {label}")
    out(f"     {'cond':9s} {'DNp01 Hz':>14s} {'LC4':>7s} {'LPLC2':>7s} {'DNp06':>7s} {'AN_GNG_187':>10s} {'DNp01 min v':>12s}")
    for c, (r, vm) in res.items():
        out(f"     {c:9s} {r['DNp01'][0]:7.1f} +-{r['DNp01'][1]:5.1f} {r['LC4'][0]:7.1f} {r['LPLC2'][0]:7.1f} "
            f"{r['DNp06'][0]:7.1f} {r['AN_GNG_187'][0]:10.1f} {vm:10.1f} mV")
    q = lambda n, a, b: res[a][0][n][0] / res[b][0][n][0] if res[b][0][n][0] else float("nan")
    out(f"     loom/recede: DNp01 {q('DNp01', 'loom', 'recede'):.2f}, LPLC2 {q('LPLC2', 'loom', 'recede'):.2f}; "
        f"DNp01 loom - max(baseline, recede, bar) = "
        f"{res['loom'][0]['DNp01'][0] - max(res[c][0]['DNp01'][0] for c in ('baseline', 'recede', 'bar')):+.1f} Hz")
    return res


def run(W, label, intrinsic=None):
    b = make_brain(W)
    r = test2(b, label, intrinsic)
    del b; gc.collect(); torch.cuda.empty_cache()
    return r


out(__doc__.strip().split("\n\n")[0] + "\n")
if "--step3-only" in sys.argv:
    out("== Step 3: AN08B098 (AN_GNG_187) feedback ==")
    run(step3_W(), "Step 3 W, default DNp01")
    (OUTPUT_DIR / "calibration_tests_step3.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    sys.exit()
out("== Reference: default preset, unmodified W ==")
run(W0, "default W")
out("\n== Step 1: weight scaling ==")
W1 = step1_W()
run(W1, "Step 1 W")
out("\n== Step 2: DNp01 leak factor (Rm) and resting potential, default W ==")
for rm in (0.1, 0.5, 2.0, 5.0):
    for vr in (-55.0, -60.0):
        run(W0, f"DNp01 Rm x{rm:g}, v_rest {vr:g} mV", dict(rm_scale=rm, v_rest=vr))
out("\n== Step 3: AN08B098 (AN_GNG_187) feedback ==")
W3 = step3_W()
run(W3, "Step 3 W, default DNp01")
(OUTPUT_DIR / "calibration_tests.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
