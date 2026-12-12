"""fruit-fly-brain fitted parameters on the FlyWire spiking LIF (diagnostic; W on disk and topology unchanged).

Source: AbijahKaj/fruit-fly-brain on Hugging Face (CC BY 4.0; copied to data/fruit_fly_brain/):
fitted-params.json, per-type tau / bias / restV (93 types) and per-type-pair strength (1,545 pairs),
fitted for a graded rate model on MaleCNS per-cell wiring (stages: direction selectivity, looming, HS).
Applied with LIFBrain.apply_fitted_params (see its docstring for the mapping).
Variants (default model = research preset; no current into T4/T5 or any readout; no slow synapses,
the fitted model has none):
  reference (raw W) | A fitted weights | B weights + tau | C weights + tau + bias (7 mV per unit bias,
  so bias -1 sits at the default rest, 0 at threshold) | C' same with 3.5 mV per unit.
Bar: dark bar swept along the T4a axis both ways (0.1 deg/ms, 1200 ms, seed 1000).
Test 2: baseline / loom / recede / bar (scripts/test_lc_drive.stim), 5 runs.
Writes outputs/fitted_params.txt.
"""
import gc
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import DATA_DIR, OUTPUT_DIR
from flysim.looming_brain import ColumnModel, LoomingBrain, bar
from scripts.test_lc_drive import CONDS, T, stim

PARAMS = DATA_DIR / "fruit_fly_brain" / "fitted-params.json"
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
tt = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
TY = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(cls.root_id).fillna("").to_numpy(dtype=str)
TYPES = ["R1-6", "L1", "L2", "Mi1", "Tm3", "Mi4", "Mi9", "Tm1", "Tm2", "Tm9", "CT1", "T4a", "T4b", "T5a", "T5b",
         "LPC1", "LPLC2", "LC4", "DNp01"]
BRIGHT = lambda xy, s: np.ones(len(xy), np.float32)


def run(lb, b, at, D, seed, idx):
    lb.reset()
    g = torch.Generator(device=b.dev).manual_seed(seed)
    b.v += torch.rand(b.N, generator=g, device=b.dev) * (b.p.thr - b.p.v_rest)
    for _ in range(100):
        lb.step(BRIGHT)
    acc = torch.zeros(b.N, device=b.dev)
    for t in range(D):
        acc += lb.step(at(t))
    assert torch.isfinite(b.v).all(), "numerical explosion"
    return {k: float(acc[i].sum()) for k, i in idx.items()}


VARIANTS = [("reference: raw W", None), ("A: fitted weights", dict(taus=False)), ("B: fitted weights + tau", dict()),
            ("C: weights + tau + bias, 7 mV per unit", dict(bias_mv=7.0)),
            ("C': weights + tau + bias, 3.5 mV per unit", dict(bias_mv=3.5))]
for name, kw in VARIANTS:
    b = LIFBrain(); cm = ColumnModel(b)
    if kw is not None:
        st = b.apply_fitted_params(PARAMS, **kw)
        if name.startswith("A"):
            out(f"fitted-params.json: {st['pairs']} FlyWire type pairs mapped (median strength {st['median_strength']:.4f}); "
                f"{st['edges']} W edges ({st['synapses']:.0f} synapses) re-weighted, {st['sign_flips']} change sign; "
                f"{st['types']} types, {st['neurons']} FlyWire neurons get tau (and bias in C)")
    lb = LoomingBrain(b, cm, reichardt=False)
    idx = {k: torch.as_tensor(np.where(TY == k)[0], device=b.dev) for k in TYPES}
    pd_a = cm.ds_pd[TY[cm.ds_idx] == "T4a"].mean(0); pd_a /= np.linalg.norm(pd_a)
    sw = {sg: run(lb, b, (lambda sg: lambda t: bar(sg * (-60 + 0.1 * t), axis=pd_a))(sg), 1200, 1000, idx) for sg in (1, -1)}
    hz = lambda k, r: 1000 * r[k] / 1200 / len(idx[k])
    dsi = lambda k, sg: (sw[1][k] - sw[-1][k]) * sg / max(sw[1][k] + sw[-1][k], 1e-9)
    out(f"\n== {name} ==")
    out("  bar +a, Hz per neuron: " + ", ".join(f"{k} {hz(k, sw[1]):.1f}" for k in TYPES))
    out("  direction index: " + ", ".join(f"{k} {dsi(k, sg):+.2f}" for k, sg in (("T4a", 1), ("T4b", -1), ("T5a", 1), ("T5b", -1))))
    res = {c: [run(lb, b, stim(c, cm), T, sd, idx) for sd in range(1000, 1005)] for c in CONDS}
    for k in ("LPC1", "LPLC2", "LC4", "DNp01"):
        n_ = {c: np.array([r[k] for r in res[c]]) for c in CONDS}
        other = np.concatenate([n_[c] for c in CONDS if c != "loom"])
        out(f"  {k:5s} Hz " + ", ".join(f"{c} {1000 * n_[c].mean() / T / len(idx[k]):.2f}" for c in CONDS)
            + f"; loom/recede {(n_['loom'].sum() + 1) / (n_['recede'].sum() + 1):.2f}; "
            f"every loom run above every other run: {'yes' if n_['loom'].min() > other.max() else 'no'}")
    del lb, b, cm; gc.collect(); torch.cuda.empty_cache()
(OUTPUT_DIR / "fitted_params.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
