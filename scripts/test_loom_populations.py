"""Step 4 of the loom-selectivity sweep (outputs/loom_selective_sweep.txt): the best candidates
that are NOT the T4/T5 injection site, re-tested on 5 new runs (seeds 3000-3004). Default model
(research preset), W unchanged, no injected current into any readout. Writes
outputs/loom_population_test.txt."""
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import DATA_DIR, OUTPUT_DIR
from flysim.looming_brain import ColumnModel, LoomingBrain
from scripts.test_lc_drive import CONDS, T, stim as _stim
from scripts.test_lc_drive import disc, loom_radius

# control: full-field dimming with the loom's mean luminance per frame (no edge, no expansion)
def stim(cond, cm):
    if cond != "dim":
        return _stim(cond, cm)
    return lambda t: (lambda xy, s: np.full(len(xy), disc((0, 0), loom_radius(t))(xy, s).mean(), np.float32))

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
b = LIFBrain(); cm = ColumnModel(b)
TY = cm.type_of
CANDS = {False: {"Mi4 #20468": [20468], "l-LNv #6593": [6593], "C3 #33459": [33459]},
         True: {t: list(np.where(TY == t)[0]) for t in ("LPC1", "LPT27", "LPT23", "Tlp1", "LPi09")}}
W = sp.load_npz(DATA_DIR / "W.npz").tocsc()
for reich, cands in CANDS.items():
    CONDS = ["baseline", "loom", "recede", "bar"] + ([] if reich else ["dim"])
    lb = LoomingBrain(b, cm, reichardt=reich)
    out(f"== {'Reichardt T4/T5 input (Python motion detector -> T4/T5)' if reich else 'stock (photoreceptors only)'} ==")
    idx = {k: torch.as_tensor(v, device=b.dev) for k, v in cands.items()}
    C = {k: {c: [] for c in CONDS} for k in cands}
    for c in CONDS:
        for sd in range(3000, 3005):
            lb.reset()
            g = torch.Generator(device=b.dev).manual_seed(sd)
            b.v += torch.rand(b.N, generator=g, device=b.dev) * (b.p.thr - b.p.v_rest)
            st = stim(c, cm)
            for _ in range(100):
                lb.step(st(0))
            acc = torch.zeros(b.N, device=b.dev)
            for t in range(T):
                acc += lb.step(st(t))
            for k, i in idx.items():
                C[k][c].append(float(acc[i].sum()))
    for k, v in cands.items():
        n = len(v); hz = {c: 1000 * np.array(C[k][c]) / T / n for c in CONDS}
        r = lambda a: (sum(C[k]["loom"]) + 1) / (sum(C[k][a]) + 1)
        loom = np.array(C[k]["loom"]); other = np.concatenate([C[k][c] for c in CONDS if c != "loom"])
        out(f"  {k} (n={n}): " + ", ".join(f"{c} {hz[c].mean():.2f}+-{hz[c].std():.2f} Hz" for c in CONDS))
        if not reich:
            out(f"    loom/dim {r('dim'):.1f} (dim = full-field dimming matched to the loom's mean luminance)")
        out(f"    loom/recede {r('recede'):.1f}, loom/baseline {r('baseline'):.1f}, loom/bar {r('bar'):.1f}; "
            f"spikes per run loom {loom.astype(int).tolist()}, max other {int(other.max())}; "
            f"threshold separates all 5 loom runs from all {len(other)} others: {'yes' if loom.min() > other.max() else 'no'}")
        if reich:   # where does the population's input come from?
            inp = np.asarray(np.abs(W[:, v]).sum(1)).ravel()
            tot = {}
            for i in np.nonzero(inp)[0]:
                key = TY[i][:2] if TY[i][:2] in ("T4", "T5") else TY[i] or "?"
                tot[key] = tot.get(key, 0) + inp[i]
            top = sorted(tot.items(), key=lambda x: -x[1])[:4]
            out(f"    input synapses: " + ", ".join(f"{t} {100 * s / inp.sum():.0f}%" for t, s in top))
(OUTPUT_DIR / "loom_population_test.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
