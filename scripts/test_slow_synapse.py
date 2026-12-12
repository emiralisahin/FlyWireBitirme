"""Reichardt delay as a real synapse: the existing W edges Mi9 -> T4 and Tm9 -> T5 are made slow
(LIFBrain.set_slow_synapses, exponential with tau ms, same charge per spike). Default model
(research preset), W unchanged, photoreceptor drive only (LoomingBrain reichardt=False): no Python
motion detector, no current into T4/T5 or any readout.

Direction index: dark bar swept along the mean T4a preferred direction (+a) and back (-a),
0.1 deg/ms from -60 to +60 deg, 1200 ms each (as scripts/looming_brain_diagnostic.py); index per
type = (preferred - null) / (preferred + null), +1 = prefers its connectome-derived direction
(T4a/T5a prefer +a, T4b/T5b prefer -a).
Test 2: baseline, loom, recede, bar (scripts/test_lc_drive.stim), 500 ms after 100 ms of bright
background, 5 runs (seeds 1000-1004). tau 0 = reference without slow synapses.
Writes outputs/slow_synapse_results.txt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR
from flysim.looming_brain import ColumnModel, LoomingBrain, bar
from scripts.test_lc_drive import CONDS, T, stim

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
BRIGHT = lambda xy, s: np.ones(len(xy), np.float32)
TYPES = ["T4a", "T4b", "T5a", "T5b", "T4c", "T4d", "T5c", "T5d", "LPC1", "LPLC2", "LC4"]


def run_one(lb, b, at, D, idx, seed):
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


if "--inputs" in sys.argv:   # why there is no direction selectivity: T4/T5 inputs, reference model
    import scipy.sparse as sp
    from flysim.config import DATA_DIR
    b = LIFBrain(); cm = ColumnModel(b); ty = cm.type_of.astype(str); lb = LoomingBrain(b, cm, reichardt=False)
    K = ["Mi1", "Tm3", "Mi4", "Mi9", "C3", "T4a", "Tm1", "Tm2", "Tm4", "Tm9", "CT1", "T5a"]
    idx = {k: torch.as_tensor(np.where(ty == k)[0], device=b.dev) for k in K}
    pd_a = cm.ds_pd[ty[cm.ds_idx] == "T4a"].mean(0); pd_a /= np.linalg.norm(pd_a)
    base = run_one(lb, b, lambda t: BRIGHT, 1200, idx, 1000)
    bp = run_one(lb, b, lambda t: bar(-60 + 0.1 * t, axis=pd_a), 1200, idx, 1000)
    out("\n== T4/T5 input neurons, no slow synapses (Hz per neuron, 1200 ms): baseline / bar +a ==")
    out("  " + ", ".join(f"{k} {1000 * base[k] / 1200 / len(idx[k]):.1f} / {1000 * bp[k] / 1200 / len(idx[k]):.1f}" for k in K))
    W = sp.load_npz(DATA_DIR / "W.npz").tocsc()
    for post in ("T4a", "T5a"):
        cols = np.where(ty == post)[0]; inp = np.asarray(W[:, cols].sum(1)).ravel(); tot = {}
        for i in np.nonzero(inp)[0]:
            tot[ty[i]] = tot.get(ty[i], 0) + inp[i]
        out(f"  {post} net input synapses per neuron: " + ", ".join(
            f"{k} {v / len(cols):+.1f}" for k, v in sorted(tot.items(), key=lambda x: -abs(x[1]))[:7]))
    with open(OUTPUT_DIR / "slow_synapse_results.txt", "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    sys.exit()

for tau in (0, 30, 50):
    b = LIFBrain(); cm = ColumnModel(b)
    ty = cm.type_of.astype(str)
    idx = {k: torch.as_tensor(np.where(ty == k)[0], device=b.dev) for k in TYPES}
    if tau:
        n, syn = b.set_slow_synapses([(np.where(ty == "Mi9")[0], np.where(np.char.startswith(ty, "T4"))[0]),
                                      (np.where(ty == "Tm9")[0], np.where(np.char.startswith(ty, "T5"))[0])], tau)
        # self-check: a slow edge delivers the same total charge as a fast one
        x, tot = 1.0 / tau, 0.0
        for _ in range(2000):
            tot += x; x *= np.exp(-1.0 / tau)
        assert abs(tot - 1) < 0.02, tot
        out(f"\n== tau {tau} ms: {n} slow edges, {syn:.0f} synapses (Mi9 -> T4, Tm9 -> T5) ==")
    else:
        out("\n== reference: no slow synapses ==")
    lb = LoomingBrain(b, cm, reichardt=False)
    pd_a = cm.ds_pd[ty[cm.ds_idx] == "T4a"].mean(0); pd_a /= np.linalg.norm(pd_a)
    sw = {sg: run_one(lb, b, (lambda sg: lambda t: bar(sg * (-60 + 0.1 * t), axis=pd_a))(sg), 1200, idx, 1000)
          for sg in (+1, -1)}
    dsi = lambda k, sg: (sw[+1][k] - sw[-1][k]) * sg / max(sw[+1][k] + sw[-1][k], 1e-9)
    out("  direction index (+1 = prefers its connectome-derived direction): "
        + ", ".join(f"{k} {dsi(k, sg):+.2f}" for k, sg in (("T4a", 1), ("T4b", -1), ("T5a", 1), ("T5b", -1))))
    out("  bar +a / -a, Hz per neuron: " + ", ".join(
        f"{k} {1000 * sw[1][k] / 1200 / len(idx[k]):.1f}/{1000 * sw[-1][k] / 1200 / len(idx[k]):.1f}"
        for k in ("T4a", "T4b", "T5a", "T5b")))
    res = {c: [run_one(lb, b, stim(c, cm), T, idx, sd) for sd in range(1000, 1005)] for c in CONDS}
    for k in ("LPC1", "LPLC2", "LC4", "T4c", "T5c"):
        n_ = {c: np.array([r[k] for r in res[c]]) for c in CONDS}
        hz = {c: 1000 * n_[c].mean() / T / len(idx[k]) for c in CONDS}
        lr = (n_["loom"].sum() + 1) / (n_["recede"].sum() + 1)
        other = np.concatenate([n_[c] for c in CONDS if c != "loom"])
        out(f"  {k:6s} Hz " + ", ".join(f"{c} {hz[c]:.2f}" for c in CONDS)
            + f"; loom/recede {lr:.2f}; loom spikes/run {n_['loom'].astype(int).tolist()}, max other {int(other.max())}")
    del lb, b; torch.cuda.empty_cache()
(OUTPUT_DIR / "slow_synapse_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
