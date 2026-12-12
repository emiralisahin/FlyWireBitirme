"""flyvis task-optimised optic-lobe parameters on the FlyWire LIF (diagnostic; W on disk unchanged).

Source: flyvis (Lappalainen et al. 2024, MIT), pretrained ensemble flow/0000, model 000
(data/flyvis/flow_0000_000_best_chkpt, connectome data/flyvis/fib25-fib19_v2.2.json, sha256 of the
release zip checked against the official downloader). Its parameters: one trained synaptic strength per
(source type, target type) pair (604 pairs; edge 117, Lawf1 -> Lawf1, has no edges on the flyvis grid),
literature signs per pair, and one trained membrane time constant per cell type (65 types).

Mapping onto FlyWire (topology unchanged: only existing W edges change value):
  types R1..R6 -> R1-6, Am -> Am1, CT1(Lo1)/CT1(M10) -> CT1, TmY9 -> TmY9q/TmY9q__perp, others by name;
  Mi3, Mi11, Mi12, Tm5Y, Tm28, Tm30, TmY13, TmY18 have no FlyWire match and are skipped.
  For every FlyWire edge between two mapped types whose pair exists in flyvis:
  w = flyvis sign x |FlyWire synapse count| x strength / median(strength over mapped pairs)
  (several flyvis pairs on one FlyWire pair, e.g. R1..R6 -> L1: mean strength). Other edges unchanged.
  Time constants: every neuron of a mapped type gets the flyvis value (LIFBrain.set_tau).
flyvis neurons are graded (non-spiking); the LIF spikes. The flyvis per-type resting potentials
(biases) are not transferred. Default model (research preset); no current into T4/T5 or any readout.
Variants: reference (raw W), A weights, B weights + time constants, each with slow Mi9 -> T4, Tm9 -> T5
synapses (tau 30 ms), plus B without slow synapses (flyvis has none).
Bar: dark bar swept along the T4a axis both ways (0.1 deg/ms, 1200 ms, seed 1000).
Test 2: baseline / loom / recede / bar (scripts/test_lc_drive.stim), 5 runs.
Writes outputs/flyvis_weights.txt.
"""
import gc
import json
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
FV = DATA_DIR / "flyvis"
spec = json.loads((FV / "fib25-fib19_v2.2.json").read_text())
ck = torch.load(FV / "flow_0000_000_best_chkpt", map_location="cpu", weights_only=True)["network"]
pairs = [(e["src"], e["tar"]) for k, e in enumerate(spec["edges"]) if k != 117]
assert len(pairs) == len(ck["edges_syn_strength"]) == 604
assert all(ck["edges_sign"][i].item() == e["alpha"] for i, e in enumerate(e for k, e in enumerate(spec["edges"]) if k != 117))
strength = ck["edges_syn_strength"].numpy(); sign = ck["edges_sign"].numpy()
tau_fv = dict(zip([n["name"] for n in spec["nodes"]], 1000 * ck["nodes_time_const"].numpy()))   # s -> ms

_load = sp.load_npz
W0 = _load(DATA_DIR / "W.npz").tocsr()
cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
tt = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
TY = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(cls.root_id).fillna("").to_numpy(dtype=str)
fw_types = set(TY)


def fw_of(t):
    m = {"Am": ["Am1"], "CT1(Lo1)": ["CT1"], "CT1(M10)": ["CT1"], "TmY9": ["TmY9q", "TmY9q__perp"]}
    if t in m:
        return m[t]
    if t in {f"R{i}" for i in range(1, 7)}:
        return ["R1-6"]
    return [t] if t in fw_types else []


agg = {}
for (a, b), s_, g in zip(pairs, strength, sign):
    for fa in fw_of(a):
        for fb in fw_of(b):
            agg.setdefault((fa, fb), []).append((s_, g))
med = float(np.median([s_ for v in agg.values() for s_, _ in v]))
pair_w = {k: (np.mean([s_ for s_, _ in v]) / med, np.sign(np.sum([g for _, g in v])) or v[0][1]) for k, v in agg.items()}
type_id = {t: i for i, t in enumerate(sorted(fw_types))}
tid = np.array([type_id[t] for t in TY])
lut_s = np.full((len(type_id), len(type_id)), np.nan, np.float32); lut_g = np.zeros_like(lut_s)
for (a, b), (sc, g) in pair_w.items():
    lut_s[type_id[a], type_id[b]] = sc; lut_g[type_id[a], type_id[b]] = g
Wc = W0.tocoo()
sc_e, g_e = lut_s[tid[Wc.row], tid[Wc.col]], lut_g[tid[Wc.row], tid[Wc.col]]
hit = ~np.isnan(sc_e)
d = Wc.data.astype(np.float32).copy()
flips = int((np.sign(d[hit]) != g_e[hit]).sum())
d[hit] = g_e[hit] * np.abs(d[hit]) * sc_e[hit]
W_fv = sp.csr_matrix((d, (Wc.row, Wc.col)), shape=W0.shape)
out(f"flyvis model flow/0000/000: {len(pair_w)} FlyWire type pairs mapped from {len(pairs)} flyvis pairs; "
    f"median strength {med:.4f}; {int(hit.sum())} W edges ({np.abs(Wc.data[hit]).sum():.0f} synapses) re-weighted, "
    f"{flips} of them change sign (flyvis literature sign vs FlyWire NT prediction); "
    f"{int((d[hit] == 0).sum())} set to 0 by a zero trained strength")
for a, b in (("R1-6", "L1"), ("R1-6", "L2"), ("L1", "Mi1"), ("Mi1", "T4a"), ("Tm3", "T4a"), ("Mi9", "T4a"), ("Mi4", "T4a"),
             ("CT1", "T4a"), ("Tm1", "T5a"), ("Tm9", "T5a"), ("CT1", "T5a"), ("Tm2", "T5a")):
    if (a, b) in pair_w:
        sc, g = pair_w[(a, b)]; raw = W0[np.where(TY == a)[0]][:, np.where(TY == b)[0]].sum()
        out(f"  {a:5s} -> {b:4s}: FlyWire {raw:+9.0f} synapses -> flyvis sign {g:+.0f} x scale {sc:6.2f}")
mapped_tau = {fw: tau_fv[t] for t in tau_fv for fw in fw_of(t)}
out("  flyvis time constants (ms): " + ", ".join(f"{k} {mapped_tau[k]:.0f}" for k in
                                                ("R1-6", "L1", "L2", "Mi1", "Tm3", "Mi4", "Mi9", "Tm1", "Tm2", "Tm4", "Tm9", "CT1", "T4a", "T5a")))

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


VARIANTS = [("reference: raw W, slow synapses", W0, False, 30.0), ("A: flyvis weights, slow synapses", W_fv, False, 30.0),
            ("B: flyvis weights + time constants, slow synapses", W_fv, True, 30.0),
            ("B without slow synapses", W_fv, True, 0.0)]
for name, W, taus, slow in VARIANTS:
    sp.load_npz = lambda p, *a, **k: W if Path(p).name == "W.npz" else _load(p, *a, **k)
    from flysim.brain import LIFBrain
    from flysim.looming_brain import ColumnModel, LoomingBrain
    b = LIFBrain(); cm = ColumnModel(b)
    if slow:
        b.set_slow_synapses([(np.where(TY == "Mi9")[0], np.where(np.char.startswith(TY, "T4"))[0]),
                             (np.where(TY == "Tm9")[0], np.where(np.char.startswith(TY, "T5"))[0])], slow)
    sp.load_npz = _load
    if taus:
        ix = np.where(np.isin(TY, list(mapped_tau)))[0]
        b.set_tau(ix, [mapped_tau[t] for t in TY[ix]])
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
(OUTPUT_DIR / "flyvis_weights.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
