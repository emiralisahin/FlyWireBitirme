"""Whole-network sweep for loom-selective neurons (default model = research preset, warm-up 0).
W unchanged, no injected current: the only input is the photoreceptor drive of the stimulus.

Conditions as scripts/test_lc_drive.py (baseline, loom, recede, bar; 100 ms warm-up on the first
frame, 500 ms), stock and with Reichardt T4/T5 input (ds_gain 60, the looming_brain default).
Discovery: 5 runs per condition (seeds 1000-1004). Validation: 5 new runs (seeds 2000-2004),
scored only for the neurons / types picked on discovery, so chance hits among 139k neurons do not
survive. Ratios use spike counts summed over runs with +1 (so recede 0 is finite).
Single neurons: discovery mean loom >= 5 spikes per run, loom/recede > 1.5 and loom > baseline.
Cell types: summed spikes of all neurons of a FlyWire primary type.
Writes outputs/loom_selective_sweep.txt.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, RESEARCH, WARMUP_STEPS
from flysim.looming_brain import ColumnModel, LoomingBrain
from scripts.test_lc_drive import CONDS, T, stim

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
b = LIFBrain()
cm = ColumnModel(b)
TY = pd.Series(cm.type_of)
KNOWN = ["DNp01", "DNp02", "DNp04", "DNp06", "DNp11", "LPLC2", "LC4", "LC9", "LPLC1"]
KNOWN_PREFIX = ["LC10", "AOTU", "PVLP", "LAL"]
out(f"model: research preset {RESEARCH}, warm-up {WARMUP_STEPS}, N {b.N}\n")


def counts(lb, seeds):
    """{cond: (runs, N) spike counts over the 500 ms window}."""
    res = {}
    for c in CONDS:
        rows = []
        for sd in seeds:
            lb.reset()
            g = torch.Generator(device=b.dev).manual_seed(sd)
            b.v += torch.rand(b.N, generator=g, device=b.dev) * (b.p.thr - b.p.v_rest)
            st = stim(c, cm)
            for _ in range(100):
                lb.step(st(0))
            acc = torch.zeros(b.N, device=b.dev)
            for t in range(T):
                acc += lb.step(st(t))
            rows.append(acc.cpu().numpy())
        res[c] = np.array(rows)
    return res


def ratios(C, idx_groups):
    """Per group (list of neuron index arrays): summed counts per condition and ratios."""
    tot = {c: np.array([C[c][:, g].sum() for g in idx_groups]) for c in CONDS}
    lr = (tot["loom"] + 1) / (tot["recede"] + 1)
    lb_ = (tot["loom"] + 1) / (tot["baseline"] + 1)
    lbar = (tot["loom"] + 1) / (tot["bar"] + 1)
    return tot, lr, lb_, lbar


def sep(C, g):
    """Does a threshold on the summed count separate every loom run from every other run?"""
    loom = C["loom"][:, g].sum(1)
    other = np.concatenate([C[c][:, g].sum(1) for c in ("baseline", "recede", "bar")])
    return loom.min() > other.max(), loom, other


best_overall = None
for reich in (False, True):
    tag = "Reichardt T4/T5 (ds_gain 60)" if reich else "stock"
    lb = LoomingBrain(b, cm, reichardt=reich)
    D = counts(lb, range(1000, 1005))
    V = counts(lb, range(2000, 2005))
    R = len(range(1000, 1005))
    out(f"==================== {tag} ====================")
    active = (D["loom"].sum(0) >= 5 * R)
    single = np.where(active)[0]
    tot, lr, lbs, lbar = ratios(D, [np.array([i]) for i in single])
    passd = (lr > 1.5) & (tot["loom"] > tot["baseline"])
    out(f"Step 1-2 single neurons: {active.sum()} with >= 5 loom spikes per run; "
        f"{passd.sum()} pass loom/recede > 1.5 and loom > baseline on discovery")
    cand = single[passd]
    order = np.argsort(-lr[passd])
    Vt, vlr, vlb, vbar = ratios(V, [np.array([i]) for i in cand])
    rep = (vlr > 1.5) & (Vt["loom"] > Vt["baseline"])
    out(f"  replicated on the 5 validation runs: {rep.sum()} of {len(cand)}")
    out(f"  top 20 by discovery loom/recede (validation in brackets):")
    out(f"  {'idx':>7s} {'type':14s} {'side':6s} {'loom Hz':>8s} {'L/rec':>6s} {'L/base':>7s} {'L/bar':>6s} | {'val L/rec':>9s} {'val L/base':>10s} {'val loom Hz':>11s}")
    k = np.where(passd)[0]
    for o in order[:20]:
        i = cand[o]
        hz = 1000 * tot["loom"][k[o]] / R / T
        out(f"  {i:7d} {TY[i] or '?':14s} {cm.side_of[i]:6s} {hz:8.1f} {lr[k[o]]:6.2f} {lbs[k[o]]:7.2f} {lbar[k[o]]:6.2f} | "
            f"{vlr[o]:9.2f} {vlb[o]:10.2f} {1000 * Vt['loom'][o] / R / T:11.1f}")
    in_top = set(TY[cand[order[:20]]])
    out(f"  known looming types among the discovery passers: "
        + ", ".join(sorted({t for t in TY[cand] if t in KNOWN or any(t.startswith(p) for p in KNOWN_PREFIX)})) or "none")

    # ---- Step 3: cell-type populations
    types = TY[TY != ""].unique()
    groups = [np.where(TY.values == t)[0] for t in types]
    dt, dlr, dlb, dbar = ratios(D, groups)
    vt, tlr, tlb, tbar = ratios(V, groups)
    act = dt["loom"] >= 5 * R
    out(f"\nStep 3 cell types: {act.sum()} of {len(types)} types with >= 5 loom spikes per run")
    out(f"  {'type':14s} {'n':>4s} {'loom Hz/neuron':>14s} {'L/rec':>6s} {'L/base':>7s} {'L/bar':>6s} | {'val L/rec':>9s} {'val L/base':>10s}")
    show = [i for i, t in enumerate(types) if t in KNOWN or any(t.startswith(p) for p in KNOWN_PREFIX)]
    rank = [i for i in np.argsort(-dlr) if act[i] and dt["loom"][i] > dt["baseline"][i]][:15]
    for title, sel in (("known looming types", sorted(show, key=lambda i: -dlr[i])), ("top 15 types by discovery loom/recede", rank)):
        out(f"  -- {title}")
        for i in sel:
            if title.startswith("known") and not (types[i] in KNOWN or (dt['loom'][i] >= R)):
                continue                                       # skip silent prefix-matched types
            n = len(groups[i])
            out(f"  {types[i]:14s} {n:4d} {1000 * dt['loom'][i] / R / T / n:14.2f} {dlr[i]:6.2f} {dlb[i]:7.2f} {dbar[i]:6.2f} | "
                f"{tlr[i]:9.2f} {tlb[i]:10.2f}")
    # ---- Step 4 candidate: best validated (single or type), scored on validation runs
    cands = [(min(vlr[o], vlb[o], vbar[o]), f"neuron {cand[o]} ({TY[cand[o]]})", np.array([cand[o]])) for o in range(len(cand))]
    cands += [(min(tlr[i], tlb[i], tbar[i]), f"type {types[i]} (n={len(groups[i])})", groups[i])
              for i in range(len(types)) if act[i]]
    sc, name, g = max(cands, key=lambda x: x[0])
    ok, loom, other = sep(V, g)
    out(f"\nStep 4 best validated candidate ({tag}): {name}, min(loom/recede, loom/base, loom/bar) on validation = {sc:.2f}")
    out(f"  validation spike counts per run: loom {loom.astype(int).tolist()}, "
        + ", ".join(f"{c} {V[c][:, g].sum(1).astype(int).tolist()}" for c in ("baseline", "recede", "bar")))
    out(f"  threshold separates every loom run from every other run: {'yes' if ok else 'no'}\n")
    if best_overall is None or sc > best_overall[0]:
        best_overall = (sc, f"{name} [{tag}]", ok)

out(f"Overall best: {best_overall[1]}, score {best_overall[0]:.2f}, perfectly separable: {best_overall[2]}")
(OUTPUT_DIR / "loom_selective_sweep.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
