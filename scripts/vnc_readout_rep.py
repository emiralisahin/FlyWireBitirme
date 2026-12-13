"""Re-test of the PROJECT_STATE 16.41 lead: vnc_motor L1 0.91 on loom vs rest at 0-150 ms, before DNp01 fires.

Same model, stimuli, adaptation and noise as scripts/vnc_readout.py (inh x0.15, LPLC2/LC4 x8; first-frame
adaptation 600 ms; 200 ms pre-onset discarded; luminance noise sd 0.02, seed = run), lights dropped:
7 conditions x 5 runs in one batch. Records vnc_motor, DN (DNp01 = its 2 GradedLoom neurons).
Simulation is skipped when all rates_<condition>.npz exist (re-running analyses the saved data only).

Decoders (loom vs rest, standardised mean rate per neuron in the window, L1 liblinear and L2, C 1):
  splits: 5 distinct (loom condition, rest condition) pairs held out, train on the other 5 conditions
          (test 10 samples, balanced, chance 0.50); mean +- sd over the 5 splits.
  per condition: leave-one-condition-out, fraction of the held-out runs classified correctly.
Writes outputs/vnc_readout_rep/rates_<condition>.npz and report.txt."""
import itertools
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/vnc_readout_rep"; OUT.mkdir(parents=True, exist_ok=True)
DT, PRE, STIM, RUNS, SD = 5, 40, 100, 5, 0.02
rad = np.linspace(3, 60, STIM)
COND = {"loom +45": lambda k: (None, (45, 0, rad[k])), "loom -45": lambda k: (None, (-45, 0, rad[k])),
        "loom 0": lambda k: (None, (0, 0, rad[k])), "grey": lambda k: (None, None),
        "static 30 +45": lambda k: (None, (45, 0, 30)), "recede +45": lambda k: (None, (45, 0, rad[::-1][k])),
        "translating": lambda k: (None, (-60 + 120 * k / STIM, 0, 12))}
names = list(COND); B = len(names) * RUNS
path = lambda n: OUT / f"rates_{n.replace(' ', '_')}.npz"

if not all(path(n).exists() for n in names):
    import torch
    from flysim.dual_brain import GradedLoom
    gl = GradedLoom(warm_steps=120, inh_scale=0.15, lc_scale=8.0); g = gl.g
    sc = pd.read_csv(ROOT / "data_malecns/classification.csv.gz").super_class.astype(str).to_numpy()
    assert len(sc) == g.N
    POP = {"vnc_motor": np.where(sc == "vnc_motor")[0], "DN": np.where(sc == "descending")[0]}
    dnp01 = np.isin(POP["DN"], np.concatenate([gl.dnp01[s].cpu().numpy() for s in "LR"]))
    assert dnp01.sum() == 2
    lum_at = lambda k: torch.stack([gl.luminance(*COND[n](k)) for n in names for _ in range(RUNS)], 1)
    gens = [torch.Generator(device=g.dev).manual_seed(r) for r in range(RUNS)]
    noise = lambda: torch.stack([torch.randn(len(gl.az), generator=gens[r], device=g.dev) * SD
                                 for _ in names for r in range(RUNS)], 1)
    rec = {p: np.zeros((B, PRE + STIM, len(ix)), np.float16) for p, ix in POP.items()}
    idx = {p: torch.as_tensor(ix, device=g.dev) for p, ix in POP.items()}
    with torch.no_grad():
        g.reset(B)
        first = lum_at(0)
        for _ in range(gl.warm_steps):
            g.step(g.ext(first))
        for s in range(PRE + STIM):
            lum = first if s < PRE else lum_at(s - PRE)
            r = g.step(g.ext((lum + noise()).clamp(0, 1)))
            for p in POP:
                rec[p][:, s] = r[idx[p]].T.cpu().numpy().astype(np.float16)
    for i, n in enumerate(names):   # written before any analysis
        np.savez_compressed(path(n), dnp01_mask=dnp01, **{p: rec[p][i * RUNS:(i + 1) * RUNS] for p in POP})
        print("saved", path(n).name, flush=True)
    del g, gl

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

data = {n: np.load(path(n)) for n in names}
mask = data[names[0]]["dnp01_mask"]
X_all = {"vnc_motor": np.concatenate([data[n]["vnc_motor"][:, PRE:] for n in names]).astype(np.float32),
         "DN": np.concatenate([data[n]["DN"][:, PRE:] for n in names]).astype(np.float32)}
X_all["DNp01"] = X_all["DN"][:, :, mask]
SETS = ["vnc_motor", "DNp01", "DN"]
runs = data[names[0]]["vnc_motor"].shape[0]
cond = np.repeat(np.arange(len(names)), runs); y = np.repeat([n.startswith("loom") for n in names], runs)
LOOM, REST = [i for i, n in enumerate(names) if n.startswith("loom")], [i for i, n in enumerate(names) if not n.startswith("loom")]
SPLITS = [(LOOM[k % 3], REST[k % 4]) for k in range(5)]   # 5 distinct (loom, rest) pairs; every condition held out at least once
WIN = [(0, 50), (0, 100), (0, 150), (0, 200), (150, 350), (300, 500)]
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
fit = lambda l1: make_pipeline(StandardScaler(), LogisticRegression(penalty="l1", solver="liblinear", C=1.0) if l1
                               else LogisticRegression(C=1.0, max_iter=5000))
feat = lambda s, a, b: X_all[s][:, a // DT:b // DT].mean(1)


def split_acc(X, l1):
    acc = []
    for held in SPLITS:
        te = np.isin(cond, held)
        acc.append((fit(l1).fit(X[~te], y[~te]).predict(X[te]) == y[te]).mean())
    return np.mean(acc), np.std(acc)


def per_cond(X, l1):
    res = {}
    for i in range(len(names)):
        te = cond == i
        res[names[i]] = (fit(l1).fit(X[~te], y[~te]).predict(X[te]) == y[te]).mean()
    return res


out(f"VNC-motor lead re-test (scripts/vnc_readout_rep.py). {len(names)} conditions x {runs} runs = {B} samples; "
    f"inh 0.15 / LPLC2+LC4 x8; noise sd {SD}. Held-out pairs (loom, rest): "
    + ", ".join(f"({names[a]}, {names[b]})" for a, b in SPLITS) + ".")
for sec, body in (("1", "splits"), ("2", "percond")):
    try:
        if body == "splits":
            out("\n1. Loom vs rest, 5 held-out (loom, rest) condition pairs, accuracy mean +- sd (chance 0.50). L1 | L2")
            out(f"  {'set':10s} " + "  ".join(f"{f'{a}-{b}':>23s}" for a, b in WIN))
            for s in SETS:
                cells = []
                for a, b in WIN:
                    (m1, s1), (m2, s2) = split_acc(feat(s, a, b), True), split_acc(feat(s, a, b), False)
                    cells.append(f"{m1:.2f}+-{s1:.2f} | {m2:.2f}+-{s2:.2f}")
                out(f"  {s:10s} " + "  ".join(f"{c:>23s}" for c in cells))
        else:
            out("\n2. Per condition, leave-one-condition-out: fraction of held-out runs classified correctly "
                "(loom conditions: called loom; others: called rest). L1 | L2")
            for a, b in ((0, 150), (150, 350), (300, 500)):
                out(f"  window {a}-{b} ms")
                for s in SETS:
                    r1, r2 = per_cond(feat(s, a, b), True), per_cond(feat(s, a, b), False)
                    out(f"    {s:10s} " + "  ".join(f"{n}: {r1[n]:.1f}|{r2[n]:.1f}" for n in names))
    except Exception:
        out(f"\n[section {sec} crashed]\n" + traceback.format_exc())
(OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
