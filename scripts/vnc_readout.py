"""VNC readout diagnostic (PROJECT_STATE 16.41). Does VNC activity in the graded MaleCNS model carry stimulus-family
information (phototaxis / loom / neither) beyond the descending neurons? Readout only: W unchanged (in-memory DNp01
scales of the current default, inh x0.15 / LPLC2+LC4 x8), no escape logic.

Model: GradedLoom (whole MaleCNS CNS, layered optic lobe, item 25), batched: 11 conditions x 3 runs in one batch.
Timeline per run: 600 ms adapted to the condition's first frame (GradedLoom warm-up; grey for the lights, which
switch on at t = 0; the disc's first frame for discs, as item 31), 200 ms of that frame recorded and discarded, then
500 ms stimulus (t = 0 at onset). Runs differ only by independent luminance noise (sd 0.02 per column per 5 ms step,
seed = run); the model itself is deterministic. Stimuli (graded model frame, az + = right):
  phototaxis: bright 20 deg disc at bearing +60 / +20 / -20 / -60 (switched on at t = 0)
  loom:       dark disc 3 -> 60 deg half-angle over 500 ms at az +45 / -45 / 0 (item 25 / 31 disc)
  neither:    grey; static 30 deg disc at +45; receding 60 -> 3 deg at +45; 12 deg disc translating -60 -> +60
              (a first run adapted everything to grey: the static and receding discs then appear abruptly at t = 0
              and DNp01 fires on them like on a loom; outputs/vnc_readout/check_condition_vs_run.txt)
Populations (classification.csv.gz super_class): vnc_motor, vnc_intrinsic, ascending, descending (DN, reference).
Writes outputs/vnc_readout/rates_<condition>.npz (per population: runs x steps x neurons, float16, 5 ms steps from
-200 ms) and outputs/vnc_readout/report.txt."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from flysim.dual_brain import GradedLoom

OUT = ROOT / "outputs/vnc_readout"; OUT.mkdir(parents=True, exist_ok=True)
DT, PRE, STIM, RUNS, SD = 5, 40, 100, 3, 0.02
rad = np.linspace(3, 60, STIM)
COND = {  # name -> (family, function of step k in 0..STIM-1 -> (light_bearing, disc))
    "light +60": ("phototaxis", lambda k: (60, None)), "light +20": ("phototaxis", lambda k: (20, None)),
    "light -20": ("phototaxis", lambda k: (-20, None)), "light -60": ("phototaxis", lambda k: (-60, None)),
    "loom +45": ("loom", lambda k: (None, (45, 0, rad[k]))), "loom -45": ("loom", lambda k: (None, (-45, 0, rad[k]))),
    "loom 0": ("loom", lambda k: (None, (0, 0, rad[k]))),
    "grey": ("neither", lambda k: (None, None)), "static 30 +45": ("neither", lambda k: (None, (45, 0, 30))),
    "recede +45": ("neither", lambda k: (None, (45, 0, rad[::-1][k]))),
    "translating": ("neither", lambda k: (None, (-60 + 120 * k / STIM, 0, 12))),
}
FAM = ["phototaxis", "loom", "neither"]
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))

gl = GradedLoom(warm_steps=120, inh_scale=0.15, lc_scale=8.0); g = gl.g
cls = pd.read_csv(ROOT / "data_malecns/classification.csv.gz"); sc = cls.super_class.astype(str).to_numpy()
POP = {"vnc_motor": np.where(sc == "vnc_motor")[0], "vnc_intrinsic": np.where(sc == "vnc_intrinsic")[0],
       "ascending": np.where(sc == "ascending")[0], "DN": np.where(sc == "descending")[0]}
DNP01 = np.isin(POP["DN"], gl.dnp01["L"].cpu().numpy()) | np.isin(POP["DN"], gl.dnp01["R"].cpu().numpy())   # within DN
assert len(cls) == g.N
names = list(COND); B = len(names) * RUNS
grey = gl.luminance(None, None)
lum_at = lambda k: torch.stack([gl.luminance(*COND[n][1](k)) for n in names for _ in range(RUNS)], 1)   # (C, B)
gens = [torch.Generator(device=g.dev).manual_seed(r) for r in range(RUNS)]
noise = lambda: torch.stack([torch.randn(len(gl.az), generator=gens[r], device=g.dev) * SD
                             for _ in names for r in range(RUNS)], 1)
rec = {p: np.zeros((B, PRE + STIM, len(ix)), np.float16) for p, ix in POP.items()}
idx = {p: torch.as_tensor(ix, device=g.dev) for p, ix in POP.items()}
with torch.no_grad():
    g.reset(B)
    first = torch.stack([grey if COND[n][0] == "phototaxis" else gl.luminance(*COND[n][1](0)) for n in names for _ in range(RUNS)], 1)
    for _ in range(gl.warm_steps):
        g.step(g.ext(first))
    for s in range(PRE + STIM):
        lum = first if s < PRE else lum_at(s - PRE)
        r = g.step(g.ext((lum + noise()).clamp(0, 1)))
        for p in POP:
            rec[p][:, s] = r[idx[p]].T.cpu().numpy().astype(np.float16)
for i, n in enumerate(names):
    np.savez_compressed(OUT / f"rates_{n.replace(' ', '_')}.npz", **{p: rec[p][i * RUNS:(i + 1) * RUNS] for p in POP})

fam = np.array([COND[n][0] for n in names for _ in range(RUNS)]); cond = np.repeat(np.arange(len(names)), RUNS)
stim = {p: rec[p][:, PRE:].astype(np.float32) for p in POP}          # (B, STIM, n), t = 0 .. 495 ms
out(f"VNC readout (scripts/vnc_readout.py). Batch {B} = {len(names)} conditions x {RUNS} runs; steps {DT} ms; "
    f"luminance noise sd {SD}; DNp01 scales inh 0.15 / LPLC2+LC4 x8 (current default).")
out("\n1. Populations: size, active (rate > 0.01 in any run / step of the 500 ms), mean rate per family (500 ms)")
for p, x in stim.items():
    act = (x > 0.01).any((0, 1)); sat = (x > 0.99 * g.r_max).all((0, 1))
    fm = "  ".join(f"{f} {x[fam == f].mean():.4f}" for f in FAM)
    out(f"  {p:14s} n {x.shape[2]:6d}  active {act.sum():6d}  saturated {sat.sum():4d}  mean rate: {fm}")

out("\n2. Time course: population mean rate per 50 ms bin, per condition (run mean)")
bins = lambda x: x.reshape(x.shape[0], STIM // 10, 10, -1).mean(2)   # (B, 10, n)
for p, x in stim.items():
    out(f"  {p}")
    for i, n in enumerate(names):
        out(f"    {n:14s} " + " ".join(f"{v:.4f}" for v in bins(x)[cond == i].mean((0, 2))))

out("\n3. PCA of the population vector over time (condition-mean 5 ms vectors, active neurons): components for 80% variance")
for p, x in stim.items():
    act = (x > 0.01).any((0, 1))
    if act.sum() < 2:
        out(f"  {p}: fewer than 2 active neurons, skipped"); continue
    m = np.concatenate([x[cond == i][:, :, act].mean(0) for i in range(len(names))])
    v = np.cumsum(PCA().fit(m).explained_variance_ratio_)
    out(f"  {p:14s} {int(np.searchsorted(v, 0.8) + 1)} components (of {act.sum()} active neurons)")

out("\n4. Family separation per 50 ms bin: between-family centroid distance / mean within-family run spread "
    "(min over family pairs; > 2 = separable); first separable bin = latency")
for p, x in stim.items():
    xb = bins(x); row = []
    for b in range(xb.shape[1]):
        v = xb[:, b]; c = {f: v[fam == f].mean(0) for f in FAM}
        spread = np.mean([np.linalg.norm(v[k] - c[fam[k]]) for k in range(B)]) + 1e-9
        row.append(min(np.linalg.norm(c[a] - c[b2]) for a in FAM for b2 in FAM if a < b2) / spread)
    first = next((b * 50 for b, s in enumerate(row) if s > 2), None)
    out(f"  {p:14s} " + " ".join(f"{s:5.2f}" for s in row) + f"   latency: {'-' if first is None else f'{first}-{first + 50} ms'}")


def decode(X, label, l1=True):
    """Leave-one-condition-out (each condition's 3 runs held out once; train on the other 10): accuracy, confusion.
    l1: sparse (L1, C 1) logistic regression, which can pick out a few informative neurons from thousands; else L2."""
    pred = np.empty(B, dtype=object)
    for i in range(len(names)):
        te = cond == i
        lr = LogisticRegression(l1_ratio=1.0, solver="saga", C=1.0, max_iter=5000) if l1 else LogisticRegression(C=1.0, max_iter=5000)
        clf = make_pipeline(StandardScaler(), lr).fit(X[~te], fam[~te])
        pred[te] = clf.predict(X[te])
    return (pred == fam).mean(), confusion_matrix(fam, pred, labels=FAM)


feat = lambda p, a, b: stim["DN"][:, a // DT:b // DT][:, :, DNP01].mean(1) if p == "DNp01" else stim[p][:, a // DT:b // DT].mean(1)
SETS = {"DNp01 only (positive control)": ["DNp01"], "VNC (motor + intrinsic + ascending)": ["vnc_motor", "vnc_intrinsic", "ascending"], "DN": ["DN"],
        "VNC + DN": ["vnc_motor", "vnc_intrinsic", "ascending", "DN"],
        "vnc_motor": ["vnc_motor"], "vnc_intrinsic": ["vnc_intrinsic"], "ascending": ["ascending"]}
X_of = lambda s, a, b: np.concatenate([feat(p, a, b) for p in SETS[s]], 1)
out("\n5. Logistic regression on 200 ms windows (mean rate per neuron), leave-one-condition-out over 11 conditions "
    "(33 test samples; chance 4/11 = 0.36 when always predicting the largest family; L1 = sparse, L2 = dense). Rows / columns: " + ", ".join(FAM))
for a, b in ((0, 200), (150, 350), (300, 500)):
    out(f"  window {a}-{b} ms")
    for s in SETS:
        acc, cm = decode(X_of(s, a, b), fam); acc2, _ = decode(X_of(s, a, b), fam, l1=False)
        out(f"    {s:36s} L1 accuracy {acc:.2f}  confusion {cm.tolist()}   (L2 accuracy {acc2:.2f})")

out("\n6. Timing: windows from onset to 50 / 100 / 150 / 200 ms (same decoder); first window with accuracy >= 0.8")
for s in SETS:
    accs = [decode(X_of(s, 0, t), fam)[0] for t in (50, 100, 150, 200)]
    first = next((t for t, acc in zip((50, 100, 150, 200), accs) if acc >= 0.8), None)
    out(f"  {s:36s} " + "  ".join(f"0-{t}: {acc:.2f}" for t, acc in zip((50, 100, 150, 200), accs))
        + f"   >= 0.8 at: {'-' if first is None else f'{first} ms'}")
(OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
