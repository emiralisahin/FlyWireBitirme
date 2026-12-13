"""Binary decoders on the rates saved by scripts/vnc_readout.py (no new simulation).

The 3-family task mixes two questions: DNp01 separates loom from the rest but cannot separate light from
'neither', and leave-one-condition-out then punishes it (anti-learning, 0.00). Here each question is its own
two-class task: loom vs rest (11 conditions) and phototaxis vs loom (7 conditions), leave-one-condition-out,
L1 (liblinear, sparse) and L2 logistic regression on standardised mean rates per window.
Writes outputs/vnc_readout/report_binary.txt.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/vnc_readout"
DT, PRE = 5, 40
FAMILY = {"light +60": "phototaxis", "light +20": "phototaxis", "light -20": "phototaxis", "light -60": "phototaxis",
          "loom +45": "loom", "loom -45": "loom", "loom 0": "loom",
          "grey": "neither", "static 30 +45": "neither", "recede +45": "neither", "translating": "neither"}
POP = ["vnc_motor", "vnc_intrinsic", "ascending", "DN"]
names = list(FAMILY)
data = {n: np.load(OUT / f"rates_{n.replace(' ', '_')}.npz") for n in names}
stim = {p: np.concatenate([data[n][p][:, PRE:].astype(np.float32) for n in names]) for p in POP}   # (33, 100, n)
runs = data[names[0]][POP[0]].shape[0]
cond = np.repeat(np.arange(len(names)), runs); fam = np.repeat([FAMILY[n] for n in names], runs)

# DNp01 within the DN population: same indices as vnc_readout.py (GradedLoom's DNp01 L / R)
import pandas as pd
from flysim.dual_brain import GradedLoom
gl = GradedLoom(warm_steps=1)
cls = pd.read_csv(ROOT / "data_malecns/classification.csv.gz")
dn = np.where(cls.super_class.astype(str).to_numpy() == "descending")[0]
DNP01 = np.isin(dn, np.concatenate([gl.dnp01[k].cpu().numpy() for k in "LR"])); del gl
assert DNP01.sum() == 2, DNP01.sum()

FEAT = {"DNp01 only": lambda: stim["DN"][:, :, DNP01], "DN without DNp01": lambda: stim["DN"][:, :, ~DNP01],
        "DN": lambda: stim["DN"], "VNC (motor+intr+asc)": lambda: np.concatenate([stim[p] for p in POP[:3]], 2),
        "VNC + DN": lambda: np.concatenate([stim[p] for p in POP], 2),
        "vnc_motor": lambda: stim["vnc_motor"], "vnc_intrinsic": lambda: stim["vnc_intrinsic"], "ascending": lambda: stim["ascending"]}
FEAT = {k: f() for k, f in FEAT.items()}
WIN = [(0, 50), (0, 100), (0, 150), (0, 200), (150, 350), (300, 500)]


def decode(X, y, keep, l1):
    """Leave-one-condition-out accuracy over the conditions in keep."""
    hit = []
    for c in np.unique(cond[keep]):
        te = keep & (cond == c); tr = keep & (cond != c)
        lr = LogisticRegression(penalty="l1", solver="liblinear", C=1.0) if l1 else LogisticRegression(C=1.0, max_iter=5000)
        hit += list(make_pipeline(StandardScaler(), lr).fit(X[tr], y[tr]).predict(X[te]) == y[te])
    return np.mean(hit)


TASKS = {"loom vs rest (11 conditions, chance 24/33 = 0.73 by always 'rest')": (np.ones(len(fam), bool), fam == "loom"),
         "phototaxis vs loom (7 conditions, chance 12/21 = 0.57)": (fam != "neither", fam == "loom")}
lines = ["Binary decoders on outputs/vnc_readout/rates_*.npz (scripts/vnc_readout_binary.py). "
         "Leave-one-condition-out; mean rate per neuron in the window (t = 0 at stimulus onset). "
         "Each cell: L1 / L2 accuracy."]
for tname, (keep, y) in TASKS.items():
    lines += ["", tname, f"  {'set':22s} " + "  ".join(f"{a:>3d}-{b:<3d}    " for a, b in WIN)]
    for s, x in FEAT.items():
        cells = []
        for a, b in WIN:
            X = x[:, a // DT:b // DT].mean(1)
            cells.append(f"{decode(X, y, keep, True):.2f}/{decode(X, y, keep, False):.2f}")
        lines.append(f"  {s:22s} " + "  ".join(f"{c:11s}" for c in cells))
        print(lines[-1], flush=True)
(OUT / "report_binary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
