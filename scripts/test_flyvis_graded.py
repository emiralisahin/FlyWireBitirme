"""Step 1: the flyvis graded optic lobe on its own (flysim/flyvis_graded.py, model flow/0000/000).

Stimuli on the flyvis hex grid (column centres 5 deg apart, flysim.looming_brain hex embedding), luminance
1 background / 0 dark, after the flyvis steady state at 0.5 and 300 ms of the bright background:
  bar: 10 deg dark bar swept -60 -> +60 deg at 0.1 deg/ms along 12 directions (every 30 deg);
  loom / recede / baseline as scripts/test_lc_drive.stim (tan law 3 -> 60 deg in 500 ms);
  ON and OFF full-field steps as a sanity check of the lamina sign.
Direction index per type (central-column cell, peak of relu(v)): (R_pref - R_opposite) / (R_pref + R_opposite),
pref = the direction with the largest peak. Population: mean relu(v) over all cells of a type.
flyvis has no LPC1 / LPLC2 / LC4 (its 65 types stop at T4/T5 and Tm/TmY).
Writes outputs/flyvis_graded.txt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.flyvis_graded import FlyvisGraded
from flysim.looming_brain import bar, disc
from scripts.looming_brain_diagnostic import loom_radius

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
f = FlyvisGraded()
xy = f.col_xy()
DS = ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d"]
SHOW = ["R1", "L1", "L2", "Mi1", "Tm3", "Mi9", "Mi4", "Tm1", "Tm2", "Tm9", "CT1(M10)", "CT1(Lo1)"] + DS
cen = {t: f.central(t) for t in SHOW}
pop = {t: torch.as_tensor(f.of_type(t), device=f.dev) for t in DS}


def present(at, D, pre=300):
    f.reset()
    bright = torch.ones(len(xy), device=f.dev)
    for _ in range(pre):
        f.step(bright)
    peak = {t: 0.0 for t in SHOW}; mean = {t: 0.0 for t in DS}
    for t in range(D):
        lum = torch.as_tensor(at(t)(xy, "left"), device=f.dev)
        v = torch.relu(f.step(lum))
        for k, i in cen.items():
            peak[k] = max(peak[k], float(v[i]))
        for k, i in pop.items():
            mean[k] += float(v[i].mean()) / D
    return peak, mean


out(f"flyvis graded optic lobe: {f.N} neurons, {f.n_edges} synapses, {len(xy)} columns (counts match the checkpoint)")
# sanity: full-field ON / OFF step (lamina L1/L2 should hyperpolarise to light)
for name, lv in (("full-field ON step 0.5 -> 1", 1.0), ("full-field OFF step 0.5 -> 0", 0.0)):
    f.reset(); s0 = f.state.clone()
    for _ in range(50):
        s = f.step(torch.full((len(xy),), lv, device=f.dev))
    out(f"  {name}: change of v at 50 ms, " + ", ".join(f"{t} {float(s[cen[t]] - s0[cen[t]]):+.3f}" for t in ("R1", "L1", "L2", "Mi1", "Tm1")))

dirs = np.radians(np.arange(0, 360, 30))
resp = []
for th in dirs:
    ax = np.array([np.cos(th), np.sin(th)])
    resp.append(present(lambda t, ax=ax: bar(-60 + 0.1 * t, axis=ax), 1200)[0])
out("\n== Step 1a: moving dark bar, 12 directions, central-column peak relu(v) ==")
out("  " + "type".ljust(9) + " ".join(f"{int(np.degrees(d)):>6d}" for d in dirs) + "   pref  DSI")
pd_fv = {}
for t in SHOW:
    r = np.array([x[t] for x in resp]); k = int(np.argmax(r)); o = (k + 6) % 12
    dsi = (r[k] - r[o]) / max(r[k] + r[o], 1e-9)
    if t in DS:
        pd_fv[t] = (int(np.degrees(dirs[k])), dsi)
    out(f"  {t:9s}" + " ".join(f"{x:6.2f}" for x in r) + f"  {int(np.degrees(dirs[k])):4d} {dsi:+.2f}")

out("\n== Step 1b: loom / recede / baseline, population mean relu(v) per type (flyvis has no LPC1, LPLC2, LC4) ==")
from scripts.test_lc_drive import T
ST = {"baseline": lambda t: (lambda p, s: np.ones(len(p), np.float32)),
      "loom": lambda t: disc((0, 0), loom_radius(t)), "recede": lambda t: disc((0, 0), loom_radius(T - 1 - t))}
pm = {c: present(at, T)[1] for c, at in ST.items()}
for t in DS:
    out(f"  {t}: baseline {pm['baseline'][t]:.4f}, loom {pm['loom'][t]:.4f}, recede {pm['recede'][t]:.4f}, "
        f"loom/recede {pm['loom'][t] / max(pm['recede'][t], 1e-9):.2f}")
np.save(OUTPUT_DIR / "flyvis_graded_pd.npy", {t: v[0] for t, v in pd_fv.items()}, allow_pickle=True)
(OUTPUT_DIR / "flyvis_graded.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
