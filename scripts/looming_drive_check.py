"""Input drive (exc / inh, mV/step) onto LPLC2, LC4 and DNp01 during a loom.

Same method as scripts/dna_diagnostic.py. Reichardt T4/T5 input at ds_gain 2000.
Prints which presynaptic types supply the inhibition. Appends to
outputs/looming_brain_diagnostic.txt.
"""
from collections import Counter
import numpy as np
import scipy.sparse as sp
import torch

from flysim.brain import LIFBrain
from flysim.config import DATA_DIR, OUTPUT_DIR
from flysim.looming_brain import ColumnModel, LoomingBrain, disc
from scripts.looming_brain_diagnostic import T_LOOM, loom_radius

brain = LIFBrain()
cm = ColumnModel(brain)
lb = LoomingBrain(brain, cm, reichardt=True, ds_gain=2000.0)
W = sp.load_npz(DATA_DIR / "W.npz").tocsc()
p = brain.p
lines = ["", "== Input drive during the loom (Reichardt, ds_gain 2000), mV/step =="]
for cond, stim in (("baseline", lambda t: (lambda xy, s: np.ones(len(xy), np.float32))),
                   ("loom", lambda t: disc((0, 0), loom_radius(t)))):
    lb.reset()
    for _ in range(100):
        lb.step(lambda xy, s: np.ones(len(xy), np.float32))
    rate = torch.zeros(brain.N, device=brain.dev)
    vsum = torch.zeros(brain.N, device=brain.dev)
    for t in range(T_LOOM):
        rate += lb.step(stim(t)); vsum += brain.v
    r = (rate / T_LOOM).cpu().numpy(); v = (vsum / T_LOOM).cpu().numpy()
    for g in ("LPLC2", "LC4", "DNp01"):
        ix = np.where(cm.type_of == g)[0]
        sub = W[:, ix]
        exc = p.w_syn * (sub.multiply(sub > 0).T @ r)
        inh = p.w_syn * (sub.multiply(sub < 0).T @ r)
        lines.append(f"  {cond:8s} {g:6s} rate {1000 * r[ix].mean():6.1f} Hz, mean v {v[ix].mean():8.1f} mV, "
                     f"exc {exc.mean():7.2f} inh {inh.mean():7.2f} net {(exc + inh).mean():7.2f} "
                     f"(need +{(p.thr - p.v_rest) / p.tau:.2f}); neurons with net > 0.35: "
                     f"{int(((exc + inh) > 0.35).sum())}/{len(ix)}")
        if cond == "loom":
            c = Counter()
            for j in ix:
                col = W[:, j]
                for k, w in zip(col.indices, col.data):
                    if w < 0:
                        c[cm.type_of[k] or "?"] += p.w_syn * w * r[k]
            lines.append("      top inhibitors (summed mV/step over the group): "
                         + ", ".join(f"{k} {val:.0f}" for k, val in sorted(c.items(), key=lambda x: x[1])[:6]))
print("\n".join(lines))
with open(OUTPUT_DIR / "looming_brain_diagnostic.txt", "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
