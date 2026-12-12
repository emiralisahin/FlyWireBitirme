"""Is the DN -> VNC -> AN loop active, and does it move DNp01 / DNa? Run via scripts/run_alt_w.py.
Prints rates (Hz) for DNa01/02 L/R, DNp01 L/R, VNC block, ANs that receive VNC input,
AN_GNG_187, for phototaxis bearings (+20, -20, none) and stock looming (baseline/loom/recede)."""
import sys
import numpy as np
import scipy.sparse as sp
import torch

import flysim.config as cfg
from flysim.brain import LIFBrain
from flysim.config import WARMUP_STEPS
from flysim.looming_brain import ColumnModel, LoomingBrain, disc
from flysim.retinotopy import Retinotopy

sys.path.insert(0, "scripts")
from looming_brain_diagnostic import loom_radius, T_LOOM  # noqa: E402

brain = LIFBrain()
cm = ColumnModel(brain)
N0 = 139255
W = sp.load_npz(cfg.DATA_DIR / "W.npz").tocsc()
vnc = np.arange(N0, brain.N)
an_rx = np.array([], int)
if brain.N > N0:
    an_rx = np.unique(W[N0:, :N0].tocoo().col)          # brain neurons with VNC input
groups = {}
for t in ("DNa01", "DNa02", "DNp01"):
    for s in ("left", "right"):
        groups[f"{t}_{s[0].upper()}"] = np.where((cm.type_of == t) & (cm.side_of == s))[0]
groups["AN_GNG_187"] = np.where(cm.type_of == "AN_GNG_187")[0]
groups["VNC_rx_brain"] = an_rx
groups["VNC"] = vnc


def rates(counts, n_steps):
    return {g: (1000 * counts[ix].sum() / n_steps / max(len(ix), 1)) if len(ix) else float("nan")
            for g, ix in groups.items()}


def show(label, r):
    print(f"{label:12s} " + " ".join(f"{g}={v:7.2f}" for g, v in r.items()), flush=True)


retino = Retinotopy(brain)
print(f"N={brain.N}  VNC={len(vnc)}  brain neurons receiving VNC input={len(an_rx)}")
for b in (20.0, -20.0, None):
    I = retino.current(np.radians(b)) if b is not None else retino.current(0.0) * 0
    if b is None:  # no light: photoreceptor base current only
        I[torch.as_tensor(np.r_[brain.in_left, brain.in_right], device=brain.dev)] = brain.p.base_current
    brain.reset()
    for _ in range(WARMUP_STEPS):
        brain.step(I)
    c = torch.zeros(brain.N, device=brain.dev)
    n = brain.p.snapshot_steps
    for _ in range(n):
        c += brain.step(I)
    show(f"bearing {b}", rates(c.cpu().numpy(), n))

lb = LoomingBrain(brain, cm, reichardt=False)
stims = {"baseline": lambda t: (lambda xy, s: np.ones(len(xy), np.float32)),
         "loom": lambda t: disc((0, 0), loom_radius(t)),
         "recede": lambda t: disc((0, 0), loom_radius(T_LOOM - 1 - t))}
for name, st in stims.items():
    lb.reset()
    for _ in range(100):
        lb.step(st(0))
    c = np.zeros(brain.N)
    for t in range(T_LOOM):
        c += lb.step(st(t)).cpu().numpy()
    show(name, rates(c, T_LOOM))
