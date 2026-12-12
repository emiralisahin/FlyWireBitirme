"""Sweep the tonic photoreceptor drive (LIFParams.base_current) on the fully
conductance-based brain. W is unchanged. Writes outputs/drive_sweep_results.txt.

A constant input I settles at v_rest + tau * I, so photoreceptors fire tonically
whenever base_current > (thr - v_rest) / tau = 0.35. 0.3 and 0.0 are added to see
the regime below that point.
"""
import gc
import sys
from dataclasses import replace

import numpy as np
import torch

from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, WARMUP_STEPS, LIFParams
from flysim.looming_brain import ColumnModel, LoomingBrain
from flysim.retinotopy import Retinotopy
from scripts.looming_brain_diagnostic import protocol

DRIVES = [float(x) for x in sys.argv[1:]] or [2.0, 1.5, 1.0, 0.5, 0.3, 0.0]
BEARINGS = [60.0, 20.0, -20.0, -60.0, None]
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
cm = None


def photo(brain, retino, bearing):
    p = brain.p
    if bearing is None:
        I = torch.zeros(brain.N, device=brain.dev)
        I[brain.inL] = p.base_current
        I[brain.inR] = p.base_current
    else:
        I = retino.current(np.radians(bearing))
    brain.reset()
    for _ in range(WARMUP_STEPS):
        brain.step(I)
    r = torch.zeros(brain.N, device=brain.dev)
    tot = 0.0
    for _ in range(p.snapshot_steps):
        s = brain.step(I); r += s; tot += float(s.sum())
    return (1000 * r / p.snapshot_steps).cpu().numpy(), tot / p.snapshot_steps


out("Fully conductance-based brain (E_exc 0, E_inh -70 mV), only base_current varies.")
for drive in DRIVES:
    brain = LIFBrain(replace(LIFParams(), base_current=drive), conductance_idx=np.arange(139255))
    if cm is None:
        cm = ColumnModel(brain)
    ix = lambda g, side: [k for k in np.where(cm.type_of == g)[0] if cm.side_of[k] == side]
    retino = Retinotopy(brain)
    out(f"\n== base_current {drive} ==")
    out("  stimulus     DNa01 L  DNa01 R  DNa02 L  DNa02 R   spikes/step")
    for b in BEARINGS:
        r, sps = photo(brain, retino, b)
        cells = [r[ix(g, s)].mean() for g in ("DNa01", "DNa02") for s in ("left", "right")]
        lab = "no light" if b is None else f"{b:+.0f} deg"
        out(f"  {lab:10s}" + "".join(f"{c:9.1f}" for c in cells) + f"   {sps:9.0f}")
    lb = LoomingBrain(brain, cm, reichardt=True, ds_gain=2000.0)
    res = protocol(lb, cm)
    out("  looming:      " + "  ".join(f"{c} {res[c][0]['DNp01']:.1f}" for c in res)
        + "   (DNp01 Hz)")
    out("                " + "  ".join(f"{c} {res[c][0]['LPLC2']:.1f}" for c in res)
        + "   (LPLC2 Hz)")
    out("  DNp01 per 100 ms loom:   " + " ".join(f"{x:5.1f}" for x in res["loom"][2]))
    out("  DNp01 per 100 ms recede: " + " ".join(f"{x:5.1f}" for x in res["recede"][2]))
    del lb, retino, brain
    gc.collect(); torch.cuda.empty_cache()

(OUTPUT_DIR / "drive_sweep_results.txt").write_text("\n".join(lines), encoding="utf-8")
