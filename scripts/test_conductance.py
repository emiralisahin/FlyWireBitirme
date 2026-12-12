"""Conductance-based synapses for the two blocked circuits: tests 1-3.

Writes outputs/conductance_results.txt. LIFBrain stays current-based unless
conductance_idx is given, so Demos 1-5 are unchanged.
  Test 1: phototaxis bump at +20 / -20 deg and no light -> DNa01/02, AOTU019
  Test 2: loom / recede / bar (looming_brain protocol, Reichardt T4/T5) -> LC4, LPLC2, DNp01
  Test 3: 500 steps finite and bounded, step time and GPU memory vs current-based
"""
import time
import numpy as np
import torch

from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, WARMUP_STEPS
from flysim.looming_brain import ColumnModel, LoomingBrain, conductance_neurons
from flysim.retinotopy import Retinotopy
from scripts.looming_brain_diagnostic import protocol, table

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))

import sys
FULL = "--all" in sys.argv          # convert every neuron, not only the two circuits
cidx = np.arange(139255) if FULL else conductance_neurons()
base = LIFBrain()
mem0 = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
cond = LIFBrain(conductance_idx=cidx)
mem1 = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
p = cond.p
out(f"Converted neurons: {len(cidx)} of {cond.N} " + ("(whole network)" if FULL else
    "(T4/T5, LC4, LPLC2, DNp01, DNa01/02 and all direct inputs of LC4, LPLC2, DNp01, DNa)"))
out(f"E_exc {cond.e_exc} mV, E_inh {cond.e_inh} mV. Conductance per synapse "
    f"(per ms, units of 1): exc w_syn/(E_exc-v_rest) = {cond.k_exc:.5f}, "
    f"inh w_syn/(v_rest-E_inh) = {cond.k_inh:.5f}.")
out("At v_rest one spike gives exactly the old kick (0.1 mV per synapse); W itself is unchanged.")
out("Integration: exact exponential step for converted neurons, so v stays in [E_inh, E_exc] (+ external input).\n")

cm = ColumnModel(cond)
ix = lambda g: np.where(cm.type_of == g)[0]


def photo_run(brain, bearing):
    """Rates (Hz) and min/mean v over the snapshot window; bearing None = no light."""
    retino = Retinotopy(brain)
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
    vs = torch.zeros(brain.N, device=brain.dev)
    vmin = torch.full((brain.N,), 1e9, device=brain.dev)
    for _ in range(p.snapshot_steps):
        r += brain.step(I); vs += brain.v; vmin = torch.minimum(vmin, brain.v)
    n = p.snapshot_steps
    return (1000 * r / n).cpu().numpy(), (vs / n).cpu().numpy(), vmin.cpu().numpy()


out("== Test 1: phototaxis (+20 = light on the left) ==")
out("  model        stimulus   DNa01 L  DNa01 R  DNa02 L  DNa02 R  AOTU019 L  AOTU019 R   DNa mean v / min v")
for name, brain in (("current", base), ("conductance", cond)):
    for stim in (60.0, 20.0, -20.0, -60.0, None):
        r, v, vmin = photo_run(brain, stim)
        cells = []
        for g in ("DNa01", "DNa02", "AOTU019"):
            for side in ("left", "right"):
                j = [k for k in ix(g) if cm.side_of[k] == side]
                cells.append(r[j].mean())
        d = np.concatenate([ix("DNa01"), ix("DNa02")])
        lab = "no light" if stim is None else f"{stim:+.0f} deg"
        out(f"  {name:12s} {lab:9s}" + "".join(f"{c:9.1f}" for c in cells)
            + f"   {v[d].mean():8.1f} / {vmin[d].min():8.1f}")

out("\n== Test 2: looming (Reichardt T4/T5, ds_gain 2000), rates in Hz ==")
for name, brain in (("current", base), ("conductance", cond)):
    lb = LoomingBrain(brain, cm, reichardt=True, ds_gain=2000.0)
    out(f"-- {name} --")
    table(protocol(lb, cm), out)
    lb.reset()
    vmin = torch.full((brain.N,), 1e9, device=brain.dev)
    from scripts.looming_brain_diagnostic import loom_radius
    from flysim.looming_brain import disc
    for t in range(500):
        lb.step(disc((0, 0), loom_radius(t)))
        vmin = torch.minimum(vmin, brain.v)
    dn = ix("DNp01")
    out(f"  DNp01 min v during loom: {vmin[dn].min().item():.1f} mV; "
        f"LPLC2 min v: {vmin[ix('LPLC2')].min().item():.1f} mV")

out("\n== Test 3: stability and cost ==")
for name, brain in (("current", base), ("conductance", cond)):
    I = Retinotopy(brain).current(np.radians(20))
    brain.reset()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    t0 = time.perf_counter()
    vmin, vmax, nspk = 1e9, -1e9, 0.0
    for _ in range(500):
        s = brain.step(I)
        vmin = min(vmin, brain.v.min().item()); vmax = max(vmax, brain.v.max().item())
        nspk += s.sum().item()
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    dt = (time.perf_counter() - t0) / 500 * 1000
    finite = bool(torch.isfinite(brain.v).all())
    out(f"  {name:12s} 500 steps: finite {finite}, v range [{vmin:.1f}, {vmax:.1f}] mV, "
        f"{dt:.3f} ms/step (incl. per-step .item() syncs), mean spikes/step {nspk / 500:.0f}")
out(f"  extra GPU memory for the conductance matrices: {(mem1 - mem0) / 2**20:.0f} MiB "
    f"(whole current-based brain: {mem0 / 2**20:.0f} MiB)")

(OUTPUT_DIR / ("conductance_full_results.txt" if FULL else "conductance_results.txt")).write_text("\n".join(lines), encoding="utf-8")
