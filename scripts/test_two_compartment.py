"""Two-compartment (soma + dendrite) decision neurons: DNp01, then DNa01/02.
W unchanged; everything else stays point-neuron. Writes
outputs/two_compartment_results.txt. Single pass per condition.

Base brain: single-tau full conductance (the state where LPLC2 preferred
looming 2.36x, PROJECT_STATE section 16), base_current 2.0.
"""
import time
import numpy as np
import torch

from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, WARMUP_STEPS
from flysim.looming_brain import ColumnModel, LoomingBrain, disc
from flysim.retinotopy import Retinotopy
from scripts.looming_brain_diagnostic import loom_radius, protocol

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
GCS = (0.1, 0.5, 1.0)
import sys
SOMA = float(sys.argv[sys.argv.index("--soma-frac") + 1]) if "--soma-frac" in sys.argv else 0.0

brain = LIFBrain(conductance_idx=np.arange(139255))
cm = ColumnModel(brain)
retino = Retinotopy(brain)
DNP01 = np.where(cm.type_of == "DNp01")[0]
DNA = np.where(np.isin(cm.type_of, ["DNa01", "DNa02"]))[0]
side_ix = lambda g, s: [k for k in np.where(cm.type_of == g)[0] if cm.side_of[k] == s]


def loom_ranges():
    """Soma / dendrite voltage range of the two-compartment neurons over a 500 ms loom."""
    lb = LoomingBrain(brain, cm, reichardt=True, ds_gain=2000.0)
    lb.reset()
    lo_s = lo_d = 1e9; hi_s = hi_d = -1e9
    for t in range(500):
        lb.step(disc((0, 0), loom_radius(t)))
        vs, vd = brain.v[brain.tc_idx], brain.vd
        lo_s, hi_s = min(lo_s, vs.min().item()), max(hi_s, vs.max().item())
        lo_d, hi_d = min(lo_d, vd.min().item()), max(hi_d, vd.max().item())
    return lo_s, hi_s, lo_d, hi_d


def test2(tag):
    res = protocol(LoomingBrain(brain, cm, reichardt=True, ds_gain=2000.0), cm)
    d = {c: res[c][0]["DNp01"] for c in res}
    ratio = d["loom"] / max(d["recede"], 1e-9)
    out(f"  {tag:18s}" + "".join(f"{d[c]:9.1f}" for c in res) + f"{ratio:9.2f}"
        f"   LPLC2 loom/recede {res['loom'][0]['LPLC2']:.1f}/{res['recede'][0]['LPLC2']:.1f}")
    assert torch.isfinite(brain.v).all(), "NaN"
    return d


def test1():
    p = brain.p
    pp = {}
    out("  stimulus     DNa01 L  DNa01 R  DNa02 L  DNa02 R   push-pull   DNa soma min/max   dend min/max")
    for b in (60.0, 20.0, -20.0, -60.0, None):
        if b is None:
            I = torch.zeros(brain.N, device=brain.dev)
            I[brain.inL] = p.base_current; I[brain.inR] = p.base_current
        else:
            I = retino.current(np.radians(b))
        brain.reset()
        for _ in range(WARMUP_STEPS):
            brain.step(I)
        r = torch.zeros(brain.N, device=brain.dev)
        lo = [1e9, 1e9]; hi = [-1e9, -1e9]
        for _ in range(p.snapshot_steps):
            r += brain.step(I)
            vs, vd = brain.v[brain.tc_idx], brain.vd
            lo = [min(lo[0], vs.min().item()), min(lo[1], vd.min().item())]
            hi = [max(hi[0], vs.max().item()), max(hi[1], vd.max().item())]
        r = (1000 * r / p.snapshot_steps).cpu().numpy()
        c = [r[side_ix(g, s)].mean() for g in ("DNa01", "DNa02") for s in ("left", "right")]
        pp[b] = c[0] + c[2] - c[1] - c[3]
        lab = "no light" if b is None else f"{b:+.0f} deg"
        out(f"  {lab:10s}" + "".join(f"{x:9.1f}" for x in c) + f"   {pp[b]:+8.1f}"
            f"   {lo[0]:7.1f}/{hi[0]:6.1f}   {lo[1]:7.1f}/{hi[1]:6.1f}")
    sg = [np.sign(pp[b]) for b in (60.0, 20.0, -20.0, -60.0)]
    ok = sg[0] == sg[1] != 0 and sg[2] == sg[3] == -sg[0]
    out(f"  push-pull follows the light's side at all 4 bearings (either polarity): {ok}; "
        f"no light {pp[None]:+.1f} vs mean |light| {np.mean([abs(pp[b]) for b in pp if b is not None]):.1f} Hz")
    return ok


# ---------------- Step 1 ------------------------------------------------
out(f"Synaptic input split: {1 - SOMA:.0%} dendrite / {SOMA:.0%} soma (W unchanged)")
out("== Step 1: DNp01 two-compartment (single-tau full conductance base) ==")
out("  g_c per ms (leak 1/tau = 0.05 per ms); DNp01 Hz:")
out("  setting            baseline     loom   recede   bar +a   bar -a  loom/rec")
brain.set_decision_neurons(DNP01)                      # point-neuron reference
test2("point neuron")
best = None
for gc in GCS:
    brain.set_decision_neurons(DNP01, two_compartment=True, g_c=gc, soma_frac=SOMA)
    d = test2(f"2-comp g_c {gc}")
    lo_s, hi_s, lo_d, hi_d = loom_ranges()
    out(f"      loom: soma {lo_s:.1f}..{hi_s:.1f} mV, dendrite {lo_d:.1f}..{hi_d:.1f} mV")
    score = d["loom"] - max(d["recede"], d["baseline"])
    if best is None or score > best[0]:
        best = (score, gc, d)
gc, bd = best[1], best[2]
step1_ok = bd["loom"] > max(bd["baseline"], 1.5 * bd["recede"]) and bd["loom"] > 0
out(f"  chosen g_c {gc} (largest loom minus max(recede, baseline) = {best[0]:+.1f} Hz); "
    f"target met (loom > 1.5 x recede and > baseline): {step1_ok}")

# ---------------- Step 2 ------------------------------------------------
out(f"\n== Step 2: DNp01 + DNa01/02 two-compartment (g_c {gc}), push-pull ==")
if step1_ok or SOMA == 0.0:
    brain.set_decision_neurons(np.concatenate([DNP01, DNA]), two_compartment=True, g_c=gc, soma_frac=SOMA)
    test1()
else:
    out("  skipped: Step 1 did not meet its target")

# ---------------- Step 3 ------------------------------------------------
out("\n== Step 3: stability and cost ==")
I = retino.current(np.radians(20))
for tag, tc in (("point neuron", False), ("two-compartment", True)):
    brain.set_decision_neurons(np.concatenate([DNP01, DNA]), two_compartment=tc, g_c=gc, soma_frac=SOMA)
    brain.reset()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    for _ in range(500):
        brain.step(I)
    torch.cuda.synchronize()
    out(f"  {tag:16s} 500 steps: finite {bool(torch.isfinite(brain.v).all())}, "
        f"v range [{brain.v.min().item():.1f}, {brain.v.max().item():.1f}] mV, "
        f"{(time.perf_counter() - t0) / 500 * 1000:.3f} ms/step")
out("  extra state: one dendrite voltage per two-compartment neuron (6 floats).")

# effect on the rest of the network, default current-based brain
del brain; torch.cuda.empty_cache()
cb = LIFBrain()
I = Retinotopy(cb).current(np.radians(20))
dec = np.concatenate([DNP01, DNA])
rest = np.setdiff1d(np.arange(cb.N), dec)


def counts():
    cb.reset()
    c = torch.zeros(cb.N, device=cb.dev)
    for _ in range(500):
        c += cb.step(I)
    return c.cpu().numpy()


a1, a2 = counts(), counts()
cb.set_decision_neurons(dec, two_compartment=True, g_c=gc, soma_frac=SOMA)
b = counts()
out(f"  default current-based brain, 500 steps: two identical point-neuron runs differ in "
    f"{int((a1[rest] != a2[rest]).sum())} of {len(rest)} other neurons; with the 6 decision "
    f"neurons two-compartment, {int((a1[rest] != b[rest]).sum())} other neurons differ "
    f"(decision neurons: point {a1[dec].astype(int).tolist()}, two-comp {b[dec].astype(int).tolist()} spikes)")

(OUTPUT_DIR / ("two_compartment_results.txt" if SOMA == 0.0 else f"two_compartment_soma{SOMA:g}_results.txt")).write_text("\n".join(lines), encoding="utf-8")
