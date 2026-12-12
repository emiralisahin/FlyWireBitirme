"""Two-compartment final: 2 s loom (5 runs), LC4/LPLC2 ablation, DNa with 2 s light.
DNp01 / DNa two-compartment, soma_frac 0.3, g_c 1.0, single-tau full conductance brain.
W unchanged. Writes outputs/two_compartment_final_results.txt.

Loom: 3 -> 60 deg over 2000 ms (same start and end size as before, 4x slower approach);
recede is the same played backwards. Each run starts from random membrane voltages
(uniform rest..threshold, seed 1000 + run), as in test_two_compartment_followup.py.
"""
import sys
import numpy as np
import torch

from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, WARMUP_STEPS
from flysim.looming_brain import ColumnModel, LoomingBrain, disc
from flysim.retinotopy import Retinotopy
from scripts.looming_brain_diagnostic import loom_radius

GC, SOMA, N_RUNS, T = 1.0, 0.3, 5, 2000
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
save = lambda: (OUTPUT_DIR / "two_compartment_final_results.txt").write_text("\n".join(lines), encoding="utf-8")

brain = LIFBrain(conductance_idx=np.arange(139255))
cm = ColumnModel(brain)
DNP01 = np.where(cm.type_of == "DNp01")[0]
DNA = np.where(np.isin(cm.type_of, ["DNa01", "DNa02"]))[0]
LC4 = np.where(cm.type_of == "LC4")[0]
LPLC2 = np.where(cm.type_of == "LPLC2")[0]
side_ix = lambda g, s: [k for k in np.where(cm.type_of == g)[0] if cm.side_of[k] == s]

_reset = brain.reset
seed = {"s": None}


def jittered_reset():
    _reset()
    if seed["s"] is not None:
        g = torch.Generator(device=brain.dev).manual_seed(seed["s"])
        brain.v += torch.rand(brain.N, generator=g, device=brain.dev) * (brain.p.thr - brain.p.v_rest)
brain.reset = jittered_reset

brain.set_decision_neurons(DNP01, two_compartment=True, g_c=GC, soma_frac=SOMA)
lb = LoomingBrain(brain, cm, reichardt=True, ds_gain=2000.0)


def spikes(stim_at, dur, warm=100):
    lb.reset()
    f0 = stim_at(0)
    for _ in range(warm):
        lb.step(f0)
    n = 0
    for t in range(dur):
        s = lb.step(stim_at(t))
        n += int(s[lb.dnp01["left"]].sum() + s[lb.dnp01["right"]].sum())
    assert torch.isfinite(brain.v).all(), "NaN"
    return n


def trial(run):
    seed["s"] = 1000 + run
    bg = lambda t: (lambda xy, s: np.ones(len(xy), np.float32))
    return {"baseline": spikes(bg, T),
            "loom": spikes(lambda t: disc((0, 0), loom_radius(t, T=T)), T),
            "recede": spikes(lambda t: disc((0, 0), loom_radius(T - 1 - t, T=T)), T)}


def summary(tag, runs):
    a = {c: np.array([r[c] for r in runs]) for c in ("baseline", "loom", "recede")}
    hz = {c: 1000 * v / (T * 2) for c, v in a.items()}
    ratio = a["loom"] / np.maximum(a["recede"], 1)
    pooled = a["loom"].sum() / max(a["recede"].sum(), 1)
    out(f"  {tag:22s}" + "".join(f"  {c} {hz[c].mean():5.1f}±{hz[c].std(ddof=1):4.1f}" for c in hz)
        + f" Hz | ratio {ratio.mean():.2f}±{ratio.std(ddof=1):.2f}, pooled {pooled:.2f} | "
        f"spikes " + " ".join(f"{c} {a[c].tolist()} (sum {a[c].sum()})" for c in a))
    return a, ratio, pooled


out(f"== Step A: 2 s loom, DNp01 two-compartment (g_c {GC}, soma_frac {SOMA}), {N_RUNS} runs ==")
out("  (rates per DNp01 neuron; ratio per run with recede floored at 1; pooled = sum loom / sum recede)")
a, ratio, pooled = summary("both active", [trial(k) for k in range(N_RUNS)])
enough = a["loom"].sum() >= 20 and a["recede"].sum() >= 20
met = ratio.mean() > 1.5 and pooled > 1.5 and enough and ratio.std(ddof=1) < 1.0
out(f"  target (> 1.5, >= 20 spikes per condition, sd < 1.0) met: {met}")
if enough and pooled < 1.5:
    out("  STOP: below 1.5 with enough spikes.")
    save(); sys.exit(0)

out(f"\n== Step B: ablation with the 2 s loom (silenced neurons emit no spikes), {N_RUNS} runs each ==")
for tag, sil in (("LPLC2 off, LC4 on", LPLC2), ("LC4 off, LPLC2 on", LC4),
                 ("both off", np.concatenate([LC4, LPLC2]))):
    brain.silence_idx = torch.as_tensor(sil, device=brain.dev)
    summary(tag, [trial(k) for k in range(N_RUNS)])
brain.silence_idx = None

out(f"\n== Step C: DNa two-compartment, 2 s light, one pass (seed 1000) ==")
brain.set_decision_neurons(np.concatenate([DNP01, DNA]), two_compartment=True, g_c=GC, soma_frac=SOMA)
retino = Retinotopy(brain)
p = brain.p
pp = {}
out("  stimulus     DNa01 L  DNa01 R  DNa02 L  DNa02 R   push-pull")
for b in (60.0, 20.0, -20.0, -60.0, None):
    if b is None:
        I = torch.zeros(brain.N, device=brain.dev); I[brain.inL] = p.base_current; I[brain.inR] = p.base_current
    else:
        I = retino.current(np.radians(b))
    seed["s"] = 1000
    brain.reset()
    for _ in range(WARMUP_STEPS):
        brain.step(I)
    r = torch.zeros(brain.N, device=brain.dev)
    for _ in range(T):
        r += brain.step(I)
    r = (1000 * r / T).cpu().numpy()
    c = [r[side_ix(g, s)].mean() for g in ("DNa01", "DNa02") for s in ("left", "right")]
    pp[b] = c[0] + c[2] - c[1] - c[3]
    lab = "no light" if b is None else f"{b:+.0f} deg"
    out(f"  {lab:10s}" + "".join(f"{x:9.1f}" for x in c) + f"   {pp[b]:+8.1f}")
sg = [np.sign(pp[b]) for b in (60.0, 20.0, -20.0, -60.0)]
out(f"  push-pull follows the light's side at all 4 bearings (either polarity): "
    f"{sg[0] == sg[1] != 0 and sg[2] == sg[3] == -sg[0]}")
save()
