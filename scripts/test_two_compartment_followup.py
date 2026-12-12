"""Two-compartment follow-up: DNa push-pull, repeats, LC4/LPLC2 ablation, stronger loom.
DNp01 (and DNa in step 1) two-compartment, soma_frac 0.3, g_c 1.0, on the single-tau
full conductance brain. W unchanged. Writes outputs/two_compartment_followup_results.txt.

Independent runs: within one process the brain is deterministic for identical input,
so each run starts from random membrane voltages (uniform between rest and threshold,
seeded per run). Repeats and ablation use baseline (300 ms), loom and recede only.
"""
import sys
import numpy as np
import torch

from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, WARMUP_STEPS
from flysim.looming_brain import ColumnModel, LoomingBrain, disc
from flysim.retinotopy import Retinotopy
from scripts.looming_brain_diagnostic import loom_radius

GC, SOMA, N_RUNS = 1.0, 0.3, 5
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))


def save():
    (OUTPUT_DIR / "two_compartment_followup_results.txt").write_text("\n".join(lines), encoding="utf-8")


brain = LIFBrain(conductance_idx=np.arange(139255))
cm = ColumnModel(brain)
DNP01 = np.where(cm.type_of == "DNp01")[0]
DNA = np.where(np.isin(cm.type_of, ["DNa01", "DNa02"]))[0]
side_ix = lambda g, s: [k for k in np.where(cm.type_of == g)[0] if cm.side_of[k] == s]

_reset = brain.reset
seed = {"s": None}


def jittered_reset():
    _reset()
    if seed["s"] is not None:
        g = torch.Generator(device=brain.dev).manual_seed(seed["s"])
        p = brain.p
        brain.v += torch.rand(brain.N, generator=g, device=brain.dev) * (p.thr - p.v_rest)
brain.reset = jittered_reset

# ---------------- Step 1 ------------------------------------------------
out(f"== Step 1: DNa push-pull, DNp01 + DNa two-compartment (g_c {GC}, soma_frac {SOMA}) ==")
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
    brain.reset()
    for _ in range(WARMUP_STEPS):
        brain.step(I)
    r = torch.zeros(brain.N, device=brain.dev)
    for _ in range(p.snapshot_steps):
        r += brain.step(I)
    r = (1000 * r / p.snapshot_steps).cpu().numpy()
    c = [r[side_ix(g, s)].mean() for g in ("DNa01", "DNa02") for s in ("left", "right")]
    pp[b] = c[0] + c[2] - c[1] - c[3]
    lab = "no light" if b is None else f"{b:+.0f} deg"
    out(f"  {lab:10s}" + "".join(f"{x:9.1f}" for x in c) + f"   {pp[b]:+8.1f}")
sg = [np.sign(pp[b]) for b in (60.0, 20.0, -20.0, -60.0)]
out(f"  push-pull follows the light's side at all 4 bearings (either polarity): "
    f"{sg[0] == sg[1] != 0 and sg[2] == sg[3] == -sg[0]}")
assert torch.isfinite(brain.v).all()

# ---------------- helpers for steps 2-4 ----------------------------------
brain.set_decision_neurons(DNP01, two_compartment=True, g_c=GC, soma_frac=SOMA)
lb = LoomingBrain(brain, cm, reichardt=True, ds_gain=2000.0)
dn_t = lb.dnp01["left"], lb.dnp01["right"]


def spikes(stim_at, T, warm=100):
    lb.reset()
    f0 = stim_at(0)
    for _ in range(warm):
        lb.step(f0)
    n = 0.0
    for t in range(T):
        s = lb.step(stim_at(t))
        n += float(s[dn_t[0]].sum() + s[dn_t[1]].sum())
    assert torch.isfinite(brain.v).all(), "NaN"
    return n


def trial(run, T=500, r1=60.0):
    """DNp01 spike counts (both neurons summed) for baseline / loom / recede."""
    seed["s"] = 1000 + run
    bg = lambda t: (lambda xy, s: np.ones(len(xy), np.float32))
    return {"baseline": spikes(bg, 300),
            "loom": spikes(lambda t: disc((0, 0), loom_radius(t, r1=r1, T=T)), T),
            "recede": spikes(lambda t: disc((0, 0), loom_radius(T - 1 - t, r1=r1, T=T)), T)}


def hz(n, T):
    return 1000 * n / (T * 2)


def summary(tag, runs, T=500):
    loom = np.array([r["loom"] for r in runs]); rec = np.array([r["recede"] for r in runs])
    base = np.array([r["baseline"] for r in runs])
    ratio = loom / np.maximum(rec, 1)
    out(f"  {tag:22s} baseline {hz(base, 300).mean():5.1f}±{hz(base, 300).std(ddof=1):4.1f}  "
        f"loom {hz(loom, T).mean():5.1f}±{hz(loom, T).std(ddof=1):4.1f}  "
        f"recede {hz(rec, T).mean():5.1f}±{hz(rec, T).std(ddof=1):4.1f} Hz  "
        f"ratio {ratio.mean():.2f}±{ratio.std(ddof=1):.2f}  "
        f"spikes loom {loom.astype(int).tolist()} recede {rec.astype(int).tolist()}")
    return ratio


# ---------------- Step 2 ------------------------------------------------
out(f"\n== Step 2: {N_RUNS} independent runs, DNp01 two-compartment (mean ± sd; ratio per run, "
    "recede count floored at 1) ==")
runs = [trial(k) for k in range(N_RUNS)]
ratio = summary("both inputs", runs)
sd = ratio.std(ddof=1)
if sd > 0.2:
    out(f"  sd of the ratio {sd:.2f} > 0.2: the single-pass 1.11 is not distinguishable from 1.0")
if sd > 0.3:
    out("  STOP: sd > 0.3, the signal is below the noise floor with this stimulus.")
    save(); sys.exit(0)

# ---------------- Step 3 ------------------------------------------------
out(f"\n== Step 3: ablation (silenced neurons emit no spikes), {N_RUNS} runs each ==")
LC4 = np.where(cm.type_of == "LC4")[0]; LPLC2 = np.where(cm.type_of == "LPLC2")[0]
for tag, sil in (("LPLC2 only (LC4 off)", LC4), ("LC4 only (LPLC2 off)", LPLC2),
                 ("neither", np.concatenate([LC4, LPLC2]))):
    brain.silence_idx = torch.as_tensor(sil, device=brain.dev)
    summary(tag, [trial(k) for k in range(N_RUNS)])
brain.silence_idx = None

# ---------------- Step 4 ------------------------------------------------
out(f"\n== Step 4: stronger loom: 2000 ms, final radius 90 deg (was 500 ms, 60 deg), {N_RUNS} runs ==")
runs4 = [trial(k, T=2000, r1=90.0) for k in range(N_RUNS)]
r4 = summary("stronger loom", runs4, T=2000)
loom_n = min(r["loom"] for r in runs4); rec_n = min(r["recede"] for r in runs4)
out(f"  min spikes per run: loom {loom_n:.0f}, recede {rec_n:.0f}; mean ratio {r4.mean():.2f} "
    f"(target > 1.5 with > 20 spikes)")
save()
