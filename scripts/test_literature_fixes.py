"""Four literature fixes on the fully conductance-based brain, applied in order.
W is never changed; every fix is an opt-in LIFBrain option or a readout.
Writes outputs/literature_fixes_results.txt. Single pass per condition.

Fix 1: dual-tau conductances (tau_E 5 ms, tau_I 10 ms; charge per spike at rest unchanged)
Fix 2: DNp01 threshold raised +5 / +10 mV above the default (7 mV above rest) and
       spike-frequency adaptation (0.5 / 1 / 2 mV per spike, tau 100 ms)
Fix 3: DNa push-pull readout (DNa01_L + DNa02_L) - (DNa01_R + DNa02_R)
Fix 4: LC4 / LPLC2 linear readout fitted to separate loom from everything else,
       tested on held-out stimuli (off-centre disc, faster loom)
"""
import time
import numpy as np
import torch

from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR, WARMUP_STEPS
from flysim.looming_brain import ColumnModel, LoomingBrain, bar, disc
from flysim.retinotopy import Retinotopy
from scripts.looming_brain_diagnostic import loom_radius, protocol

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
BEARINGS = [60.0, 20.0, -20.0, -60.0, None]

brain = LIFBrain(conductance_idx=np.arange(139255), syn_tau=(5.0, 10.0))
cm = ColumnModel(brain)
retino = Retinotopy(brain)
side_ix = lambda g, s: [k for k in np.where(cm.type_of == g)[0] if cm.side_of[k] == s]
DNP01 = np.where(cm.type_of == "DNp01")[0]


def test1(tag):
    """Phototaxis rates; returns {bearing: (DNa01L, DNa01R, DNa02L, DNa02R)}."""
    p = brain.p
    res = {}
    out(f"  Test 1 ({tag})  DNa01 L  DNa01 R  DNa02 L  DNa02 R   push-pull L-R   spikes/step")
    for b in BEARINGS:
        if b is None:
            I = torch.zeros(brain.N, device=brain.dev)
            I[brain.inL] = p.base_current; I[brain.inR] = p.base_current
        else:
            I = retino.current(np.radians(b))
        brain.reset()
        for _ in range(WARMUP_STEPS):
            brain.step(I)
        r = torch.zeros(brain.N, device=brain.dev); tot = 0.0
        for _ in range(p.snapshot_steps):
            s = brain.step(I); r += s; tot += float(s.sum())
        r = (1000 * r / p.snapshot_steps).cpu().numpy()
        c = [r[side_ix(g, s)].mean() for g in ("DNa01", "DNa02") for s in ("left", "right")]
        res[b] = c
        lab = "no light" if b is None else f"{b:+.0f} deg"
        out(f"  {lab:14s}" + "".join(f"{x:9.1f}" for x in c)
            + f"   {c[0] + c[2] - c[1] - c[3]:+12.1f}   {tot / p.snapshot_steps:9.0f}")
    assert torch.isfinite(brain.v).all(), "NaN"
    return res


def pushpull_verdict(res):
    pp = {b: v[0] + v[2] - v[1] - v[3] for b, v in res.items()}
    sg = {b: np.sign(pp[b]) for b in (60.0, 20.0, -20.0, -60.0)}
    consistent = sg[60.0] == sg[20.0] != 0 and sg[-20.0] == sg[-60.0] == -sg[60.0]
    out(f"  push-pull follows the light's side at all 4 bearings (either polarity): {consistent}; "
        f"no light {pp[None]:+.1f} Hz vs |light| mean "
        f"{np.mean([abs(pp[b]) for b in sg]):.1f} Hz")


def test2(tag):
    lb = LoomingBrain(brain, cm, reichardt=True, ds_gain=2000.0)
    res = protocol(lb, cm)
    d = {c: res[c][0]["DNp01"] for c in res}
    out(f"  Test 2 ({tag}) DNp01 Hz: " + "  ".join(f"{c} {v:.1f}" for c, v in d.items())
        + f"   loom/recede {d['loom'] / max(d['recede'], 1e-9):.2f}")
    out(f"      LPLC2 Hz: " + "  ".join(f"{c} {res[c][0]['LPLC2']:.1f}" for c in res)
        + f"   LC4 Hz: " + "  ".join(f"{c} {res[c][0]['LC4']:.1f}" for c in res))
    assert torch.isfinite(brain.v).all(), "NaN"
    return d


# ---------------- Fix 1 -------------------------------------------------
out("== Fix 1: dual-tau conductance (tau_E 5 ms, tau_I 10 ms), whole network ==")
out(f"  scaling unchanged: exc {brain.k_exc:.5f}, inh {brain.k_inh:.5f} per synapse; "
    "each spike adds k*W/tau to a conductance that decays with tau.")
r1 = test1("fix 1")
pushpull_verdict(r1)
test2("fix 1")
I = retino.current(np.radians(20)); brain.reset()
torch.cuda.synchronize(); t0 = time.perf_counter()
for _ in range(500):
    brain.step(I)
torch.cuda.synchronize()
out(f"  500 steps: finite {bool(torch.isfinite(brain.v).all())}, "
    f"{(time.perf_counter() - t0) / 500 * 1000:.3f} ms/step, "
    f"GPU memory allocated {torch.cuda.memory_allocated() / 2**20:.0f} MiB")

# ---------------- Fix 2 -------------------------------------------------
out("\n== Fix 2: DNp01 raised threshold + adaptation (Fix 1 active), Test 2 only ==")
best, best_key = None, None
for thr_up in (5.0, 10.0):
    for a in (0.5, 1.0, 2.0):
        brain.set_decision_neurons(DNP01, thr_up=thr_up, adapt_mv=a, tau_adapt=100.0)
        d = test2(f"thr +{thr_up:.0f}, adapt {a}")
        score = (d["loom"] - max(d["recede"], d["baseline"]))
        if best is None or score > best:
            best, best_key = score, (thr_up, a)
out(f"  kept for Fixes 3-4: thr +{best_key[0]:.0f} mV, adapt {best_key[1]} mV "
    f"(largest loom minus max(recede, baseline) = {best:+.1f} Hz)")
brain.set_decision_neurons(DNP01, thr_up=best_key[0], adapt_mv=best_key[1], tau_adapt=100.0)

# ---------------- Fix 3 -------------------------------------------------
out("\n== Fix 3: DNa push-pull readout (Fixes 1-2 active), Test 1 only ==")
r3 = test1("fix 1-3")
pushpull_verdict(r3)

# ---------------- Fix 4 -------------------------------------------------
out("\n== Fix 4: LC4 / LPLC2 linear readout (Fixes 1-3 active) ==")
out("  Not a W change: a 2-weight readout of population rates, like the ridge decoder.")
out("  It bypasses DNp01, so it is a decoder of LC4/LPLC2, not DNp01 firing.")
lb = LoomingBrain(brain, cm, reichardt=True, ds_gain=2000.0)
lc4 = lb.groups["LC4"]; lplc2 = lb.groups["LPLC2"]
BIN = 50


def binned(stim_at, T, warm=100):
    lb.reset()
    f0 = stim_at(0)
    for _ in range(warm):
        lb.step(f0)
    a, b_ = [], []
    for t in range(T):
        s = lb.step(stim_at(t))
        a.append(float(s[lc4].sum()) / len(lc4)); b_.append(float(s[lplc2].sum()) / len(lplc2))
    a = 1000 * np.array(a[: T // BIN * BIN]).reshape(-1, BIN).mean(1)
    b_ = 1000 * np.array(b_[: T // BIN * BIN]).reshape(-1, BIN).mean(1)
    return np.c_[a, b_]


def stimset(center, T):
    bg = lambda t: (lambda xy, s: np.ones(len(xy), np.float32))
    axis = np.array([1.0, 0.0])
    return {
        "loom": (lambda t: disc(center, loom_radius(t, T=T)), T),
        "recede": (lambda t: disc(center, loom_radius(T - 1 - t, T=T)), T),
        "baseline": (bg, 300),
        "bar": (lambda t: bar(-60 + 0.1 * t, axis=axis), 1200),
    }


def collect(center, T):
    X, y, lab = [], [], []
    for name, (st, dur) in stimset(center, T).items():
        F = binned(st, dur)
        X.append(F); y += [1.0 if name == "loom" else 0.0] * len(F); lab += [name] * len(F)
    return np.vstack(X), np.array(y), np.array(lab)


Xtr, ytr, ltr = collect((0.0, 0.0), 500)
A = np.c_[Xtr, np.ones(len(Xtr))]
w, *_ = np.linalg.lstsq(A, ytr, rcond=None)
out(f"  fit on centred stimuli (loom 500 ms): decision = {w[0]:+.4f} * LC4 + {w[1]:+.4f} * LPLC2 "
    f"{w[2]:+.3f}  (LC4, LPLC2 in Hz, 50 ms bins, target 1 = loom)")
for tag, (X, lab) in (("train (centred, 500 ms)", (Xtr, ltr)),
                      ("held-out (centre +15/+10 deg, 300 ms loom)", collect((15.0, 10.0), 300)[::2])):
    dec = np.c_[X, np.ones(len(X))] @ w
    m = {c: dec[lab == c].mean() for c in ("loom", "recede", "baseline", "bar")}
    det = {c: (dec[lab == c] > 0.5).mean() for c in m}
    out(f"  {tag}: mean decision " + "  ".join(f"{c} {v:+.2f}" for c, v in m.items())
        + " | bins above 0.5: " + "  ".join(f"{c} {v:.0%}" for c, v in det.items()))
    if m["recede"] > 0:
        out(f"      loom/recede of the decision: {m['loom'] / m['recede']:.2f}")

(OUTPUT_DIR / "literature_fixes_results.txt").write_text("\n".join(lines), encoding="utf-8")
