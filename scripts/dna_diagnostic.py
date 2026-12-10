"""Phase 1 diagnostic: why are DNa01/DNa02 silent in the LIF model?

Writes outputs/dna_diagnostic.txt. Read-only: does not change the brain,
W or any demo code.

Model units (flysim/config.py LIFParams): voltage in mV, threshold is
thr - v_rest = 7 mV above rest, each presynaptic spike adds w_syn * W[i, j] mV.
With leak, a constant input I (mV/step) settles at v_rest + tau * I, so a
neuron can only fire if its mean drive tau * I reaches 7 mV ("drive ratio" >= 1).
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from flysim.brain import LIFBrain
from flysim.config import DATA_DIR, OUTPUT_DIR, WARMUP_STEPS
from flysim.retinotopy import Retinotopy

GROUPS = ["DNa01", "DNa02", "AOTU019", "AOTU025", "TuBu", "PFN", "DNp09", "P9",
          "R7", "R8"]
BEARINGS = (20.0, -20.0)

brain = LIFBrain()
retino = Retinotopy(brain)
p = brain.p
gap = p.thr - p.v_rest

types = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
cls = brain.classification
idx_of_root = pd.Series(np.arange(len(cls)), index=cls["root_id"].values)
types["i"] = idx_of_root.reindex(types["root_id"]).values
types = types.dropna(subset=["i"]).astype({"i": int})
type_of = np.full(brain.N, "", dtype=object)
type_of[types["i"].values] = types["primary_type"].fillna("").values
side_of = cls["side"].fillna("?").values

W = sp.load_npz(DATA_DIR / "W.npz").tocsc()   # W[pre, post]


def run(bearing_deg):
    """Per-neuron spike rate and mean membrane potential over snapshot_steps."""
    I = retino.current(np.radians(bearing_deg))
    brain.reset()
    for _ in range(WARMUP_STEPS):
        brain.step(I)
    n = p.snapshot_steps
    rate = torch.zeros(brain.N, device=brain.dev)
    vsum = torch.zeros(brain.N, device=brain.dev)
    for _ in range(n):
        rate += brain.step(I)
        vsum += brain.v
    return (rate / n).cpu().numpy(), (vsum / n).cpu().numpy(), I.cpu().numpy()


def hz(r):
    return r * 1000.0 / p.dt       # dt = 1 ms


lines = []
out = lines.append
out(f"LIF: v_rest {p.v_rest}, thr {p.thr} (gap {gap} mV), tau {p.tau} ms, "
    f"w_syn {p.w_syn}, dt {p.dt} ms, {p.snapshot_steps} steps + {WARMUP_STEPS} warm-up")
out(f"Firing needs mean drive >= gap/tau = {gap / p.tau:.2f} mV/step "
    f"(drive ratio = tau*drive/gap >= 1).")
out("NOTE: the model has no 'threshold 1.0'; one spike through a W=70 synapse "
    "alone is a full 7 mV.\n")

runs = {b: run(b) for b in BEARINGS}

dna = [i for i in range(brain.N) if type_of[i] in ("DNa01", "DNa02")]
in_out = set(brain.out_idx.tolist())

# ---- 1.1 static weights + actual drive ----------------------------------
out("== 1.1 Incoming weights and drive (bearing +20 = light on the LEFT) ==")
for i in dna:
    col = W[:, i]
    pre, w = col.indices, col.data
    exc, inh = w[w > 0].sum(), -w[w < 0].sum()
    out(f"\n{type_of[i]} {side_of[i]} (idx {i}, in decoder out_idx: {i in in_out})")
    out(f"  inputs {len(pre)} pre neurons; total +{exc:.0f} / -{inh:.0f} synapses "
        f"-> all-fire drive {p.w_syn * exc:.1f} mV exc, {p.w_syn * inh:.1f} mV inh per step")
    for b in BEARINGS:
        r, v, _ = runs[b]
        de = p.w_syn * (w[w > 0] * r[pre[w > 0]]).sum()
        di = p.w_syn * (w[w < 0] * r[pre[w < 0]]).sum()
        ratio = p.tau * (de + di) / gap
        out(f"  bearing {b:+.0f}: rate {hz(r[i]):.1f} Hz, mean v {v[i]:.2f} mV; "
            f"drive exc {de:.3f} inh {di:.3f} net {de + di:.3f} mV/step -> ratio {ratio:.2f}")
    order = np.argsort(-np.abs(w))[:10]
    out("  top 10 inputs by |W|:   weight  type        side   rate+20  rate-20 (Hz)")
    for k in order:
        j = pre[k]
        out(f"    {w[k]:+7.0f}  {type_of[j] or '?':11s} {side_of[j]:6s} "
            f"{hz(runs[20.0][0][j]):6.1f}  {hz(runs[-20.0][0][j]):6.1f}")

# ---- 1.2 group activity -------------------------------------------------
out("\n== 1.2 Mean firing rate by group (Hz), bearing +20 / -20 ==")
for g in GROUPS:
    m = np.array([t.startswith(g) if g in ("TuBu", "PFN") else t == g for t in type_of])
    if g == "P9":
        m |= np.array([t.startswith("P9") for t in type_of])
    n = int(m.sum())
    if n == 0:
        out(f"  {g:8s} not in connectome annotations")
        continue
    vals = []
    for b in BEARINGS:
        r = runs[b][0][m]
        vals.append(f"{hz(r.mean()):6.2f} ({(r > 0).mean() * 100:3.0f}% active)")
    out(f"  {g:8s} n={n:4d}  " + "   ".join(vals))

# ---- 1.3 bump width -----------------------------------------------------
out("\n== 1.3 Input bump width ==")
I = runs[20.0][2]
inputs = np.concatenate([brain.in_left, brain.in_right])
bump = I[inputs] - p.base_current
pk = bump.max()
r78 = (bump > 0).sum()
out(f"  Brain input is Retinotopy.current (Gaussian over R7/R8 angle, sigma "
    f"{np.degrees(retino.p.sigma):.0f} deg, gain {retino.p.gain}, base {p.base_current}).")
out(f"  R7/R8 inputs receiving the bump: {r78}; above 10% of peak: "
    f"{(bump > 0.1 * pk).sum()} ({(bump > 0.1 * pk).sum() / max(r78, 1) * 100:.0f}%).")
out("  Full width at 10% of peak = 2*sigma*sqrt(2 ln 10) = "
    f"{2 * np.degrees(retino.p.sigma) * np.sqrt(2 * np.log(10)):.0f} deg.")
out("  (bearing_profile / 72 columns belonged to the camera path and was removed;"
    " the brain never sees it.)")

txt = "\n".join(lines)
(OUTPUT_DIR / "dna_diagnostic.txt").write_text(txt, encoding="utf-8")
print(txt)
