"""Is the missing T4/T5 direction selectivity caused by how the stimulus reaches the retina?
Diagnostic only (default model = research preset, W unchanged, nothing injected into T4/T5 or any
readout; the only input is photoreceptor current, as in flysim/looming_brain.py reichardt=False).

Update rate: LoomingBrain.step re-samples the stimulus on every 1 ms step (no frame hold).
Retina drive variants (photoreceptor current on top of base_current 2.0):
  tonic     12 * lum                                   (the existing drive)
  hp        g * (lum - lowpass(lum)),  tau_lp 30 ms    (transient only, signed)
  tonic+hp  12 * lum + g * (lum - lowpass(lum))
Step 1: R1-6 under the bar's path (|position along the sweep axis| < 2.5 deg, |across| < 30 deg),
spikes per 1 ms while a 10 deg dark bar sweeps along the T4a axis at 0.1 deg/ms (crosses 0 at 600 ms).
Step 3: direction index (bar both ways, as scripts/test_slow_synapse.py) and LPC1 on baseline /
loom / recede / bar (5 runs), with and without slow Mi9 -> T4, Tm9 -> T5 synapses (tau 30 ms).
Writes outputs/retina_dynamics.txt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR
from flysim.looming_brain import ColumnModel, bar
from scripts.test_lc_drive import CONDS, T, stim

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
BRIGHT = lambda xy, s: np.ones(len(xy), np.float32)


class Retina:
    """Photoreceptor drive with an optional temporal high-pass (one low-pass state per cell)."""

    def __init__(self, b, cm, tonic=12.0, hp=0.0, tau_lp=30.0, off=0.0):
        self.b, self.cm, self.tonic, self.hp, self.a, self.off = b, cm, tonic, hp, 1.0 / tau_lp, off
        self.pr = torch.as_tensor(cm.pr_idx, device=b.dev)
        self.I0 = torch.zeros(b.N, device=b.dev)
        self.I0[torch.as_tensor(b.in_left, device=b.dev)] = b.p.base_current
        self.I0[torch.as_tensor(b.in_right, device=b.dev)] = b.p.base_current
        self.lp = None

    def reset(self):
        self.b.reset(); self.lp = None

    def step(self, f):
        lum = np.empty(len(self.cm.pr_idx), np.float32)
        for side in ("left", "right"):
            m = self.cm.pr_hemi == side
            lum[m] = f(self.cm.pr_xy[m], side)
        lum = torch.from_numpy(lum).to(self.b.dev)
        if self.lp is None:
            self.lp = lum.clone()
        self.lp += self.a * (lum - self.lp)
        I = self.I0.clone()
        I[self.pr] += self.off + self.tonic * lum + self.hp * (lum - self.lp)
        return self.b.step(I)


def run(rt, at, D, seed, idx, trace=None):
    rt.reset()
    g = torch.Generator(device=rt.b.dev).manual_seed(seed)
    rt.b.v += torch.rand(rt.b.N, generator=g, device=rt.b.dev) * (rt.b.p.thr - rt.b.p.v_rest)
    for _ in range(100):
        rt.step(BRIGHT)
    acc = torch.zeros(rt.b.N, device=rt.b.dev); tr = []
    for t in range(D):
        s = rt.step(at(t)); acc += s
        if trace is not None:
            tr.append(float(s[trace].sum()))
    assert torch.isfinite(rt.b.v).all(), "numerical explosion"
    return {k: float(acc[i].sum()) for k, i in idx.items()}, np.array(tr)


VARIANTS = {"tonic (existing)": dict(tonic=12.0, hp=0.0), "hp g=24": dict(tonic=0.0, hp=24.0),
            "hp g=60": dict(tonic=0.0, hp=60.0), "tonic + hp g=60": dict(tonic=12.0, hp=60.0)}
if "--inverted" in sys.argv:   # photoreceptor activity follows darkness (histamine sign inversion at R -> L1/L2)
    VARIANTS = {"inverted tonic 12*(1-lum)": dict(tonic=-12.0, off=12.0), "inverted hp g=60": dict(tonic=0.0, hp=-60.0),
                "inverted tonic + hp g=60": dict(tonic=-12.0, off=12.0, hp=-60.0)}
    out("\n######## inverted photoreceptor drive: R1-6 driven by darkness, so L1/L2 depolarise to dark as in the fly "
        "(W signs unchanged: R1-6 -> L1 +221,007, L2 +267,190; L1 -> Mi1 -191,056) ########")
TYPES = ["R1-6", "L1", "L2", "Mi1", "Tm3", "Mi9", "Tm1", "Tm9", "CT1", "T4a", "T4b", "T5a", "T5b", "LPC1", "LPLC2"]

for slow in (0, 30):
    b = LIFBrain(); cm = ColumnModel(b); ty = cm.type_of.astype(str)
    idx = {k: torch.as_tensor(np.where(ty == k)[0], device=b.dev) for k in TYPES}
    pd_a = cm.ds_pd[ty[cm.ds_idx] == "T4a"].mean(0); pd_a /= np.linalg.norm(pd_a)
    along, across = cm.pr_xy @ pd_a, cm.pr_xy @ np.array([-pd_a[1], pd_a[0]])
    path = torch.as_tensor(cm.pr_idx[(np.abs(along) < 2.5) & (np.abs(across) < 30)], device=b.dev)
    if slow:
        b.set_slow_synapses([(np.where(ty == "Mi9")[0], np.where(np.char.startswith(ty, "T4"))[0]),
                             (np.where(ty == "Tm9")[0], np.where(np.char.startswith(ty, "T5"))[0])], slow)
    out(f"\n==================== slow Mi9 -> T4, Tm9 -> T5 synapses: {f'tau {slow} ms' if slow else 'off'} ====================")
    for name, kw in VARIANTS.items():
        rt = Retina(b, cm, **kw)
        sweep = lambda sg: (lambda t: bar(sg * (-60 + 0.1 * t), axis=pd_a))
        (rp, tr), (rm, _) = run(rt, sweep(+1), 1200, 1000, idx, trace=path), run(rt, sweep(-1), 1200, 1000, idx)
        out(f"\n-- retina drive: {name}")
        if slow == 0:   # Step 1: retina temporal response under the bar's path
            hz = 1000 * tr / len(path)
            base = hz[:400].mean(); win = hz[500:700]
            b10 = hz[500:700].reshape(-1, 10).mean(1)
            out(f"  Step 1, {len(path)} R1-6 on the bar's path: baseline {base:.1f} Hz, during passage (500-700 ms) "
                f"min {win.min():.1f} / max {win.max():.1f} Hz (1 ms), 10 ms bins min {b10.min():.1f} / max {b10.max():.1f}; "
                f"peak/baseline {b10.max() / max(base, 1e-9):.2f}, trough/baseline {b10.min() / max(base, 1e-9):.2f}")
            out("  10 ms bins 500-700 ms: " + " ".join(f"{x:.0f}" for x in b10))
        mod = lambda k: f"{k} {1000 * rp[k] / 1200 / len(idx[k]):.1f}"
        out("  bar +a, Hz per neuron: " + ", ".join(mod(k) for k in TYPES if len(idx[k])))
        dsi = lambda k, sg: (rp[k] - rm[k]) * sg / max(rp[k] + rm[k], 1e-9)
        out("  direction index: " + ", ".join(f"{k} {dsi(k, sg):+.2f}" for k, sg in
                                              (("T4a", 1), ("T4b", -1), ("T5a", 1), ("T5b", -1))))
        res = {c: [run(rt, stim(c, cm), T, sd, {"LPC1": idx["LPC1"], "LPLC2": idx["LPLC2"]})[0] for sd in range(1000, 1005)] for c in CONDS}
        for k in ("LPC1", "LPLC2"):
            n_ = {c: np.array([r[k] for r in res[c]]) for c in CONDS}
            out(f"  {k}: spikes/run " + ", ".join(f"{c} {n_[c].mean():.0f}" for c in CONDS)
                + f"; loom/recede {(n_['loom'].sum() + 1) / (n_['recede'].sum() + 1):.2f}")
    del b; torch.cuda.empty_cache()
with open(OUTPUT_DIR / "retina_dynamics.txt", "a" if "--inverted" in sys.argv else "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
