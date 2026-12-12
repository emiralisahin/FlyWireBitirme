"""Two literature methods to make DNp01 fire. W unchanged, opt-in script.

Test 1, high-frequency drive: the stimulus goes through the photoreceptors as in
looming_brain_diagnostic.py (stock LIF, no Reichardt). During the loom ONLY, a constant extra
current into LC4 and into LPLC2 (calibrated separately so each group averages ~150 Hz over the
loom on run 0) is added; baseline, recede and bar keep their normal network rates.
Models: A current-based point neuron (default), B full conductance (single tau).
Test 2, Duckophila-style HYBRID: no visual stimulus (photoreceptor base current only); the same
LC4 / LPLC2 currents are injected during the loom and 0 in every other condition; detection =
a DNp01 neuron with >= 1 spike in the 500 ms window (2 Hz). Model A.
Both are HYBRID: LPLC2/LC4 are driven directly, so any loom selectivity comes from the
injection schedule, not from the connectome.
5 runs per condition from random starting voltages (uniform rest..threshold, seed 1000 + run).
Writes outputs/lc_drive_results.txt.
"""
import gc
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR
from flysim.looming_brain import ColumnModel, LoomingBrain, bar, disc
from scripts.looming_brain_diagnostic import loom_radius

T, N_RUNS, TARGET = 500, 5, 150.0
CONDS = ("baseline", "loom", "recede", "bar")
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))


def stim(cond, cm):
    if cond == "baseline":
        return lambda t: (lambda xy, s: np.ones(len(xy), np.float32))
    if cond == "loom":
        return lambda t: disc((0, 0), loom_radius(t))
    if cond == "recede":
        return lambda t: disc((0, 0), loom_radius(T - 1 - t))
    pd_a = cm.ds_pd[cm.type_of[cm.ds_idx] == "T4a"].mean(0)
    pd_a /= np.linalg.norm(pd_a)
    return lambda t: bar(-60 + 120 * t / T, axis=pd_a)          # 10 deg bar, 240 deg/s


class Run:
    def __init__(self, brain):
        self.b, self.cm = brain, ColumnModel(brain)
        self.lb = LoomingBrain(brain, self.cm, reichardt=False)
        t = lambda m: torch.as_tensor(np.where(m)[0], device=brain.dev)
        self.lc4, self.lplc2 = t(self.cm.type_of == "LC4"), t(self.cm.type_of == "LPLC2")
        self.dn = t(self.cm.type_of == "DNp01")
        self.I0 = torch.zeros(brain.N, device=brain.dev)
        self.I0[brain.inL] = brain.p.base_current
        self.I0[brain.inR] = brain.p.base_current

    def reset(self, seed):
        self.lb.reset()
        g = torch.Generator(device=self.b.dev).manual_seed(seed)
        self.b.v += torch.rand(self.b.N, generator=g, device=self.b.dev) * (self.b.p.thr - self.b.p.v_rest)

    def run(self, cond, seed, i_lc4=0.0, i_lplc2=0.0, visual=True):
        """Spike counts over T ms: DNp01 per neuron, LC4 / LPLC2 group means (Hz)."""
        self.reset(seed)
        st = stim(cond, self.cm)
        inject = cond == "loom"
        extra = torch.zeros(self.b.N, device=self.b.dev)
        extra[self.lc4], extra[self.lplc2] = i_lc4, i_lplc2
        for _ in range(100):                                  # warm-up on the first frame, no injection
            self.lb.step(st(0)) if visual else self.b.step(self.I0)
        dn = torch.zeros(len(self.dn), device=self.b.dev)
        c4 = c2 = 0.0
        b_step = self.b.step
        for t in range(T):
            if inject:                                        # add the drive inside LIFBrain.step
                self.b.step = lambda I, _e=extra: b_step(I + _e)
            s = self.lb.step(st(t)) if visual else self.b.step(self.I0)
            self.b.step = b_step
            dn += s[self.dn]
            c4 += float(s[self.lc4].sum()); c2 += float(s[self.lplc2].sum())
        assert torch.isfinite(self.b.v).all(), "numerical explosion (NaN/inf)"
        return (dn.cpu().numpy(), 1000 * c4 / T / len(self.lc4), 1000 * c2 / T / len(self.lplc2))

    def calibrate(self, visual=True):
        """Bisection (on run-0 loom) for the LC4 and LPLC2 currents giving ~150 Hz each."""
        lo, hi = np.zeros(2), np.full(2, 20.0)
        for _ in range(12):
            mid = (lo + hi) / 2
            _, r4, r2 = self.run("loom", 1000, mid[0], mid[1], visual)
            for k, r in enumerate((r4, r2)):
                (lo if r < TARGET else hi)[k] = mid[k]
        i4, i2 = (lo + hi) / 2
        _, r4, r2 = self.run("loom", 1000, i4, i2, visual)
        return i4, i2, r4, r2


def table(R, label, cur, visual=True):
    res = {}
    for cond in CONDS:
        k = cur if cond == "loom" else (0.0, 0.0)
        res[cond] = [R.run(cond, 1000 + i, *k, visual=visual) for i in range(N_RUNS)]
    out(f"  {'condition':9s} {'DNp01 Hz (mean +- sd over runs)':32s} {'spikes total':>12s} {'detect>=1 spike':>16s} {'LC4 Hz':>7s} {'LPLC2 Hz':>9s}")
    for cond, rs in res.items():
        hz = np.array([1000 * d.sum() / T / len(d) for d, _, _ in rs])
        spk = int(sum(d.sum() for d, _, _ in rs))
        det = sum(int(d.max() >= 1) for d, _, _ in rs)
        out(f"  {cond:9s} {hz.mean():8.1f} +- {hz.std():5.1f}{'':17s} {spk:12d} {det:>11d}/{N_RUNS} "
            f"{np.mean([r[1] for r in rs]):7.1f} {np.mean([r[2] for r in rs]):9.1f}")
    rate = lambda c: np.mean([d.sum() for d, _, _ in res[c]])
    out(f"  loom / recede (spikes): {rate('loom') / max(rate('recede'), 1e-9):.2f}"
        + ("  (recede 0 spikes)" if rate("recede") == 0 else ""))
    return res


def main():
    out(__doc__.strip().split("\n\n")[0] + "\n")
    for model in ("A", "B"):
        brain = LIFBrain() if model == "A" else LIFBrain(conductance_idx=np.arange(139255))
        R = Run(brain)
        name = {"A": "current-based point neuron", "B": "full conductance point neuron"}[model]
        out(f"== Test 1, model {model} ({name}): photoreceptor stimulus + 150 Hz LC4/LPLC2 drive during the loom ==")
        i4, i2, r4, r2 = R.calibrate()
        out(f"  calibrated current: LC4 {i4:.3f}, LPLC2 {i2:.3f} mV/step -> run-0 loom LC4 {r4:.0f} Hz, LPLC2 {r2:.0f} Hz")
        table(R, model, (i4, i2))
        if model == "A":
            out("\n== Test 2 (model A): LPLC2/LC4-driven looming with a 2 Hz threshold (Duckophila-style hybrid) ==")
            out("  no visual stimulus; LC4/LPLC2 current only during the loom, 0 otherwise")
            j4, j2, s4, s2 = R.calibrate(visual=False)
            out(f"  calibrated current: LC4 {j4:.3f}, LPLC2 {j2:.3f} mV/step -> run-0 loom LC4 {s4:.0f} Hz, LPLC2 {s2:.0f} Hz")
            res = table(R, "A2", (j4, j2), visual=False)
            det = {c: sum(int(d.max() >= 1) for d, _, _ in res[c]) for c in CONDS}
            out(f"  detection: loom {det['loom']}/{N_RUNS}, recede {det['recede']}/{N_RUNS}, "
                f"bar {det['bar']}/{N_RUNS}, baseline false positives {det['baseline']}/{N_RUNS}")
        out()
        del R, brain; gc.collect(); torch.cuda.empty_cache()

    (OUTPUT_DIR / "lc_drive_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
