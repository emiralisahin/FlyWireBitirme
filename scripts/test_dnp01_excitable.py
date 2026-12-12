"""DNp01-specific intrinsic excitability (dnp01_excitable), alone and with the 150 Hz LC4/LPLC2 drive.
W unchanged; default model for every other neuron; opt-in via LIFBrain.set_intrinsic.

Test 1: only the 2 DNp01 get threshold thr (default -45 mV; rest and reset are -52) and membrane
resistance x rm (leak / rm, synaptic + external input x rm). Sweep thr -45/-50/-55/-60 x rm 1/2/5,
photoreceptor stimulus as in looming_brain_diagnostic.py (stock LIF), single pass (seed 1000).
Test 2: best Test 1 setting + LC4/LPLC2 current calibrated to ~150 Hz during the loom only
(scripts/test_lc_drive.py), 5 runs (seeds 1000-1004). HYBRID: the drive is injected.
Writes outputs/dnp01_excitable_results.txt.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR
from scripts.test_lc_drive import CONDS, N_RUNS, T, Run

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
brain = LIFBrain()
R = Run(brain)
dn = R.dn
DEFAULT_THR = brain.p.thr


def with_v(fn):
    """Run fn() while recording DNp01 mean and max membrane potential (mV)."""
    orig, acc = brain.step, []
    def step(I):
        s = orig(I)
        acc.append(brain.v[dn].clone())
        return s
    brain.step = step
    try:
        res = fn()
    finally:
        brain.step = orig
    v = torch.stack(acc[100:]).cpu().numpy()          # skip the 100 ms warm-up
    return res, float(v.mean()), float(v.max())


def setting(thr, rm):
    brain.thr_vec = None
    brain.set_intrinsic(dn.cpu().numpy(), thr=thr, rm_scale=rm)


out(__doc__.strip().split("\n\n")[0] + "\n")
out("== Test 1: DNp01 threshold / membrane resistance sweep (single pass, seed 1000) ==")
out(f"  {'thr':>4s} {'Rm':>3s} | " + " ".join(f"{c:>9s}" for c in CONDS) + " | loom/recede | DNp01 v during loom: mean / max (mV)")
rows = []
for thr in (DEFAULT_THR, -50.0, -55.0, -60.0):
    for rm in (1.0, 2.0, 5.0):
        setting(thr, rm)
        hz, vstat = {}, None
        for c in CONDS:
            (d, _, _), vm, vx = with_v(lambda: R.run(c, 1000))
            hz[c] = 1000 * d.sum() / T / len(d)
            if c == "loom":
                vstat = (vm, vx)
        ratio = hz["loom"] / hz["recede"] if hz["recede"] else (float("inf") if hz["loom"] else float("nan"))
        rows.append((thr, rm, hz, vstat))
        out(f"  {thr:4.0f} {rm:3.0f} | " + " ".join(f"{hz[c]:9.1f}" for c in CONDS)
            + f" | {ratio:11.2f} | {vstat[0]:9.1f} / {vstat[1]:7.1f}")
ok = [r for r in rows if r[2]["loom"] > 5 and r[2]["recede"] < 1]
best = max(ok or rows, key=lambda r: (r[2]["loom"], r[3][1] - r[0]))
out(f"  target (loom > 5 Hz, recede < 1 Hz) met by {len(ok)} of {len(rows)} settings; "
    f"best for Test 2: thr {best[0]:.0f}, Rm {best[1]:.0f}"
    + ("" if ok else " (none met the target: chosen by loom rate, then max DNp01 v relative to threshold)"))
out("  note: thr -55 / -60 lie below rest and reset (-52 mV): an undisturbed DNp01 would fire every step.")

out("\n== Test 2: best setting + 150 Hz LC4/LPLC2 drive during the loom (HYBRID), 5 runs ==")
setting(best[0], best[1])
i4, i2, r4, r2 = R.calibrate()
out(f"  calibrated current: LC4 {i4:.3f}, LPLC2 {i2:.3f} mV/step -> run-0 loom LC4 {r4:.0f} Hz, LPLC2 {r2:.0f} Hz")
res = {c: [R.run(c, 1000 + i, *((i4, i2) if c == "loom" else (0.0, 0.0))) for i in range(N_RUNS)] for c in CONDS}
for c, rs in res.items():
    h = np.array([1000 * d.sum() / T / len(d) for d, _, _ in rs])
    out(f"  {c:9s} DNp01 {h.mean():7.1f} +- {h.std():5.1f} Hz, spikes {int(sum(d.sum() for d, _, _ in rs)):5d}, "
        f"LC4 {np.mean([r[1] for r in rs]):6.1f}, LPLC2 {np.mean([r[2] for r in rs]):6.1f} Hz")
sp = lambda c: sum(d.sum() for d, _, _ in res[c])
out(f"  loom / recede (spikes): " + (f"{sp('loom') / sp('recede'):.2f}" if sp("recede") else "recede 0 spikes"))
out("  reference without the DNp01 change (scripts/test_lc_drive.py, model A): loom 33.8 +- 27.3 Hz, "
    "baseline / recede / bar 0 Hz")

out("\n== Cost ==")
I = R.I0
for label, fn in (("default", lambda: (setattr(brain, "thr_vec", None), brain.set_intrinsic([], rm_scale=1.0))),
                  ("dnp01_excitable", lambda: setting(best[0], best[1]))):
    fn(); brain.reset(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    for _ in range(1000):
        brain.step(I)
    torch.cuda.synchronize()
    out(f"  {label:16s} {1000 / (time.time() - t0):7.0f} steps/s, peak GPU {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
(OUTPUT_DIR / "dnp01_excitable_results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
