"""HYBRID looming from an HC-SR04 distance sensor: simulated distance (20 Hz) -> loom_score (EMA 0.2)
-> LIFBrain.loom_drive -> k x drive (mV per step) into all LPLC2 and LC4 -> W (unchanged) -> DNp01
-> freeze trigger. Default model (research preset); the LIF gets only the photoreceptor base current
(no visual stimulus). The sensor value is held for the 50 ms between pings.

Sequences (flysim.hcsr04.simulate): 0.5 s still, then 1 s of motion: loom 200 -> 20 cm, recede
20 -> 200 cm, constant 110 cm, empty (400 cm, no object); without noise and with 1 cm Gaussian noise.
Trigger: DNp01 rate over the last 20 ms above theta = max(50 Hz, 1.3 x the largest 20 ms rate seen on
constant + empty runs) for that k (flysim.looming.calibrate_threshold margin). Reports DNp01 rate during
the motion second, trigger rate and the distance at the first trigger. 5 runs (seeds 1000-1004).
Writes outputs/hcsr04_loom.txt.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import OUTPUT_DIR
from flysim.hcsr04 import RATE_HZ, LoomScore, read_hcsr04, simulate

lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
b = LIFBrain()
b.set_loom_drive(0.0)
ty = b.classification
dn = torch.as_tensor(np.where(np.isin(
    __import__("pandas").read_csv(__import__("flysim.config", fromlist=["DATA_DIR"]).DATA_DIR / "consolidated_cell_types.csv.gz")
    .set_index("root_id")["primary_type"].reindex(ty["root_id"]).values, ["DNp01"]))[0], device=b.dev)
I0 = torch.zeros(b.N, device=b.dev); I0[b.inL] = b.p.base_current; I0[b.inR] = b.p.base_current
STEP_MS = int(1000 / RATE_HZ)
KINDS = ("loom", "recede", "constant", "empty")

out("== Steps 1-2: simulated HC-SR04 sequences (20 Hz) and loom_score (EMA alpha 0.2), no noise ==")
for k in KINDS:
    seq = simulate(k); sc = LoomScore()
    s = np.array([sc.update(read_hcsr04(seq, i)) for i in range(len(seq))])
    out(f"  {k:8s} distance {seq[0]:.0f} -> {seq[-1]:.0f} cm; raw score max {s[:, 0].max():.3f}; "
        f"smoothed score at 0.75 / 1.0 / 1.25 / 1.5 s: " + " / ".join(f"{s[min(int(x * RATE_HZ), len(s) - 1), 1]:.3f}" for x in (0.75, 1.0, 1.25, 1.5)))


def run(kind, noise, seed, k):
    seq = simulate(kind, noise_cm=noise, seed=seed)
    b.loom_k = k; b.loom_drive = 0.0; b.reset()
    g = torch.Generator(device=b.dev).manual_seed(seed)
    b.v += torch.rand(b.N, generator=g, device=b.dev) * (b.p.thr - b.p.v_rest)
    sc = LoomScore(); spikes = []
    for i in range(len(seq)):
        b.loom_drive = sc.update(read_hcsr04(seq, i))[1]
        for _ in range(STEP_MS):
            spikes.append(float(b.step(I0)[dn].sum()))
    x = np.array(spikes) / len(dn)
    win = np.convolve(x, np.ones(20), "valid") * 1000 / 20            # Hz over the last 20 ms, per DNp01
    return seq, x, win


out("\n== Steps 3-4: DNp01 through LPLC2 / LC4 current (HYBRID), 5 runs ==")
for k in (20.0, 60.0, 120.0):
    res = {(kind, nz): [run(kind, nz, 1000 + r, k) for r in range(5)] for kind in KINDS for nz in (0.0, 1.0)}
    base_max = max(w.max() for (kind, _), rs in res.items() if kind in ("constant", "empty") for _, _, w in rs)
    theta = max(50.0, 1.3 * base_max)
    out(f"-- k {k:g} mV per unit drive (max drive on loom 0.19 -> {0.19 * k:.1f} mV/step); trigger theta {theta:.0f} Hz "
        f"(largest 20 ms DNp01 rate without approach {base_max:.0f} Hz)")
    for (kind, nz), rs in res.items():
        move = slice(int(0.5 * 1000), None)
        hz = [1000 * x[move].mean() for _, x, _ in rs]
        trig = [(np.argmax(w > theta) + 19) if (w > theta).any() else None for _, _, w in rs]
        d_at = [rs[i][0][min(t // STEP_MS, len(rs[i][0]) - 1)] for i, t in enumerate(trig) if t is not None]
        out(f"  {kind:8s} noise {nz:.0f} cm: DNp01 {np.mean(hz):6.1f} +- {np.std(hz):5.1f} Hz during motion; "
            f"triggered {sum(t is not None for t in trig)}/5"
            + (f", first at {np.median([t for t in trig if t is not None]) / 1000:.2f} s, distance {np.median(d_at):.0f} cm" if d_at else ""))
(OUTPUT_DIR / "hcsr04_loom.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
