"""Layered graded MaleCNS (malecns_brain(..., add_optic_edges=True, feedforward=True)): DNp01 per eye across loom
positions / speeds and controls. Dark disc (lum 0.05) on grey; loom half-angle atan(l/v / (t_c - t)), t_c = 1.02 s,
T 200 x 5 ms; recede = time reverse; trans = 12 deg disc sweeping 60 deg; grating 25 deg / 1.5 Hz; light = bright
20 deg disc. Reports per stimulus: DNp01 L / R mean rate over the last 40% of the trial, peak, and the first step
with rate > 0.1 (time to contact and disc half-angle there). Deterministic: one run each.
Appends to outputs/malecns/graded_malecns.txt."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.graded_brain import malecns_brain

ROOT = Path(__file__).resolve().parent.parent
FFB = ROOT / "data" / "fruit_fly_brain"
DEG = math.pi / 180
b = malecns_brain(ROOT / "data_malecns", FFB / "optic", FFB / "fitted-params.json", add_optic_edges=True, feedforward=True)
az, el = torch.as_tensor(b.col_az, device=b.dev), torch.as_tensor(b.col_el, device=b.dev)
T = 200; t = torch.arange(T, device=b.dev) * b.dt; tc = T * b.dt * 1.02
dist = lambda a0, e0: torch.acos((math.sin(e0 * DEG) * torch.sin(el) + math.cos(e0 * DEG) * torch.cos(el) * torch.cos(az - a0 * DEG)).clamp(-1, 1))
S = []   # (name, lum (T, C), radius (T,) or None)
for a0, e0, lv in [(-45, 0, .25), (45, 0, .25), (-20, 0, .25), (20, 0, .25), (-70, 0, .25), (70, 0, .25),
                   (-45, 20, .25), (45, -20, .25), (-45, 0, .1), (45, 0, .1), (-45, 0, .4), (45, 0, .4)]:
    rad = torch.atan(lv / (tc - t).clamp_min(1e-3)).clamp(2 * DEG, 70 * DEG)
    for kind, r_ in (("loom", rad), ("recede", rad.flip(0))):
        if kind == "recede" and (e0 != 0 or lv != .25 or abs(a0) != 45):
            continue
        L = torch.where(dist(a0, e0)[None] < r_[:, None], torch.tensor(0.05, device=b.dev), torch.tensor(0.5, device=b.dev))
        S.append((f"{kind} az {a0:+d} el {e0:+d} l/v {lv}", L, r_ if kind == "loom" else None))
for a0 in (-45, 45):
    at = a0 * DEG + (t / (T * b.dt) - 0.5) * 60 * DEG
    d = torch.acos((torch.cos(el)[None] * torch.cos(az[None] - at[:, None])).clamp(-1, 1))
    S.append((f"trans az {a0:+d}", torch.where(d < 12 * DEG, 0.05, 0.5).float(), None))
S.append(("grating", 0.5 + 0.5 * torch.sin(2 * math.pi * (az[None] / (25 * DEG) - 1.5 * t[:, None])), None))
S.append(("grey", torch.full((T, len(az)), 0.5, device=b.dev), None))
for a0 in (-20, 20):
    S.append((f"light az {a0:+d}", torch.where(dist(a0, 0)[None] < 20 * DEG, 1.0, 0.5).float().expand(T, -1), None))
lum = torch.stack([s[1].float() for s in S], 2)
sd = np.array([s[:1].upper() for s in b.side])
u = {s: torch.as_tensor(np.where((b.types == "DNp01") & (sd == s))[0], device=b.dev) for s in "LR"}
b.reset(len(S)); tr = {s: [] for s in "LR"}
with torch.no_grad():
    for i in range(T):
        r = b.step(b.ext(lum[i]))
        for s in "LR":
            tr[s].append(r[u[s]].mean(0))
tr = {s: torch.stack(v).cpu().numpy() for s, v in tr.items()}         # (T, stimuli)
SKIP = 40   # 200 ms
lines = ["\n== layered graded MaleCNS (F): DNp01 per stimulus (rate units, max 10; mean over last 40%; peak and first rate > 0.1 after the first 200 ms) =="]
for k, (name, _, rad) in enumerate(S):
    parts = []
    for s in "LR":
        x = tr[s][:, k]; late = x[SKIP:]                # skip the start-up transient from x = bias
        on = SKIP + int(np.argmax(late > 0.1)) if (late > 0.1).any() else None
        o = "" if on is None else f", onset {tc * 1000 - on * 5:.0f} ms before contact" + (f" at half-angle {float(rad[on]) / DEG:.0f} deg" if rad is not None else f" (t {on * 5} ms)")
        parts.append(f"DNp01{s} {x[-80:].mean():.2f} (peak after transient {late.max():.2f}{o})")
    lines.append(f"  {name:28s} " + "; ".join(parts))
print("\n".join(lines))
with open(ROOT / "outputs" / "malecns" / "graded_malecns.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
