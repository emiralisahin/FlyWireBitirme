"""Layered graded MaleCNS (flysim.graded_brain.malecns_brain(..., add_optic_edges=True, feedforward=True)):
membrane x (not rate) of AOTU019 / DNa01 / DNa02 / DNp01, steady state (mean of steps 100-200, 5 ms each), to see
whether a light-side or loom signal reaches them below threshold (r = 0 for x <= 0). Also LC4 / LPLC2 rate and x.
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
T = 200; t = torch.arange(T, device=b.dev) * b.dt
conds = ["grey", "light +20 (left)", "light -20 (right)", "loom left", "loom right", "recede left"]
lum = torch.full((T, len(az), len(conds)), 0.5, device=b.dev)
for k, c in enumerate(conds):
    if c.startswith("light"):
        a0 = (-20 if "+20" in c else 20) * DEG
        lum[:, torch.acos((torch.cos(el) * torch.cos(az - a0)).clamp(-1, 1)) < 20 * DEG, k] = 1.0
    elif c != "grey":
        a0 = (-45 if "left" in c else 45) * DEG
        rad = torch.atan(0.25 / (T * b.dt * 1.02 - t).clamp_min(1e-3))
        rad = (rad.flip(0) if c.startswith("recede") else rad).clamp(2 * DEG, 70 * DEG)
        d = torch.acos((torch.cos(el) * torch.cos(az - a0)).clamp(-1, 1))
        lum[:, :, k] = torch.where(d[None] < rad[:, None], torch.tensor(0.05, device=b.dev), lum[:, :, k])
b.reset(len(conds)); xs, rs = [], []
with torch.no_grad():
    for i in range(T):
        r = b.step(b.ext(lum[i]))
        if i >= 100:
            xs.append(b.x.clone()); rs.append(r)
x = torch.stack(xs).mean(0).cpu().numpy(); r = torch.stack(rs).mean(0).cpu().numpy()
sd = np.array([s[:1].upper() for s in b.side])
lines = ["\n== layered graded MaleCNS (F): membrane x and rate, mean of steps 100-200 =="]
lines.append("  conditions: " + ", ".join(conds))
for ty in ("AOTU019", "DNa01", "DNa02", "DNp01", "LC4", "LPLC2"):
    for s in "LR":
        u = np.where((b.types == ty) & (sd == s))[0]
        if len(u):
            lines.append(f"  {ty}{s} ({len(u)}): x " + " ".join(f"{v:+.3f}" for v in x[u].mean(0))
                         + " | r " + " ".join(f"{v:.3f}" for v in r[u].mean(0)))
print("\n".join(lines))
with open(ROOT / "outputs" / "malecns" / "graded_malecns.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
