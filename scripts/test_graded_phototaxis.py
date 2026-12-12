"""Graded MaleCNS phototaxis (flysim.graded_brain.malecns_brain): light enters the lamina (L1-L3, fruit-fly-brain's
input; its columns equal Janelia's for 1,762 of 1,763 L1) and optionally R7 / R8 directly (Janelia columns; ext =
gain x photoreceptor rate). Networks: M (our W unchanged) and F (layered: + their 2-4-synapse optic edges, no
feedback onto the optic lobe except from R7 / R8). Bright 20 deg disc (lum 1.0) on grey 0.5 at bearing +60 / +20 /
-20 / -60 (+ = left, az = -bearing) and grey; T 200 x 5 ms; mean rate and membrane x over steps 100-200.
Rates are model units (max 10). Appends to outputs/malecns/graded_phototaxis.txt."""
import gc
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.graded_brain import malecns_brain

ROOT = Path(__file__).resolve().parent.parent
FFB = ROOT / "data" / "fruit_fly_brain"
XL = ROOT / "data" / "optic-column-type-assignments-v1.0.xlsx"
DEG = math.pi / 180
BEAR = [60, 20, -20, -60, None]
READ = ["R7", "R8", "L1", "Tm5a", "Tm5c", "Dm8a", "Dm8b", "LC10a", "AOTU019", "DNa01", "DNa02"]
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
for net, ff in (("M (W unchanged)", False), ("F (layered)", True)):
    for gain in (0.0, 1.0, 5.0):
        b = malecns_brain(ROOT / "data_malecns", FFB / "optic", FFB / "fitted-params.json", add_optic_edges=ff,
                          feedforward=ff, r78_xlsx=XL if gain else None, r78_gain=gain)
        az, el = torch.as_tensor(b.col_az, device=b.dev), torch.as_tensor(b.col_el, device=b.dev)
        lum = torch.full((200, len(az), len(BEAR)), 0.5, device=b.dev)
        for k, be in enumerate(BEAR):
            if be is not None:
                lum[:, torch.acos((torch.cos(el) * torch.cos(az + be * DEG)).clamp(-1, 1)) < 20 * DEG, k] = 1.0
        b.reset(len(BEAR)); xs, rs = [], []
        with torch.no_grad():
            for i in range(200):
                r = b.step(b.ext(lum[i]))
                if i >= 100:
                    xs.append(b.x.clone()); rs.append(r)
        x = torch.stack(xs).mean(0).cpu().numpy(); r = torch.stack(rs).mean(0).cpu().numpy()
        sd = np.array([s[:1].upper() for s in b.side])
        out(f"\n== {net}, R7/R8 drive gain {gain:g} ({b.stats.get('r78_driven', 0)} R7/R8 driven) ==")
        for ty in READ:
            for s in "LR":
                u = np.where((b.types == ty) & (sd == s))[0]
                if len(u):
                    out(f"  {ty:7s}{s} ({len(u):4d}): rate " + " ".join(f"{v:6.3f}" for v in r[u].mean(0))
                        + " | x " + " ".join(f"{v:+8.2f}" for v in x[u].mean(0)))
        a = {s: r[np.where((b.types == "AOTU019") & (sd == s))[0]].mean(0) for s in "LR"}
        out("  AOTU019 L-R by bearing (+60 +20 -20 -60 none): " + " ".join(f"{v:+.3f}" for v in a["L"] - a["R"]))
        del b; gc.collect(); torch.cuda.empty_cache()
(ROOT / "outputs" / "malecns" / "graded_phototaxis.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
