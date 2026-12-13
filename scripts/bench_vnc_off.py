"""16.43: graded step time, GPU memory and DNp01 input of GradedLoom (inh 0.15, LPLC2/LC4 x8), with the VNC
(default) or without it (FLYSIM_NO_VNC=1, in memory). Appends one block to outputs/clearance/vnc_off/bench.txt."""
import os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from flysim.dual_brain import GradedLoom

off = os.environ.get("FLYSIM_NO_VNC") == "1"
torch.cuda.reset_peak_memory_stats()
t0 = time.time(); gl = GradedLoom(warm_steps=120, inh_scale=0.15, lc_scale=8.0); g = gl.g; build = time.time() - t0
torch.cuda.synchronize(); mem_model = torch.cuda.memory_allocated() / 2**20
grey = gl.luminance(None, None)[:, None]
with torch.no_grad():
    g.reset(1)
    for _ in range(50): g.step(g.ext(grey))          # warm-up (kernels, caches)
    torch.cuda.synchronize(); t0 = time.time()
    for _ in range(1000): g.step(g.ext(grey))
    torch.cuda.synchronize(); step_ms = (time.time() - t0)   # 1000 steps -> ms per step
    r = g.step(g.ext(grey))
peak = torch.cuda.max_memory_allocated() / 2**20
# DNp01 inputs (rows of W.T = postsynaptic), by presynaptic super_class; VNC-on model only (full indices)
lines = [f"{'VNC off (FLYSIM_NO_VNC=1)' if off else 'VNC on (default)'}: N {g.N}, edges {g.WT._nnz()}, "
         f"build {build:.1f} s, step {step_ms:.3f} ms (batch 1, mean of 1000), GPU memory after build {mem_model:.0f} MiB, "
         f"peak {peak:.0f} MiB; stats {g.stats}; NaN in rates: {bool(torch.isnan(r).any())}; "
         f"active (rate > 0.01) on grey: {int((r > 0.01).sum())}"]
if not off:
    sc = pd.read_csv(ROOT / "data_malecns/classification.csv.gz").super_class.astype(str).to_numpy()
    W = g.WT; crow, col, v = W.crow_indices().cpu().numpy(), W.col_indices().cpu().numpy(), W.values().cpu().numpy()
    for s in "LR":
        i = int(gl.dnp01[s][0]); c, w = col[crow[i]:crow[i + 1]], v[crow[i]:crow[i + 1]]
        vnc = np.char.startswith(sc[c].astype(str), "vnc_")
        lines.append(f"  DNp01 {s}: {len(c)} input edges, summed weight {w.sum():+.2f} (exc {w[w > 0].sum():+.2f}, inh {w[w < 0].sum():+.2f}); "
                     f"from VNC: {vnc.sum()} edges, {w[vnc].sum():+.2f}; VNC-presynaptic rate on grey {float(r[torch.as_tensor(c[vnc], device=r.device)].sum()) if vnc.any() else 0:.3f}")
print("\n".join(lines))
with open(ROOT / "outputs/clearance/vnc_off/bench.txt", "a", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
