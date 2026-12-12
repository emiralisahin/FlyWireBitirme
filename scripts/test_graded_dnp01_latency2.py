"""Follow-up to test_graded_dnp01_latency.py (reuses its setup: stimuli, run(), first(), row()):
1. inhibition scales 0.13 / 0.12; 2. inhibition x 0.15 with DNp01's excitatory LPLC2 / LC4 input edges x 1.5 / 2
(and all excitatory inputs x 1.5 / 2, for comparison); 3. centred loom: trigger on max(L, R) rate (the current rule)
vs on L + R rate. Appends to outputs/graded_dnp01_latency.txt."""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
src = (HERE / "test_graded_dnp01_latency.py").read_text(encoding="utf-8")
ns = {"__file__": str(HERE / "test_graded_dnp01_latency.py"), "__name__": "setup"}
exec(compile(src[:src.index("# 1. inputs by type")], "setup", "exec"), ns)
g, rows, v0, c_np, out, row, run, rad = (ns[k] for k in ("g", "rows", "v0", "c_np", "out", "row", "run", "rad"))
crow, col = ns["crow"], ns["col"]
vv = v0.cpu().numpy()[rows]; pty = g.types[c_np[rows]]
inh = rows[vv < 0]; lc = rows[(vv > 0) & np.isin(pty, ["LPLC2", "LC4"])]; exc = rows[vv > 0]
out(f"\n== follow-up: DNp01 excitatory inputs: {len(exc)} edges (summed weight {vv[vv > 0].sum():+.1f}); "
    f"from LPLC2/LC4: {len(lc)} edges (summed weight {v0.cpu().numpy()[lc].sum():+.2f}) ==")


def setw(s_inh, s_exc=1.0, which=None):
    v = v0.clone(); v[torch.as_tensor(inh, device=v.device)] *= s_inh
    if which is not None and len(which):
        v[torch.as_tensor(which, device=v.device)] *= s_exc
    g.WT = torch.sparse_csr_tensor(crow, col, v, size=g.WT.shape)


ns["setw"] = setw
for s in (0.13, 0.12):
    setw(s); row(f"inhibition x {s}")
for e in (1.5, 2.0):
    setw(0.15, e, lc); row(f"inh 0.15, LPLC2/LC4 x {e}")
for e in (1.5, 2.0):
    setw(0.15, e, exc); row(f"inh 0.15, all exc x {e}")
setw(0.15)
_, r_max, _ = run(ns["LOOM"]["loom 0"])
gl = ns["gl"]; gl.reset(gl.luminance(None, ns["LOOM"]["loom 0"](0))); s = []
with torch.no_grad():
    for k in range(ns["T"]):
        (dl, dr), _ = gl.loom_step(gl.luminance(None, ns["LOOM"]["loom 0"](k))); s.append(dl + dr)
s = np.array(s)
f = lambda v: "-" if not (v > 0.5).any() else f"{np.argmax(v > 0.5) * 5} ms ({rad[np.argmax(v > 0.5)]:.0f} deg)"
out(f"  centred loom, inh 0.15: max(L, R) > 0.5: {f(r_max)}; L + R > 0.5: {f(s)}")
(ns["OUTPUT_DIR"] / "graded_dnp01_latency.txt").open("a", encoding="utf-8").write("\n".join(ns["lines"]) + "\n")
