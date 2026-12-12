"""Graded DNp01 latency (GradedLoom, layered MaleCNS network of PROJECT_STATE 16.25). In memory only:
1. inputs onto DNp01 by presynaptic type (weight, and weight x rate under grey and at 300 ms of a loom);
   scale only DNp01's inhibitory input edges by 0.5 / 0.1 / 0.01.
2. DNp01 bias + 5 / 10 / 20 (and larger, to find where it starts firing).
3. predictive term: trigger on the rise of DNp01's own membrane (dx/dt over 25 ms).
4. centred loom: DNp01 L / R input over time, and DNp01 L <-> R edges.
Stimulus: dark disc 3 -> 60 deg half-angle linearly over 500 ms, then held; 600 ms adapted to the first frame.
Escape = DNp01 rate > 0.5 (either side). Writes outputs/graded_dnp01_latency.txt."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.dual_brain import GradedLoom

gl = GradedLoom(warm_steps=120); g = gl.g
T, TL = 140, 100
rad = np.r_[np.linspace(3, 60, TL), np.full(T - TL, 60.0)]
LOOM = {"loom +45": lambda k: (45, 0, rad[k]), "loom -45": lambda k: (-45, 0, rad[k]), "loom 0": lambda k: (0, 0, rad[k])}
FP = {"recede +45": lambda k: (45, 0, rad[::-1][k] if k < TL else 3.0), "static 30 +45": lambda k: (45, 0, 30),
      "translating": lambda k: (-60 + 120 * k / T, 0, 12), "grey": lambda k: None}
D = torch.cat([gl.dnp01["L"], gl.dnp01["R"]]); Dn = D.cpu().numpy()
crow, col, v0 = g.WT.crow_indices().clone(), g.WT.col_indices().clone(), g.WT.values().clone()
c_np, cr_np = col.cpu().numpy(), crow.cpu().numpy()
rows = np.concatenate([np.arange(cr_np[i], cr_np[i + 1]) for i in Dn])        # value slots of DNp01's input edges
row_of = np.concatenate([np.full(cr_np[i + 1] - cr_np[i], i) for i in Dn])
inh = rows[v0.cpu().numpy()[rows] < 0]
bias0 = g.bias.clone()
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))


def setw(scale_inh=1.0):
    v = v0.clone(); v[torch.as_tensor(inh, device=v.device)] *= scale_inh
    g.WT = torch.sparse_csr_tensor(crow, col, v, size=g.WT.shape)


def run(disc, rec=False):
    gl.reset(gl.luminance(None, disc(0))); xs, rs, Rs = [], [], []
    with torch.no_grad():
        for k in range(T):
            (dl, dr), _ = gl.loom_step(gl.luminance(None, disc(k)))
            xs.append([g.x[gl.dnp01[s], 0].mean().item() for s in "LR"]); rs.append(max(dl, dr))
            if rec and k in (0, 60):
                Rs.append(g.rate()[:, 0].clone())
    return np.array(xs), np.array(rs), Rs


def first(rs, th=0.5):
    h = np.where(rs > th)[0]; return None if not len(h) else h[0]


def row(tag):
    cells = []
    for n, f in LOOM.items():
        k = first(run(f)[1]); cells.append(f"{n}: " + ("-" if k is None else f"{k * 5} ms ({rad[k]:.0f} deg)"))
    fps = [n for n, f in FP.items() if first(run(f)[1]) is not None]
    out(f"  {tag:24s}: " + "; ".join(cells) + f" | false positives: {', '.join(fps) or 'none'}")


# 1. inputs by type
_, _, Rs = run(LOOM["loom +45"], rec=True)
vv = v0.cpu().numpy()[rows]; pre = c_np[rows]; ty = g.types[pre]
out("== 1. inputs onto DNp01 (L+R) by presynaptic type: summed weight | weight x rate under grey (t 0) | at 300 ms of loom +45 (disc 37 deg) ==")
agg = {}
for t, w, p in zip(ty, vv, pre):
    a = agg.setdefault(t, [0.0, 0.0, 0.0]); a[0] += w; a[1] += w * Rs[0][p].item(); a[2] += w * Rs[1][p].item()
for t, (w, c0, c1) in sorted(agg.items(), key=lambda kv: kv[1][1])[:12]:
    out(f"  {t:12s} weight {w:+8.2f} | grey {c0:+8.1f} | loom {c1:+8.1f}")
tot = lambda i: sum(a[i] for a in agg.values())
out(f"  total ({len(rows)} edges, {len(inh)} inhibitory): weight {tot(0):+.1f} | grey {tot(1):+.1f} | loom 300 ms {tot(2):+.1f}; "
    f"excitatory part: grey {sum(a[1] for a in agg.values() if a[1] > 0):+.1f}, loom {sum(a[2] for a in agg.values() if a[2] > 0):+.1f}")
out("\n== latency (rate > 0.5) ==")
row("baseline")
for s in (0.5, 0.1, 0.01, 0.0):
    setw(s); row(f"inhibition x {s}")
setw(1.0)
for b in (5, 10, 20, 100, 200, 300):
    g.bias.copy_(bias0); g.bias[D] += b; row(f"bias +{b}")
g.bias.copy_(bias0)
# 3. predictive term on DNp01's own membrane
out("\n== 3. predictive: dx/dt of DNp01 membrane over 25 ms (5 steps), max over L/R ==")
traces = {n: run(f)[0] for n, f in {**LOOM, **FP}.items()}
dx = {n: (x[5:] - x[:-5]).max(1) for n, x in traces.items()}
fp_max = max(d.max() for n, d in dx.items() if n in FP)
out(f"  largest 25 ms rise for non-loom stimuli: {fp_max:.1f} (" + ", ".join(f"{n} {dx[n].max():.1f}" for n in FP) + ")")
for th in (fp_max * 1.1, fp_max * 1.5):
    cells = []
    for n in LOOM:
        h = np.where(dx[n] > th)[0]; cells.append(f"{n}: " + ("-" if not len(h) else f"{(h[0] + 5) * 5} ms ({rad[h[0] + 5]:.0f} deg)"))
    out(f"  rise > {th:.1f}: " + "; ".join(cells))
# 4. centred loom
out("\n== 4. centred loom: DNp01 L / R membrane every 50 ms, and L <-> R edges ==")
x0 = traces["loom 0"]
out("  L: " + " ".join(f"{v:.0f}" for v in x0[::10, 0])); out("  R: " + " ".join(f"{v:.0f}" for v in x0[::10, 1]))
for s in "LR":
    out(f"  loom {'+45' if s == 'R' else '-45'} DNp01{s}: " + " ".join(f"{v:.0f}" for v in traces['loom +45' if s == 'R' else 'loom -45'][::10, 'LR'.index(s)]))
lr = [(g.types[c_np[j]], vv_) for j, vv_ in zip(rows, v0.cpu().numpy()[rows]) if c_np[j] in Dn]
out(f"  DNp01 -> DNp01 edges: {len(lr)} (summed weight {sum(w for _, w in lr):+.3f})")
(OUTPUT_DIR / "graded_dnp01_latency.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
