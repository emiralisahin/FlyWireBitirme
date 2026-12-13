"""16.44: the VNC gate on DNp01 (16.43: without the VNC, DNp01 L fires on grey). Diagnostic, W on disk unchanged.

Run twice: without and with FLYSIM_NO_VNC=1 (VNC removed in memory); each run simulates 4 stimuli x 5 runs in
one batch and saves outputs/vnc_gate/{on,off}.npz. Once both exist, the analysis writes outputs/vnc_gate/report.txt.
Model: GradedLoom(inh 0.15, LPLC2/LC4 x8) = current default. Timeline as 16.41: 600 ms adapted to the first frame,
200 ms of it recorded, 500 ms stimulus (t = 0 at onset); luminance noise sd 0.02, seed = run, identical in both
settings (same column count), so run i on vs off differ only by the VNC.
Per step and run: DNp01 L / R membrane x and rate (mean over the side's DNp01), synaptic input W r split into
excitatory / inhibitory / from VNC neurons (super_class vnc_*), and the vnc_motor mean rate.
Gate = DNp01 synaptic input (VNC on) - (VNC off), per run (same noise)."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "outputs/vnc_gate"; OUT.mkdir(parents=True, exist_ok=True)
DT, PRE, STIM, RUNS, SD = 5, 40, 100, 5, 0.02
rad = np.linspace(3, 60, STIM)
COND = {"loom +45": lambda k: (None, (45, 0, rad[k])), "loom -45": lambda k: (None, (-45, 0, rad[k])),
        "loom 0": lambda k: (None, (0, 0, rad[k])), "grey": lambda k: (None, None)}
names = list(COND); B = len(names) * RUNS
off = os.environ.get("FLYSIM_NO_VNC") == "1"
tag = "off" if off else "on"
cls = pd.read_csv(ROOT / "data_malecns/classification.csv.gz")
vnc_full = cls.super_class.astype(str).str.startswith("vnc_").to_numpy()
full_of = np.where(~vnc_full)[0] if off else np.arange(len(cls))      # model index -> full (classification) index

if not (OUT / f"{tag}.npz").exists():
    from flysim.dual_brain import GradedLoom
    gl = GradedLoom(warm_steps=120, inh_scale=0.15, lc_scale=8.0); g = gl.g
    assert g.N == len(full_of)
    W = g.WT; crow, colx, val = W.crow_indices(), W.col_indices(), W.values()
    rows = {}
    for s in "LR":   # DNp01 input rows (post x pre): presynaptic index, weight, from-VNC mask, owner neuron
        parts = [(colx[crow[i]:crow[i + 1]], val[crow[i]:crow[i + 1]]) for i in gl.dnp01[s].tolist()]
        c = torch.cat([p[0] for p in parts]); w = torch.cat([p[1] for p in parts]) / len(parts)   # mean over the side's DNp01
        rows[s] = (c, w, torch.as_tensor(vnc_full[full_of[c.cpu().numpy()]], device=g.dev))
    motor = torch.as_tensor(np.where(cls.super_class.astype(str).to_numpy()[full_of] == "vnc_motor")[0], device=g.dev)
    lum_at = lambda k: torch.stack([gl.luminance(*COND[n](k)) for n in names for _ in range(RUNS)], 1)
    gens = [torch.Generator(device=g.dev).manual_seed(r) for r in range(RUNS)]
    noise = lambda: torch.stack([torch.randn(len(gl.az), generator=gens[r], device=g.dev) * SD
                                 for _ in names for r in range(RUNS)], 1)
    T = PRE + STIM
    rec = {k: np.zeros((B, T, 2), np.float32) for k in ("x", "r", "I", "I_exc", "I_inh", "I_vnc")}
    rec["motor"] = np.zeros((B, T), np.float32)
    with torch.no_grad():
        g.reset(B)
        first = lum_at(0)
        for _ in range(gl.warm_steps):
            g.step(g.ext(first))
        for t in range(T):
            r_pre = g.rate()                                   # the rate this step's input is computed from
            for j, s in enumerate("LR"):
                c, w, v = rows[s]; contrib = w[:, None] * r_pre[c]          # (edges, B)
                rec["I"][:, t, j] = contrib.sum(0).cpu().numpy()
                rec["I_exc"][:, t, j] = contrib[w > 0].sum(0).cpu().numpy()
                rec["I_inh"][:, t, j] = contrib[w < 0].sum(0).cpu().numpy()
                rec["I_vnc"][:, t, j] = contrib[v].sum(0).cpu().numpy()
            rec["motor"][:, t] = (r_pre[motor].mean(0).cpu().numpy() if len(motor) else np.nan)
            r = g.step(g.ext(((first if t < PRE else lum_at(t - PRE)) + noise()).clamp(0, 1)))
            for j, s in enumerate("LR"):
                rec["x"][:, t, j] = g.x[gl.dnp01[s]].mean(0).cpu().numpy(); rec["r"][:, t, j] = r[gl.dnp01[s]].mean(0).cpu().numpy()
        # tracing (16.44, budgeted): per-presynaptic-neuron input onto DNp01 at the last recorded step, grey runs
        gi = [names.index("grey") * RUNS + k for k in range(RUNS)]
        trace = {s: (full_of[rows[s][0].cpu().numpy()], (rows[s][1][:, None] * g.rate()[rows[s][0]][:, gi]).mean(1).cpu().numpy()) for s in "LR"}
    assert all(np.isfinite(v).all() for k, v in rec.items() if k != "motor"), "NaN in DNp01 recording"
    np.savez_compressed(OUT / f"{tag}.npz", names=np.array(names), **rec,
                        **{f"trace_{s}_pre": trace[s][0] for s in "LR"}, **{f"trace_{s}_in": trace[s][1] for s in "LR"})
    print("saved", tag, flush=True)

if not all((OUT / f"{k}.npz").exists() for k in ("on", "off")):
    sys.exit(0)
on, of = np.load(OUT / "on.npz"), np.load(OUT / "off.npz")
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
idx = {n: slice(i * RUNS, (i + 1) * RUNS) for i, n in enumerate(names)}
bins = [(-200, -150), (-50, 0)] + [(a, a + 50) for a in range(0, 500, 50)]
bsl = lambda a, b: slice((a + 200) // DT, (b + 200) // DT)
ms = lambda v: f"{v.mean():8.2f}+-{v.std():5.2f}"
out("VNC gate on DNp01 (scripts/vnc_gate.py; outputs/vnc_gate/on.npz, off.npz). 4 stimuli x 5 runs per setting; "
    "values per 50 ms bin, mean +- sd over the 5 runs (each run: mean over the bin). t = 0 at stimulus onset; "
    "bins -200..-150 and -50..0 are pre-onset (adapted first frame). Gate = synaptic input (VNC on) - (VNC off), same run / noise.")
for n in names:
    out(f"\n{n}")
    out(f"  {'bin (ms)':24s} " + " ".join(f"{f'{a}..{b}':>16s}" for a, b in bins))
    for j, s in enumerate("LR"):
        for lab, arr in ((f"x DNp01 {s}, VNC on", on["x"][..., j]), (f"x DNp01 {s}, VNC off", of["x"][..., j]),
                         (f"input {s}, VNC on", on["I"][..., j]), (f"input {s}, VNC off", of["I"][..., j]),
                         (f"  inh {s}, on / off", None),
                         (f"direct VNC input {s}", on["I_vnc"][..., j]),
                         (f"gate {s} (on - off)", on["I"][..., j] - of["I"][..., j])):
            if arr is None:
                out(f"  {lab:24s} " + " ".join(f"{on['I_inh'][idx[n], bsl(a, b), j].mean():7.1f}/{of['I_inh'][idx[n], bsl(a, b), j].mean():<8.1f}" for a, b in bins)); continue
            out(f"  {lab:24s} " + " ".join(ms(arr[idx[n], bsl(a, b)].mean(1)) for a, b in bins))
    out(f"  {'vnc_motor rate, VNC on':24s} " + " ".join(ms(on["motor"][idx[n], bsl(a, b)].mean(1)) for a, b in bins))

out("\nTrigger: first step with DNp01 rate > 0.5 (theta, item 39) and first step with x > 0, per side, from -200 ms; "
    "'pre' = already above at the first recorded step (-200 ms). Per run, ms after onset.")
for n in names[:3]:
    for j, s in enumerate("LR"):
        row = []
        for tagn, d in (("on", on), ("off", of)):
            for key, thr in (("r", 0.5), ("x", 0.0)):
                t = []
                for k in range(RUNS):
                    above = np.flatnonzero(d[key][idx[n]][k, :, j] > thr)
                    t.append("-" if not len(above) else ("pre" if above[0] == 0 else str(above[0] * DT - 200)))
                row.append(f"{tagn} {'rate' if key == 'r' else 'x>0'}: {','.join(t)}")
        out(f"  {n:9s} DNp01 {s}: " + " | ".join(row))

out("\nGate at rest vs during the loom (mean over runs of the per-run mean; sd over runs):")
for j, s in enumerate("LR"):
    gate = on["I"][..., j] - of["I"][..., j]
    for n in names:
        rest, late, early = gate[idx[n], bsl(-200, 0)].mean(1), gate[idx[n], bsl(300, 500)].mean(1), gate[idx[n], bsl(0, 200)].mean(1)
        out(f"  DNp01 {s} {n:9s} pre-onset {ms(rest)}   0-200 ms {ms(early)}   300-500 ms {ms(late)}   change (300-500 minus pre) {ms(late - rest)}")

out("\nTracing (grey, last recorded step): DNp01 presynaptic neurons with the largest |input on - input off| "
    "(presynaptic neurons present in both settings; VNC ones have no 'off' value), by super_class / type:")
tt = pd.read_csv(ROOT / "data_malecns/consolidated_cell_types.csv.gz")
ptype = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(cls.root_id).fillna("?").to_numpy()
for s in "LR":
    a = pd.Series(on[f"trace_{s}_in"], index=on[f"trace_{s}_pre"]).groupby(level=0).sum()
    b = pd.Series(of[f"trace_{s}_in"], index=of[f"trace_{s}_pre"]).groupby(level=0).sum().reindex(a.index).fillna(0)
    d = (a - b).sort_values(key=np.abs, ascending=False)
    out(f"  DNp01 {s}: total on {a.sum():+.2f}, off {b.sum():+.2f}; top 8: " + "; ".join(
        f"{cls.super_class.iloc[i]}/{ptype[i]} {a[i]:+.2f}->{b[i]:+.2f}" for i in d.index[:8]))
(OUT / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
