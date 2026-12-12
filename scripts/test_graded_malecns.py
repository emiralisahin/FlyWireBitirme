"""Graded rate model with fruit-fly-brain's fitted parameters (flysim/graded_brain.py), three networks:
  V  validation: their own optic graph (DSI on optic units only, as their eval_ds.py; looming on optic + pooling
     cells, as their load_model; phototaxis not possible, it has no AOTU019 / DNa)
  M  our MaleCNS W unchanged (data_malecns/W.npz, >= 5 synapses per edge), whole CNS
  M+ our W plus their 2-4-synapse edges between optic-graph units (topology change; diagnostic only)
Rates are rate-model units (r = 10 tanh(relu(x)/10)), not Hz. dt 5 ms.
Direction: drifting grating, wavelength 25 deg, 1.5 Hz, 8 directions, T 120, mean over the last 2/3 (their
eval_ds.py); DSI per T4/T5 subtype x eye against their preferred directions.
Looming: dark disc (lum 0.05) on grey 0.5 at az -45 (left) / +45 (right), el 0, l/v 0.25 s, T 200; recede =
time reverse; translating 12 deg disc sweeping 60 deg; drifting grating; grey (baseline). Scored on frames with
disc radius 8-35 deg (loom / recede) or the last 40% (others), as their trainer. LC4 / LPLC2: top-5 cells and
population mean per eye; DNp01 mean.
Phototaxis: bright disc (lum 1.0, radius 20 deg) on grey at bearing +60 / +20 / -20 / -60 (+ = left, i.e.
az = -bearing), and grey only; T 200, mean over the last 100 steps; AOTU019 / DNa01 / DNa02 left and right.
Deterministic (no noise), so one run per condition. Writes outputs/graded_malecns.txt.
"""
import gc
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.graded_brain import OpticGraph, ffb_graph_brain, malecns_brain

ROOT = Path(__file__).resolve().parent.parent
FFB = ROOT / "data" / "fruit_fly_brain"
STEM, PARAMS = FFB / "optic", FFB / "fitted-params.json"
DEG = math.pi / 180
PD = {"T4a": {"R": 0.0, "L": math.pi}, "T5a": {"R": 0.0, "L": math.pi}, "T4b": {"R": math.pi, "L": 0.0},
      "T5b": {"R": math.pi, "L": 0.0}, "T4c": {"R": math.pi / 2, "L": math.pi / 2}, "T5c": {"R": math.pi / 2, "L": math.pi / 2},
      "T4d": {"R": -math.pi / 2, "L": -math.pi / 2}, "T5d": {"R": -math.pi / 2, "L": -math.pi / 2}}
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))


def side_of(b):
    return np.array([s[:1].upper() for s in b.side])


def run(b, lum):
    """lum (T, C, B) -> rates (T, N, B)? only returns the stacked rates for all steps on GPU as a list."""
    b.reset(lum.shape[2]); rs = []
    with torch.no_grad():
        for t in range(lum.shape[0]):
            rs.append(b.step(b.ext(lum[t])))
    return torch.stack(rs)


def dsi(b):
    az, el = torch.as_tensor(b.col_az, device=b.dev), torch.as_tensor(b.col_el, device=b.dev)
    T = 120; dirs = torch.arange(8, device=b.dev) * (2 * math.pi / 8)
    t = torch.arange(T, device=b.dev) * b.dt
    proj = az[:, None] * torch.cos(dirs)[None] + el[:, None] * torch.sin(dirs)[None]
    lum = 0.5 + 0.5 * torch.sin(2 * math.pi * (proj[None] / (25 * DEG) - 1.5 * t[:, None, None]))
    r = run(b, lum)[T // 3:].mean(0).cpu().numpy()          # (N, 8)
    sd, res = side_of(b), {}
    for st in PD:
        for s in "LR":
            u = np.where((b.types == st) & (sd == s))[0]
            if len(u):
                v = r[u].mean(0); c = np.cos(dirs.cpu().numpy() - PD[st][s])
                res[st + s] = (v[c.argmax()] - v[c.argmin()]) / (v[c.argmax()] + v[c.argmin()] + 1e-6)
    out("  T4/T5 direction index: " + ", ".join(f"{k} {v:+.2f}" for k, v in res.items()) + f"; mean {np.mean(list(res.values())):+.2f}")
    return res


def loom(b, readouts):
    az, el = torch.as_tensor(b.col_az, device=b.dev), torch.as_tensor(b.col_el, device=b.dev)
    T = 200; t = torch.arange(T, device=b.dev) * b.dt; dur = T * b.dt
    kinds = ["loomL", "loomR", "recedeL", "recedeR", "transL", "transR", "grating", "grey"]
    lum = torch.full((T, len(az), len(kinds)), 0.5, device=b.dev)
    score = torch.zeros(T, len(kinds), device=b.dev); score[-int(T * 0.4):] = 1
    dist = lambda a0, e0, a, e: torch.acos((torch.sin(e0) * torch.sin(e) + torch.cos(e0) * torch.cos(e) * torch.cos(a0 - a)).clamp(-1, 1))
    for k, kind in enumerate(kinds):
        if kind == "grating":
            lum[:, :, k] = 0.5 + 0.5 * torch.sin(2 * math.pi * (az[None] / (25 * DEG) - 1.5 * t[:, None])); continue
        if kind == "grey":
            continue
        a0 = torch.tensor((45 if kind.endswith("R") else -45) * DEG, device=b.dev); e0 = torch.tensor(0.0, device=b.dev)
        if kind.startswith("trans"):
            at = a0 + (t / dur - 0.5) * 60 * DEG
            d = dist(at[:, None], e0, az[None], el[None]); rad = torch.full((T,), 12 * DEG, device=b.dev)
        else:
            rad = torch.atan(0.25 / (dur * 1.02 - t).clamp_min(1e-3))
            if kind.startswith("recede"):
                rad = rad.flip(0)
            rad = rad.clamp(2 * DEG, 70 * DEG)
            d = dist(a0, e0, az, el)[None].expand(T, -1)
            score[:, k] = ((rad >= 8 * DEG) & (rad <= 35 * DEG)).float()
        lum[:, :, k] = torch.where(d < rad[:, None], torch.tensor(0.05, device=b.dev), lum[:, :, k])
    r = run(b, lum)
    resp = ((r * score[:, None, :]).sum(0) / score.sum(0)[None]).cpu().numpy()   # (N, kinds)
    sd = side_of(b)
    out("  stimuli: " + ", ".join(kinds))
    for t_, mode in readouts:
        for s in "LR":
            u = np.where((b.types == t_) & (sd == s))[0]
            if not len(u):
                continue
            v = np.sort(resp[u], 0)[-5:].mean(0) if mode == "top5" else resp[u].mean(0)
            ipsi = v[kinds.index("loom" + s)]; worst = max(x for i, x in enumerate(v) if kinds[i] != "loom" + s)
            rec = v[kinds.index("recede" + s)]
            out(f"  {t_}{s} {mode:4s}: " + " ".join(f"{x:7.3f}" for x in v)
                + f" | loom/recede {ipsi / max(rec, 1e-6):.2f}, selectivity vs worst {(ipsi - worst) / (ipsi + worst + 1e-3):+.2f}")


def photo(b):
    az, el = torch.as_tensor(b.col_az, device=b.dev), torch.as_tensor(b.col_el, device=b.dev)
    bears = [60, 20, -20, -60, None]
    lum = torch.full((200, len(az), len(bears)), 0.5, device=b.dev)
    for k, be in enumerate(bears):
        if be is not None:
            d = torch.acos((torch.cos(el) * torch.cos(az - (-be) * DEG)).clamp(-1, 1))
            lum[:, d < 20 * DEG, k] = 1.0
    r = run(b, lum)[100:].mean(0).cpu().numpy()
    sd = side_of(b)
    g = {f"{t}{s}": np.where((b.types == t) & (sd == s))[0] for t in ("AOTU019", "DNa01", "DNa02", "L1", "Tm5a") for s in "LR"}
    for k, be in enumerate(bears):
        v = {n: r[u, k].mean() if len(u) else float("nan") for n, u in g.items()}
        out(f"  bearing {'none' if be is None else f'{be:+d}'}: " + ", ".join(f"{n} {x:.3f}" for n, x in v.items())
            + f"; AOTU019 L-R {v['AOTU019L'] - v['AOTU019R']:+.3f}")


SEL = sys.argv[1:] or ["V", "M", "M+", "Mo", "Mo+"]     # which networks to run
LOOM_RD = [("LPLC2", "top5"), ("LPLC2", "mean"), ("LC4", "top5"), ("LC4", "mean"), ("DNp01", "mean")]
g = OpticGraph(STEM)
if "V" in SEL:
    out("== V: their optic graph, their parameters (validation of this implementation) ==")
    b, _ = ffb_graph_brain(STEM, PARAMS, keep=g.role == g.roles.index("optic"))
    out(f"  optic units {b.N}, edges {b.stats['edges']}, fitted edges {b.stats['fitted_edges']}")
    dsi(b); del b
    pool = (g.role == g.roles.index("input")) | np.char.startswith(g.type.astype(str), "LPi")
    b, _ = ffb_graph_brain(STEM, PARAMS, keep=(g.role == g.roles.index("optic")) | pool | np.isin(g.type, ["LC4", "LPLC2"]))
    loom(b, LOOM_RD[:4]); del b
    b, _ = ffb_graph_brain(STEM, PARAMS)
    out(f"  whole graph ({b.N} units incl. DNp01):"); loom(b, LOOM_RD); del b
gc.collect(); torch.cuda.empty_cache()
for key, name, add, rs in (("M", "M: our MaleCNS W unchanged", False, False), ("M+", "M+: our W + their 2-4 synapse optic edges (diagnostic)", True, False),
                      ("Mo", "Mo: our W restricted to their optic-graph units (no central-brain feedback; diagnostic)", False, True),
                      ("Mo+", "Mo+: Mo plus their 2-4 synapse optic edges (diagnostic)", True, True),
                      ("F", "F: M+ layered, no feedback from outside their graph onto the optic lobe (diagnostic)", True, "ff")):
    if key not in SEL:
        continue
    b = malecns_brain(ROOT / "data_malecns", STEM, PARAMS, add_optic_edges=add, restrict=rs is True, feedforward=rs == "ff")
    out(f"\n== {name} ==")
    out(f"  neurons {b.N}, edges {b.stats['edges']} (added {b.stats['added_edges']}), fitted edges {b.stats['fitted_edges']} "
        f"over {b.stats['fitted_pairs']} type pairs; {b.stats['typed_neurons']} neurons of {b.stats['types']} fitted types; "
        f"removed feedback edges {b.stats.get('removed_feedback_edges', 0)}; homeostat bias on {getattr(b, 'homeostat_types', 0)} pooling types")
    dsi(b); loom(b, LOOM_RD)
    if rs is not True:
        photo(b)
        with torch.no_grad():
            r = run(b, torch.full((200, len(b.col_az), 1), 0.5, device=b.dev))[-1, :, 0].cpu().numpy()
        out(f"  under grey: {np.mean(r > 9):.1%} of all neurons saturated (r > 9 of 10); optic lamina L1-L3 mean "
            f"{r[np.isin(b.types, ['L1', 'L2', 'L3'])].mean():.3f}")
    del b; gc.collect(); torch.cuda.empty_cache()
(ROOT / "outputs" / "malecns").mkdir(parents=True, exist_ok=True)
(ROOT / "outputs" / "malecns" / f"graded_malecns{'' if not sys.argv[1:] else '_' + '_'.join(SEL)}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
