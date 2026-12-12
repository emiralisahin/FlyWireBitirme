"""Test 1: LPLC2/LC4-driven looming with a 2 Hz DNp01 threshold (Duckophila-style HYBRID).
Test 2: the EPG -> PFL3 -> DNa02 route under the phototaxis stimulus.
Each under three neuron models: A current-based point neuron (default), B conductance
point neuron (single tau, E_exc 0, E_inh -70), C conductance + two-compartment
decision neurons (soma_frac 0.3, g_c 1.0). W unchanged.
Writes outputs/duckophila_pfl3_results.txt.

Test 1 drive: the project's radial front-end (flysim/looming_radial.py, as in the
demos) sees the stimulus as 72 azimuth columns, updated every 5 ms; its expansion
signal m becomes a current min(5 * m, 12) into every LC4 and LPLC2 neuron (the
demos' x5 / cap 12 mapping, with m in place of cum / threshold). The loom/recede
selectivity therefore comes from the Python front-end; the brain carries it to DNp01.
Detection: a DNp01 neuron at >= 2 Hz over the 500 ms window, i.e. >= 1 spike.
Runs start from random membrane voltages (uniform rest..threshold, seed 1000 + run).
"""
import gc
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from flysim.brain import LIFBrain
from flysim.config import DATA_DIR, OUTPUT_DIR, WARMUP_STEPS
from flysim.looming import ring_columns
from flysim.looming_radial import RadialLoomingFrontEnd
from flysim.retinotopy import Retinotopy, _parse_pos
from scripts.looming_brain_diagnostic import loom_radius

N_RUNS, T, FE_DT = 5, 500, 5
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))

cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
t = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
TY = pd.Series(t["primary_type"].values, index=t["root_id"]).reindex(cls["root_id"]).fillna("").values
SIDE = cls["side"].fillna("?").values
ix = lambda g, s=None: np.where((TY == g) & ((SIDE == s) if s else True))[0]
DNP01, LC = ix("DNp01"), np.concatenate([ix("LC4"), ix("LPLC2")])
DNA = np.concatenate([ix("DNa01"), ix("DNa02")])
coords = pd.read_csv(DATA_DIR / "coordinates.csv.gz").drop_duplicates("root_id")
EPG = ix("EPG")
epg_x = np.array([_parse_pos(s)[0] for s in
                  coords.set_index("root_id").reindex(cls["root_id"].values[EPG])["position"]], float)


def make_brain(model):
    if model == "A":
        return LIFBrain()
    b = LIFBrain(conductance_idx=np.arange(len(cls)))
    if model == "C":
        b.set_decision_neurons(np.concatenate([DNP01, DNA]), two_compartment=True, g_c=1.0, soma_frac=0.3)
    return b


def seeded_reset(b, seed):
    b.reset()
    g = torch.Generator(device=b.dev).manual_seed(seed)
    b.v += torch.rand(b.N, generator=g, device=b.dev) * (b.p.thr - b.p.v_rest)


def column_stim(cond, k):
    """Front-end input (72 columns) for update k (every 5 ms)."""
    tm = k * FE_DT
    if cond == "baseline":
        return np.zeros(72)
    if cond == "loom":
        return ring_columns(np.radians(loom_radius(tm)), 0.0)
    if cond == "recede":
        return ring_columns(np.radians(loom_radius(T - 1 - tm)), 0.0)
    return ring_columns(np.radians(5.0), np.radians(-60 + 120 * tm / T))   # bar: 10 deg object sweeping


def test1_run(b, cond, seed):
    I0 = torch.zeros(b.N, device=b.dev)
    I0[b.inL] = b.p.base_current; I0[b.inR] = b.p.base_current
    lc = torch.as_tensor(LC, device=b.dev)
    dn = torch.as_tensor(DNP01, device=b.dev)
    fe = RadialLoomingFrontEnd(dt_ms=FE_DT)
    seeded_reset(b, seed)
    for _ in range(100):                               # warm-up, no object
        b.step(I0)
    cnt = torch.zeros(len(DNP01), device=b.dev)
    peak = 0.0
    for k in range(T // FE_DT):
        m = fe.update(column_stim(cond, k))["m"]
        lc_i = min(5.0 * m, 12.0)
        peak = max(peak, lc_i)
        I = I0.clone(); I[lc] += lc_i
        for _ in range(FE_DT):
            cnt += b.step(I)[dn]
    assert torch.isfinite(b.v).all(), "NaN"
    return cnt.cpu().numpy(), peak


def test2(b):
    retino = Retinotopy(b)
    p = b.p
    res = {}
    for bear in (60.0, 20.0, -20.0, -60.0, None):
        if bear is None:
            I = torch.zeros(b.N, device=b.dev); I[b.inL] = p.base_current; I[b.inR] = p.base_current
        else:
            I = retino.current(np.radians(bear))
        seeded_reset(b, 1000)
        for _ in range(WARMUP_STEPS):
            b.step(I)
        r = torch.zeros(b.N, device=b.dev)
        for _ in range(p.snapshot_steps):
            r += b.step(I)
        r = (1000 * r / p.snapshot_steps).cpu().numpy()
        assert np.isfinite(b.v.cpu().numpy()).all(), "NaN"
        lr = lambda g: (r[ix(g, "left")].mean(), r[ix(g, "right")].mean())
        w = r[EPG]
        res[bear] = dict(epg=lr("EPG"), pfl3=lr("PFL3"), dna02=lr("DNa02"),
                         epg_x=float((w * epg_x).sum() / w.sum()) if w.sum() else np.nan)
    return res


def sign_ok(vals):
    """vals: push-pull at +60, +20, -20, -60. Consistent sign split (either polarity)."""
    s = np.sign(vals)
    return bool(s[0] == s[1] != 0 and s[2] == s[3] == -s[0])


# ---------------- Test 2a: route in W -------------------------------------
W = sp.load_npz(DATA_DIR / "W.npz").tocsr()
out("== Test 2a: EPG -> PFL3 -> DNa route in W ==")
for g in ("EPG", "PFL3", "DNa02", "DNa01"):
    out(f"  {g}: {len(ix(g))} neurons ({len(ix(g, 'left'))} left, {len(ix(g, 'right'))} right)")
for a, b_ in (("EPG", "PFL3"), ("PFL3", "DNa02"), ("PFL3", "DNa01")):
    s = W[ix(a)][:, ix(b_)]
    out(f"  {a} -> {b_}: +{int(s.data[s.data > 0].sum())} / {int(s.data[s.data < 0].sum())} synapses, {s.nnz} pairs")
del W

names = {"A": "current-based point neuron", "B": "conductance point neuron",
         "C": "conductance + two-compartment decision neurons"}
t1, t2 = {}, {}
for model in "ABC":
    b = make_brain(model)
    out(f"\n== Model {model}: {names[model]} ==")
    out("  Test 1 (HYBRID: LPLC2/LC4-driven looming, 2 Hz DNp01 threshold), DNp01 spikes per run [L, R]:")
    det = {}
    for cond in ("baseline", "loom", "recede", "bar"):
        hits, counts = [], []
        for k in range(N_RUNS):
            c, peak = test1_run(b, cond, 1000 + k)
            counts.append(c.astype(int).tolist())
            hits.append(bool((1000 * c / T >= 2.0).any()))
        det[cond] = np.mean(hits)
        out(f"    {cond:8s} detected {sum(hits)}/{N_RUNS}   spikes {counts}   peak LC current {peak:.1f}")
    t1[model] = det
    out("  Test 2b (light; single pass, seed 1000): L / R Hz and push-pull L - R")
    res = test2(b)
    for bear, d in res.items():
        lab = "no light" if bear is None else f"{bear:+.0f} deg"
        out(f"    {lab:9s} EPG {d['epg'][0]:6.1f}/{d['epg'][1]:6.1f} ({d['epg'][0] - d['epg'][1]:+6.1f}), "
            f"centroid x {d['epg_x']:.0f}   PFL3 {d['pfl3'][0]:6.1f}/{d['pfl3'][1]:6.1f} "
            f"({d['pfl3'][0] - d['pfl3'][1]:+6.1f})   DNa02 {d['dna02'][0]:6.1f}/{d['dna02'][1]:6.1f} "
            f"({d['dna02'][0] - d['dna02'][1]:+6.1f})")
    bs = (60.0, 20.0, -20.0, -60.0)
    ok = {k: sign_ok([res[x][k][0] - res[x][k][1] for x in bs]) for k in ("epg", "pfl3", "dna02")}
    ok["epg_x"] = sign_ok([res[x]["epg_x"] - res[None]["epg_x"] for x in bs])
    t2[model] = ok
    out(f"    follows the light's side at all 4 bearings: EPG L-R {ok['epg']}, EPG centroid shift "
        f"{ok['epg_x']}, PFL3 {ok['pfl3']}, DNa02 {ok['dna02']}")
    del b; gc.collect(); torch.cuda.empty_cache()

out("\n== Summary ==")
out("  Test 1 (hybrid): model  loom detected  recede detected  baseline false positive  bar detected")
for m, d in t1.items():
    out(f"    {m}  {d['loom']:.0%}  {d['recede']:.0%}  {d['baseline']:.0%}  {d['bar']:.0%}")
out("  Test 2b: model  EPG L-R  EPG centroid  PFL3  DNa02 (sign follows the light at all 4 bearings)")
for m, d in t2.items():
    out(f"    {m}  {d['epg']}  {d['epg_x']}  {d['pfl3']}  {d['dna02']}")
(OUTPUT_DIR / "duckophila_pfl3_results.txt").write_text("\n".join(lines), encoding="utf-8")
