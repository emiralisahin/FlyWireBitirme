"""Looming through the connectome: Phase 1 (stock LIF) and Phase 2 (Reichardt T4/T5).

Writes outputs/looming_brain_diagnostic.txt. Does not change W or any demo.
Stimuli are drawn in each eye's column space (see flysim/looming_brain.py):
  baseline  : uniform bright, 300 ms
  loom      : dark disc centred on each eye, radius 3 -> 60 deg over 500 ms
              (constant-speed approach, angle = atan(R / (d0 - v t)))
  recede    : the same disc played backwards (radius 60 -> 3 deg)
  bar +/-   : 10 deg dark bar sweeping at 100 deg/s along the mean T4a
              preferred direction, then the opposite way (direction selectivity)
"""
import sys
import numpy as np
import scipy.sparse as sp
import torch

from flysim.brain import LIFBrain
from flysim.config import DATA_DIR, OUTPUT_DIR
from flysim.looming_brain import GROUPS, ColumnModel, LoomingBrain, bar, disc

T_LOOM = 500


def loom_radius(t_ms, r0=3.0, r1=60.0, T=T_LOOM):
    # constant-speed approach: tan(r) = R / (d0 - v t), fitted to r(0)=r0, r(T)=r1
    a, b = 1 / np.tan(np.radians(r0)), 1 / np.tan(np.radians(r1))
    return np.degrees(np.arctan(1 / (a + (b - a) * t_ms / T)))


def run(lb, stim_at, T, warm=100):
    """Rates (Hz) per group over T ms after `warm` ms of the stimulus's first frame
    (so a receding disc does not start with a sudden 60 deg OFF flash)."""
    lb.reset()
    first = stim_at(0)
    for _ in range(warm):
        lb.step(first)
    cnt = {g: 0.0 for g in GROUPS}
    dn_t = []
    for t in range(T):
        s = lb.step(stim_at(t))
        for g, ix in lb.groups.items():
            cnt[g] += float(s[ix].sum())
        dn_t.append(lb.dn_hist[-1])
    rates = {g: 1000 * cnt[g] / (T * max(len(lb.groups[g]), 1)) for g in GROUPS}
    dn = np.array(dn_t)
    onset = int(np.argmax(dn > 0)) if dn.any() else None
    bins = 1000 * dn[: T // 100 * 100].reshape(-1, 100).mean(1) / 2   # Hz per DNp01, 100 ms bins
    return rates, onset, bins


def protocol(lb, cm):
    pd_a = cm.ds_pd[cm.type_of[cm.ds_idx] == "T4a"].mean(0)
    pd_a /= np.linalg.norm(pd_a)
    sweep = lambda sgn: (lambda t: bar(sgn * (-60 + 0.1 * t), axis=pd_a))
    out = {}
    out["baseline"] = run(lb, lambda t: (lambda xy, s: np.ones(len(xy), np.float32)), 300)
    out["loom"] = run(lb, lambda t: disc((0, 0), loom_radius(t)), T_LOOM)
    out["recede"] = run(lb, lambda t: disc((0, 0), loom_radius(T_LOOM - 1 - t)), T_LOOM)
    out["bar +a"] = run(lb, sweep(+1), 1200)
    out["bar -a"] = run(lb, sweep(-1), 1200)
    return out


def table(res, out):
    conds = list(res)
    out("  group   " + "".join(f"{c:>10s}" for c in conds))
    for g in GROUPS:
        out(f"  {g:7s} " + "".join(f"{res[c][0][g]:10.1f}" for c in conds))
    out("  DNp01 first spike (ms after stimulus start): "
        + ", ".join(f"{c} {res[c][1]}" for c in conds))
    for c in ("loom", "recede"):
        out(f"  DNp01 Hz per 100 ms, {c}: " + " ".join(f"{x:5.1f}" for x in res[c][2]))
    dsi = lambda g, sgn: (res["bar +a"][0][g] - res["bar -a"][0][g]) * sgn / max(
        res["bar +a"][0][g] + res["bar -a"][0][g], 1e-9)
    out("  direction index along T4a axis (+1 = prefers its own PD): "
        f"T4a {dsi('T4a', 1):+.2f}, T4b {dsi('T4b', -1):+.2f}, "
        f"T5a {dsi('T5a', 1):+.2f}, T5b {dsi('T5b', -1):+.2f}")
    loom, rec = res["loom"][0], res["recede"][0]
    out("  loom / recede ratio: " + ", ".join(
        f"{g} {loom[g] / max(rec[g], 1e-9):.2f}" for g in ("LC4", "LPLC2", "DNp01")))


def connectivity(cm, out):
    W = sp.load_npz(DATA_DIR / "W.npz").tocsr()
    ty = cm.type_of
    def total(pre_types, post_types):
        pre = np.isin(ty, pre_types)
        post = np.isin(ty, post_types)
        sub = W[pre][:, post]
        return int(sub.data[sub.data > 0].sum()), int(-sub.data[sub.data < 0].sum())
    for pre in (T4_ALL := ["T4a", "T4b", "T4c", "T4d"], T5_ALL := ["T5a", "T5b", "T5c", "T5d"]):
        for post in ("LC4", "LPLC2"):
            e, i = total(pre, [post])
            out(f"  {pre[0][:2]} -> {post}: +{e} / -{i} synapses")
    for pre in ("LC4", "LPLC2"):
        e, i = total([pre], ["DNp01"])
        out(f"  {pre} -> DNp01: +{e} / -{i}")
    dn = np.where(ty == "DNp01")[0]
    Wc = W.tocsc()
    for j in dn:
        col = Wc[:, j]
        out(f"  DNp01 {cm.side_of[j]}: all inputs +{col.data[col.data > 0].sum():.0f} / "
            f"-{-col.data[col.data < 0].sum():.0f} synapses from {col.nnz} neurons")
    out("  TTMn: not in FlyWire (brain only); see BANC check in PROJECT_STATE section 11."
        " FlyGym has no muscle model, so DNp01 itself is the readout.")


def main():
    lines = []
    out = lambda s="": (lines.append(s), print(s, flush=True))
    brain = LIFBrain()
    cm = ColumnModel(brain)
    n = lambda g: int((cm.type_of == g).sum())
    out("Neuron counts: " + ", ".join(f"{g} {n(g)}" for g in GROUPS))
    out(f"Columnar T4/T5 with a connectome-derived preferred direction: {len(cm.ds_idx)}")
    out(f"Photoreceptor inputs placed in column space: {len(cm.pr_idx)}\n")
    out("== Connectivity (W, signed synapse counts) ==")
    connectivity(cm, out)

    out("\n== Phase 1: stock LIF (photoreceptor drive only), rates in Hz ==")
    res = protocol(LoomingBrain(brain, cm, reichardt=False), cm)
    table(res, out)

    gains = [float(g) for g in sys.argv[1:]] or [30.0, 60.0, 120.0]
    for g in gains:
        out(f"\n== Phase 2: Reichardt T4/T5 input, ds_gain {g} (tau_delay 30 ms) ==")
        res = protocol(LoomingBrain(brain, cm, reichardt=True, ds_gain=g), cm)
        table(res, out)

    (OUTPUT_DIR / "looming_brain_diagnostic.txt").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
