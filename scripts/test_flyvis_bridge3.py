"""flyvis bridge, part 3: clean loom / recede stimuli and a T4/T5 polarity check (W topology unchanged).

Clean stimuli: every stimulus is held still on its OWN first frame for 300 ms before it moves (no
sudden appearance: the receding disc is already present and adapted to at 60 deg; the loom starts
from an adapted 3 deg disc), in a hard-edged and a soft-edged version (raised-cosine edge 5 deg wide).
The original stimuli (300 ms bright background, then the stimulus) are kept as reference.
Step 1 (flyvis alone): change of mean relu(v) of all T4 and of all T5 cells from the end of the
still period, and the ideal radial readout of scripts/test_flyvis_radial.py (diagnostic only).
Step 2/3 (bridge, setup of scripts/test_flyvis_bridge2.py): baseline-subtracted bridge, K 300,
deterministic spikes, the change measured from the end of each stimulus's own still period, LPLC2
inhibitory inputs x 0.01; normal polarity and, as a NON-biological diagnostic, T4 <-> T5 swapped.
Test 2: baseline / loom / recede / bar, 500 ms window, 5 runs. Writes outputs/flyvis_bridge3.txt.
"""
import gc
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.looming_brain import bar
from scripts.looming_brain_diagnostic import loom_radius
from scripts import test_flyvis_bridge2 as B2
from scripts.test_lc_drive import CONDS, T

f, fxy, TY = B2.f, B2.fxy, B2.TY
lines = []
out = lambda s="": (lines.append(s), print(s, flush=True))
ONES = lambda p, s: np.ones(len(p), np.float32)


def disc_soft(R, w):
    def g(p, s):
        r = np.hypot(p[:, 0], p[:, 1])
        if w == 0:
            return np.where(r <= R, 0.0, 1.0).astype(np.float32)
        return np.clip(0.5 + 0.5 * np.sin(np.clip((r - R) / w, -0.5, 0.5) * np.pi), 0, 1).astype(np.float32)
    return g


def stimuli(edge):
    pd_a = np.array([1.0, 0.0])
    return {"baseline": lambda t: ONES,
            "loom": lambda t: disc_soft(loom_radius(min(max(t, 0), T - 1)), edge),
            "recede": lambda t: disc_soft(loom_radius(T - 1 - min(max(t, 0), T - 1)), edge),
            "bar": lambda t: bar(-60 + 0.24 * max(t, 0), axis=pd_a)}


VARIANTS = [("original (bright first, sudden onset)", None), ("clean, hard edge", 0.0), ("clean, soft edge 5 deg", 5.0)]


def frame(at, t, clean):
    if t < 0:
        return at(0) if clean else ONES
    return at(t)


# ---------- Step 1: flyvis alone
pdv = np.load(OUTPUT_DIR / "flyvis_graded_pd.npy", allow_pickle=True).item()
xy0 = f.col_xy()
col = {(u, v): k for k, (u, v) in enumerate(map(tuple, f.col_uv))}
cells, w = [], []
for t_, ang in pdv.items():
    for i in f.of_type(t_):
        p = xy0[col[(f.u[i], f.v[i])]]
        if np.hypot(*p) >= 1:
            cells.append(i); w.append(np.cos(np.radians(ang) - np.arctan2(p[1], p[0])))
cells = torch.as_tensor(cells, device=f.dev); w = torch.as_tensor(np.array(w, np.float32), device=f.dev)
T4 = torch.as_tensor(np.concatenate([f.of_type(f"T4{x}") for x in "abcd"]), device=f.dev)
T5 = torch.as_tensor(np.concatenate([f.of_type(f"T5{x}") for x in "abcd"]), device=f.dev)
out("== Step 1: flyvis alone; change from the end of the still period, summed over 500 ms ==")
for name, edge in VARIANTS:
    st = stimuli(edge or 0.0); clean = edge is not None
    out(f"-- {name}")
    for c in CONDS:
        at = st[c]
        f.reset()
        for t in range(-300, 0):
            f.step(torch.as_tensor(frame(at, t, clean)(xy0, "left"), device=f.dev))
        a0 = torch.relu(f.state)
        d4 = d5 = dE = 0.0
        for t in range(T):
            a = torch.relu(f.step(torch.as_tensor(at(t)(xy0, "left"), device=f.dev)))
            d4 += float((a[T4] - a0[T4]).mean()); d5 += float((a[T5] - a0[T5]).mean())
            dE += float(((a - a0)[cells] * w).sum())
        out(f"  {c:8s} T4 mean change {d4:+8.2f}, T5 mean change {d5:+8.2f}, radial readout change {dE:+9.1f}")

# ---------- Step 2/3: bridge
Wd, n_in, s_in = B2.lplc2_disinhibited()
RD = ["LPLC2", "LPC1", "LC4", "DNp01", "T4a", "T5a"]
IX = {k: np.where(TY == k)[0] for k in RD}


def run(br, at, clean, seed, K=300.0):
    b = br.b
    gen = torch.Generator(device=b.dev).manual_seed(seed)
    f.reset(); b.reset()
    b.v += torch.rand(b.N, generator=gen, device=b.dev) * (b.p.thr - b.p.v_rest)
    phase = torch.rand(len(br.src), generator=gen, device=b.dev)
    acc = torch.zeros(b.N, device=b.dev); base = None
    for t in range(-300, T):
        v = f.step(torch.as_tensor(frame(at, t, clean)(fxy, "left"), device=f.dev))
        if t == 0 or base is None:
            base = torch.relu(v).clone()                      # still-period end (t = 0 overwrites the first)
        a = (torch.relu(v) - base).clamp(min=0)
        r = torch.empty(len(br.src), device=b.dev)
        r[br.by_col] = a[br.fv_of]
        r[br.by_mean] = torch.stack([a[m].mean() for m in br.members])[br.mean_type]
        phase += (K * r).clamp(max=1000.0) / 1000.0
        sp_ = (phase >= 1).float(); phase -= sp_
        b.step(br.I0); b.s[br.src] = sp_
        if t >= 0:
            acc += b.s
    assert torch.isfinite(b.v).all(), "numerical explosion"
    return acc.cpu().numpy()


for swap in (False, True):
    br = B2.Bridge(Wd, swap_t4_t5=swap)
    out(f"\n== Step {'2: T4 <-> T5 SWAPPED (non-biological diagnostic)' if swap else '3: normal polarity'}; "
        f"baseline-subtracted bridge K 300, LPLC2 inhibition x 0.01 ==")
    for name, edge in VARIANTS[1:] if swap else VARIANTS:
        st = stimuli(edge or 0.0); clean = edge is not None
        res = {c: [run(br, st[c], clean, 1000 + r) for r in range(5)] for c in CONDS}
        out(f"-- {name}")
        for k in RD:
            n_ = {c: np.array([x[IX[k]].sum() for x in res[c]]) for c in CONDS}
            other = np.concatenate([n_[c] for c in CONDS if c != "loom"])
            out(f"  {k:6s} Hz " + ", ".join(f"{c} {1000 * n_[c].mean() / T / len(IX[k]):.2f}" for c in CONDS)
                + f"; loom/recede {(n_['loom'].sum() + 1) / (n_['recede'].sum() + 1):.2f}; "
                f"every loom run above every other run: {'yes' if n_['loom'].min() > other.max() else 'no'}")
    del br; gc.collect(); torch.cuda.empty_cache()
(OUTPUT_DIR / "flyvis_bridge3.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
