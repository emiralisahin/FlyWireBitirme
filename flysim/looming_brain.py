"""Looming through the connectome: photoreceptors -> T4/T5 -> LC4/LPLC2 -> DNp01.

Everything lives in medulla column space (data/column_assignment.csv.gz, hex
coordinates p, q). The eye map to real visual angles is not in our data, so a
stimulus is drawn around the centre of each eye's column grid. A looming disc is
radially symmetric, so it looks the same under any rotation or mirror of that map.

Direction selectivity. The LIF model gives every synapse the same zero delay,
so T4/T5 cannot be direction selective on their own (README 4.3). Real T4/T5
get it from delayed inputs on one side of the dendrite (Mi9 for T4, Tm9 for T5,
at the dendrite tip). We read that side from the connectome: each neuron's
preferred direction points from the weighted column centroid of its Mi9 (T4) /
Tm9 (T5) inputs towards its own column. A Hassenstein-Reichardt correlator on
that axis (low-pass "delay" tau_delay) becomes an input current to the neuron.
The delay is a model of dendritic dynamics computed in Python; everything after
T4/T5 (LC4, LPLC2, DNp01) is the unchanged W matrix.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from .brain import LIFBrain
from .config import DATA_DIR

SPACING_DEG = 5.0            # inter-ommatidial angle used to embed the hex grid
T4_TYPES = ["T4a", "T4b", "T4c", "T4d"]
T5_TYPES = ["T5a", "T5b", "T5c", "T5d"]
TIP_OF = {"T4": "Mi9", "T5": "Tm9"}
GROUPS = T4_TYPES + T5_TYPES + ["LC4", "LPLC2", "DNp01"]


def hex_deg(p, q):
    """Hex axial (p, q) -> 2D degrees; nearest neighbours are SPACING_DEG apart."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    return np.c_[(p + q) * SPACING_DEG / 2, (q - p) * SPACING_DEG * np.sqrt(3) / 2]


class ColumnModel:
    """Neuron positions, preferred directions and group masks (no torch state)."""

    def __init__(self, brain: LIFBrain):
        cls = brain.classification
        n = brain.N
        pos = pd.Series(np.arange(n), index=cls["root_id"].values)
        types = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
        types["i"] = pos.reindex(types["root_id"]).values
        types = types.dropna(subset=["i"]).astype({"i": int})
        self.type_of = np.full(n, "", dtype=object)
        self.type_of[types["i"].values] = types["primary_type"].fillna("").values
        self.side_of = cls["side"].fillna("?").values

        ca = pd.read_csv(DATA_DIR / "column_assignment.csv.gz")
        ca["i"] = pos.reindex(ca["root_id"]).values
        ca = ca.dropna(subset=["i"]).astype({"i": int})
        self.xy = np.full((n, 2), np.nan)
        self.hemi = np.full(n, "", dtype=object)
        xy = hex_deg(ca["p"], ca["q"])
        for side in ("left", "right"):     # centre each eye's grid on (0, 0)
            m = (ca["hemisphere"] == side).values
            xy[m] -= xy[m].mean(0)
        self.xy[ca["i"].values] = xy
        self.hemi[ca["i"].values] = ca["hemisphere"].values

        W = sp.load_npz(DATA_DIR / "W.npz").tocsc()
        self._photoreceptors(brain, W)
        self._ds_neurons(W)

    def _photoreceptors(self, brain, W):
        """R7/R8 have columns; R1-6 take the column centroid of their L1/L2/L3 targets."""
        Wr = W.tocsr()
        idx = np.concatenate([brain.in_left, brain.in_right])
        out_i, out_xy = [], []
        lam = np.isin(self.type_of, ["L1", "L2", "L3"]) & ~np.isnan(self.xy[:, 0])
        for i in idx:
            if not np.isnan(self.xy[i, 0]):
                out_i.append(i); out_xy.append(self.xy[i]); continue
            row = Wr[i]
            k = row.indices[lam[row.indices] & (row.data > 0)]
            if len(k):
                w = Wr[i, k].toarray().ravel()
                out_i.append(i); out_xy.append((self.xy[k] * w[:, None]).sum(0) / w.sum())
        self.pr_idx = np.array(out_i)
        self.pr_xy = np.array(out_xy)
        self.pr_hemi = self.side_of[self.pr_idx]

    def _ds_neurons(self, W):
        """Own column + connectome-derived tip offset for every columnar T4/T5."""
        ids, xy, tip, kind = [], [], [], []
        for fam, tip_type in TIP_OF.items():
            src = np.isin(self.type_of, [tip_type]) & ~np.isnan(self.xy[:, 0])
            for i in np.where(np.char.startswith(self.type_of.astype(str), fam)
                              & ~np.isnan(self.xy[:, 0]))[0]:
                col = W[:, i]
                m = src[col.indices]                      # Mi9 is glutamatergic: W < 0
                if not m.any():
                    continue
                pre, w = col.indices[m], np.abs(col.data[m])
                c = (self.xy[pre] * w[:, None]).sum(0) / w.sum()
                d = c - self.xy[i]
                if np.linalg.norm(d) < 1e-6:
                    continue
                ids.append(i); xy.append(self.xy[i])
                tip.append(self.xy[i] + d / np.linalg.norm(d) * SPACING_DEG)
                kind.append(fam)
        self.ds_idx = np.array(ids)
        self.ds_xy = np.array(xy)
        self.ds_tip = np.array(tip)
        self.ds_on = np.array([k == "T4" for k in kind])     # T4 = ON, T5 = OFF
        self.ds_hemi = self.hemi[self.ds_idx]
        # preferred direction = tip -> own column
        pd_ = self.ds_xy - self.ds_tip
        self.ds_pd = pd_ / np.linalg.norm(pd_, axis=1, keepdims=True)

    def group_mask(self, g, side=None):
        m = self.type_of == g
        if side:
            m &= self.side_of == side
        return m


class LoomingBrain:
    """Drives the LIF brain one 1-ms step at a time from a luminance sampler.

    lum_fn(xy, hemi) -> luminance in [0, 1] at points xy (deg, column space).
    reichardt=False gives the stock model (photoreceptor drive only).
    """

    def __init__(self, brain: LIFBrain, cm: ColumnModel | None = None, *,
                 reichardt=True, pr_gain=12.0, ds_gain=60.0, tau_hp_ms=100.0,
                 tau_delay_ms=30.0, dn_window_ms=20):
        self.b, self.cm = brain, cm or ColumnModel(brain)
        self.reichardt, self.pr_gain, self.ds_gain = reichardt, pr_gain, ds_gain
        self.a_hp = 1.0 / tau_hp_ms
        self.a_d = 1.0 / tau_delay_ms
        dev = brain.dev
        t = lambda a, dt=torch.float32: torch.as_tensor(a, dtype=dt, device=dev)
        self.pr_idx = t(self.cm.pr_idx, torch.long)
        self.ds_idx = t(self.cm.ds_idx, torch.long)
        self.ds_sign = t(np.where(self.cm.ds_on, 1.0, -1.0))
        self.groups = {g: t(np.where(self.cm.group_mask(g))[0], torch.long) for g in GROUPS}
        self.dnp01 = {s: t(np.where(self.cm.group_mask("DNp01", s))[0], torch.long)
                      for s in ("left", "right")}
        self.win = dn_window_ms
        self.reset()

    def reset(self):
        self.b.reset()
        self._lp = None
        self._d = None
        self.dn_hist = []

    def _sample(self, lum_fn, pts, hemi):
        out = np.empty(len(pts), np.float32)
        for side in ("left", "right"):
            m = hemi == side
            out[m] = lum_fn(pts[m], side)
        return out

    def step(self, lum_fn):
        """One LIF step. Returns spikes (N,) tensor."""
        b, cm = self.b, self.cm
        I = torch.zeros(b.N, device=b.dev)
        I[torch.as_tensor(b.in_left, device=b.dev)] = b.p.base_current
        I[torch.as_tensor(b.in_right, device=b.dev)] = b.p.base_current
        pr = torch.from_numpy(self._sample(lum_fn, cm.pr_xy, cm.pr_hemi)).to(b.dev)
        I[self.pr_idx] += self.pr_gain * pr
        if self.reichardt:
            lum = torch.from_numpy(np.concatenate([
                self._sample(lum_fn, cm.ds_xy, cm.ds_hemi),
                self._sample(lum_fn, cm.ds_tip, cm.ds_hemi)])).to(b.dev)
            if self._lp is None:
                self._lp = lum.clone()
                self._d = torch.zeros_like(lum)
            self._lp += self.a_hp * (lum - self._lp)
            hp = (lum - self._lp) * self.ds_sign.repeat(2)   # ON for T4, OFF for T5
            hp = hp.clamp(min=0)
            self._d += self.a_d * (hp - self._d)
            n = len(self.ds_idx)
            c, tip = hp[:n], hp[n:]
            dc, dtip = self._d[:n], self._d[n:]
            r = (dtip * c - dc * tip).clamp(min=0)            # preferred: tip -> column
            I[self.ds_idx] += self.ds_gain * r
        s = b.step(I)
        self.dn_hist.append(float(s[self.dnp01["left"]].sum() + s[self.dnp01["right"]].sum()))
        return s

    def dnp01_rate_hz(self):
        """DNp01 mean rate over the last window (both sides, Hz)."""
        h = self.dn_hist[-self.win:]
        return 1000.0 * sum(h) / (len(h) * 2) if h else 0.0


def disc(center_deg, radius_deg, dark=0.0, bg=1.0):
    """Luminance sampler: dark disc of given angular radius on a bright background."""
    c = np.asarray(center_deg, float)

    def f(xy, side):
        return np.where(np.linalg.norm(xy - c, axis=1) <= radius_deg, dark, bg).astype(np.float32)
    return f


def bar(x_deg, width_deg=10.0, axis=np.array([1.0, 0.0]), dark=0.0, bg=1.0):
    """Dark bar (infinite length) at position x along `axis`."""
    def f(xy, side):
        return np.where(np.abs(xy @ axis - x_deg) <= width_deg / 2, dark, bg).astype(np.float32)
    return f


if __name__ == "__main__":
    # self-check: preferred directions of T4a and T4b should be roughly opposite
    b = LIFBrain()
    cm = ColumnModel(b)
    for fam in ("T4", "T5"):
        mean = {}
        for s in "abcd":
            m = cm.type_of[cm.ds_idx] == fam + s
            v = cm.ds_pd[m].mean(0)
            mean[s] = v
            print(f"{fam}{s}: n={m.sum()}, mean PD {v.round(2)}, |mean| {np.linalg.norm(v):.2f}")
        assert mean["a"] @ mean["b"] < 0 and mean["c"] @ mean["d"] < 0, "PDs not opposed"
    print("looming_brain self-check OK")


CORE_TYPES = ["T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d",
              "LC4", "LPLC2", "DNp01", "DNa01", "DNa02"]
TARGET_TYPES = ["LC4", "LPLC2", "DNp01", "DNa01", "DNa02"]


def conductance_neurons():
    """The two blocked circuits for LIFBrain(conductance_idx=...): T4/T5, LC4, LPLC2,
    DNp01, DNa01/02, plus every direct presynaptic partner of LC4, LPLC2, DNp01, DNa."""
    cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
    types = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
    t = pd.Series(types["primary_type"].values, index=types["root_id"].values)
    ty = t.reindex(cls["root_id"].values).fillna("").values
    W = sp.load_npz(DATA_DIR / "W.npz").tocsc()
    core = np.isin(ty, CORE_TYPES)
    tgt = np.where(np.isin(ty, TARGET_TYPES))[0]
    pre = np.unique(W[:, tgt].tocoo().row)
    core[pre] = True
    return np.where(core)[0]
