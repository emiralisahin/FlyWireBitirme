"""Graded rate (non-spiking) network with fruit-fly-brain's fitted parameters (opt-in; the LIF stays the default).

Model, as in fruit-fly-brain-research train/graph_torch.py (FlyvisModel; MIT code, CC BY 4.0 params):
    tau_i dx_i/dt = -x_i + bias_type(i) + sum_j w_ij r_j + ext_i,   r = r_max tanh(relu(x) / r_max), r_max 10
    w_ij = count_ij x pair sign x fitted strength          (type pairs in fitted-params.json)
         = signed count_ij x 0.001                          (other edges onto pooling cells: role "input" or LPi*)
         = signed count_ij x 0.02                           (all other edges)
Per-type tau and bias from fitted-params.json (default 0.03 s, 0); pooling types without parameters get a bias
that rests their membrane at 0.3 under grey (their load_model homeostat). Euler step dt (s), x starts at bias.
Light reaches the network only through the lamina, as in their trainer: ext of L1 / L2 / L3 in column c =
(restOffset + stimGain x luminance_c) x laminaInput[type]; column azimuth / elevation from their optic graph.
Unit types, roles, columns and signs come from their optic graph (optic.json / optic.bin), matched to our neurons by
MaleCNS body id; neurons outside it keep our type, role "brain", no column.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

ALIAS = {"TmY9a": "TmY9", "TmY9b": "TmY9"}


class OpticGraph:
    """fruit-fly-brain optic graph (units, edges, columns)."""

    def __init__(self, stem):
        stem = Path(stem)
        self.hdr = json.loads(stem.with_suffix(".json").read_text())
        buf = stem.with_suffix(".bin").read_bytes()
        a = lambda n: np.frombuffer(buf, dtype=self.hdr["arrays"][n]["dtype"], count=self.hdr["arrays"][n]["length"],
                                    offset=self.hdr["arrays"][n]["offset"]).copy()
        self.roles = self.hdr["roles"]
        names = np.array([t["name"] for t in self.hdr["types"]])
        self.body, self.type = a("units.bodyId").astype(np.int64), names[a("units.type")]
        self.side, self.role, self.sign, self.col = a("units.side"), a("units.role"), a("units.sign"), a("units.col")
        self.pre, self.post, self.count = a("edges.pre").astype(np.int64), a("edges.post").astype(np.int64), a("edges.weight").astype(np.float32)
        self.col_az, self.col_el, self.col_side = a("columns.az"), a("columns.el"), a("columns.side")


class GradedRateBrain:
    def __init__(self, W_signed, types, pooling, col, params, dev="cuda", dt=0.005, r_max=10.0, sign_of_pre=None):
        """W_signed: scipy sparse (pre x post), signed synapse counts (sign = presynaptic transmitter).
        types: (N,) type names; pooling: (N,) bool; col: (N,) column index or -1."""
        d = json.loads(Path(params).read_text()) if not isinstance(params, dict) else params
        self.d, self.dev, self.dt, self.r_max = d, dev, dt, r_max
        types = np.array([ALIAS.get(t, t) for t in types])
        self.types, self.N = types, len(types)
        W = W_signed.tocoo()
        pk = {(p["pre"], p["post"]): (p["strength"], p["sign"]) for p in d["pairs"]}
        uniq = {t: i for i, t in enumerate(sorted(set(types)))}
        ti = np.array([uniq[t] for t in types])
        lut_s = np.zeros((len(uniq), len(uniq)), np.float32); lut_g = np.zeros_like(lut_s)
        for (a, b), (s, g) in pk.items():
            if a in uniq and b in uniq:
                lut_s[uniq[a], uniq[b]], lut_g[uniq[a], uniq[b]] = s, g
        s_e, g_e = lut_s[ti[W.row], ti[W.col]], lut_g[ti[W.row], ti[W.col]]
        fit = s_e > 0
        w = W.data.astype(np.float32) * np.where(pooling[W.col], 0.001, 0.02).astype(np.float32)
        w[fit] = np.abs(W.data[fit]) * g_e[fit] * s_e[fit]
        self.stats = dict(edges=W.nnz, fitted_edges=int(fit.sum()), fitted_pairs=int(len({(a, b) for a, b in zip(ti[W.row[fit]], ti[W.col[fit]])})),
                          typed_neurons=int(np.isin(types, list(d["types"])).sum()), types=len(set(types) & set(d["types"])))
        wt = sp.csr_matrix((w, (W.col, W.row)), shape=(self.N, self.N))          # post x pre
        self.WT = torch.sparse_csr_tensor(torch.from_numpy(wt.indptr).long(), torch.from_numpy(wt.indices).long(),
                                          torch.from_numpy(wt.data).float(), size=wt.shape).to(dev)
        tau = np.array([d["types"].get(t, {}).get("tau", 0.03) for t in types], np.float32)
        bias = np.array([d["types"].get(t, {}).get("bias", 0.0) for t in types], np.float32)
        self.tau = torch.as_tensor(np.maximum(tau, dt), device=dev)
        self.bias = torch.as_tensor(bias, device=dev)
        pr = d["photoreceptor"]
        lam = np.where(np.isin(types, list(pr["laminaInput"])) & (col >= 0))[0]
        self.lam = torch.as_tensor(lam, device=dev)
        self.lam_col = torch.as_tensor(col[lam], device=dev)
        self.lam_w = torch.as_tensor([pr["laminaInput"][types[i]] for i in lam], dtype=torch.float32, device=dev)
        self.pr_off, self.pr_gain = pr["restOffset"], pr["stimGain"]
        self.x = None
        homeo = sorted(set(types[pooling]) - set(d["types"]))
        if homeo:
            self._homeostat(homeo)

    def ext(self, lum_cols):
        """Column luminance (C, B) tensor -> external input (N, B)."""
        e = torch.zeros(self.N, lum_cols.shape[1], device=self.dev)
        e[self.lam] = (self.pr_off + self.pr_gain * lum_cols[self.lam_col]) * self.lam_w[:, None]
        if getattr(self, "r78", None) is not None:      # optional direct photoreceptor drive (R7/R8)
            idx, c, w = self.r78
            e[idx] += w * (self.pr_off + self.pr_gain * lum_cols[c])
        return e

    def reset(self, B=1):
        self.x = self.bias[:, None].repeat(1, B)

    def rate(self):
        return self.r_max * torch.tanh(torch.relu(self.x) / self.r_max)

    def step(self, ext):
        r = self.rate()
        self.x = self.x + (self.dt / self.tau)[:, None] * (-self.x + self.bias[:, None] + self.WT @ r + ext)
        return self.rate()

    @torch.no_grad()
    def _homeostat(self, types, rounds=8, eta=0.5, steps=200, target=0.3):
        n_col = int(self.lam_col.max()) + 1 if len(self.lam_col) else 0
        grey = self.ext(torch.full((n_col, 1), 0.5, device=self.dev))
        sel = {t: torch.as_tensor(np.where(self.types == t)[0], device=self.dev) for t in types}
        for _ in range(rounds):
            self.reset()
            for _ in range(steps):
                self.step(grey)
            for t, u in sel.items():
                self.bias[u] += eta * (target - self.x[u].mean())
        self.homeostat_types = len(types)


def ffb_graph_brain(stem, params, dev="cuda", keep=None):
    """Their own graph (validation): optionally restricted to units where keep is True."""
    g = OpticGraph(stem)
    keep = np.ones(len(g.body), bool) if keep is None else keep
    idx = -np.ones(len(g.body), np.int64); idx[keep] = np.arange(keep.sum())
    em = keep[g.pre] & keep[g.post]
    W = sp.csr_matrix((g.count[em] * g.sign[g.pre[em]], (idx[g.pre[em]], idx[g.post[em]])), shape=(keep.sum(),) * 2)
    pool = (g.role == g.roles.index("input")) | np.char.startswith(g.type.astype(str), "LPi")
    b = GradedRateBrain(W, g.type[keep], pool[keep], g.col[keep], params, dev)
    b.side = np.array(g.hdr["sides"])[g.side[keep]]
    b.col_az, b.col_el = g.col_az, g.col_el
    return b, g


def malecns_brain(data_dir, stem, params, dev="cuda", add_optic_edges=False, restrict=False, feedforward=False, r78_xlsx=None, r78_gain=1.0, drop_vnc=False):
    """Our MaleCNS W (data_malecns) with types / roles / columns / signs taken from their graph by body id.
    add_optic_edges: also add their edges with 2-4 synapses between graph units (absent from our W, which keeps
    >= 5); this changes the topology and is a diagnostic only.
    restrict: keep only neurons that are optic / pooling / LC4 / LPLC2 units of their graph (diagnostic: removes
    central-brain feedback onto the optic lobe).
    feedforward: drop edges from neurons outside their graph onto optic-role units (layered: the optic lobe drives
    the central brain, nothing feeds back; diagnostic, changes topology). Photoreceptor edges (R7 / R8) are kept.
    r78_xlsx: Janelia optic-column-type-assignments xlsx; R7 / R8 then get ext = r78_gain x photoreceptor rate of
    their column (columns matched to the graph by hex coordinates and side)."""
    g = OpticGraph(stem)
    cls = pd.read_csv(Path(data_dir) / "classification.csv.gz")
    tt = pd.read_csv(Path(data_dir) / "consolidated_cell_types.csv.gz")
    types = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(cls.root_id).fillna("").to_numpy(dtype=object)
    ix = pd.Series(np.arange(len(cls)), index=cls.root_id).reindex(g.body).to_numpy()
    ok = np.isfinite(ix); m = ix[ok].astype(np.int64)
    types[m] = g.type[ok]
    pool = np.zeros(len(cls), bool); pool[m] = ((g.role == g.roles.index("input")) | np.char.startswith(g.type.astype(str), "LPi"))[ok]
    col = -np.ones(len(cls), np.int64); col[m] = g.col[ok]
    W = sp.load_npz(Path(data_dir) / "W.npz").tocsr()
    added = 0
    if add_optic_edges:
        gi = -np.ones(len(g.body), np.int64); gi[ok] = m
        e = (gi[g.pre] >= 0) & (gi[g.post] >= 0) & (g.count < 5)
        extra = sp.csr_matrix((g.count[e] * g.sign[g.pre[e]], (gi[g.pre[e]], gi[g.post[e]])), shape=W.shape)
        extra = extra - extra.multiply(W != 0)                           # only edges our W lacks
        extra.eliminate_zeros(); added = extra.nnz
        W = (W + extra).tocsr()
    side = cls.side.fillna("?").to_numpy(dtype=str)
    if feedforward:
        ingraph = np.zeros(len(cls), bool); ingraph[m] = True
        optic = np.zeros(len(cls), bool); optic[m[(g.role == g.roles.index("optic"))[ok]]] = True
        Wc = W.tocoo(); kept = ~(~ingraph[Wc.row] & optic[Wc.col]) | np.isin(types[Wc.row], ["R7", "R8"])
        b_removed = int((~kept).sum())
        W = sp.csr_matrix((Wc.data[kept], (Wc.row[kept], Wc.col[kept])), shape=W.shape)
    if restrict:
        gk = (g.role == g.roles.index("optic")) | np.isin(g.type, ["LC4", "LPLC2"]) | \
             (g.role == g.roles.index("input")) | np.char.startswith(g.type.astype(str), "LPi")
        k = np.zeros(len(cls), bool); k[m[gk[ok]]] = True
        W, types, pool, col, side = W[k][:, k], types[k], pool[k], col[k], side[k]
    vnc_stats = {}
    if drop_vnc:   # 16.43 diagnostic: remove VNC neurons (super_class vnc_*) and their edges, in memory; W on disk unchanged
        assert not restrict
        k = ~cls.super_class.astype(str).str.startswith("vnc_").to_numpy()
        vnc_stats = dict(N_before=W.shape[0], nnz_before=W.nnz)
        W, types, pool, col, side = W[k][:, k].tocsr(), types[k], pool[k], col[k], side[k]
        vnc_stats.update(N_after=W.shape[0], nnz_after=W.nnz)
    b = GradedRateBrain(W, types.astype(str), pool, col, params, dev)
    b.side = side
    b.col_az, b.col_el = g.col_az, g.col_el
    b.stats["added_edges"] = added
    if r78_xlsx is not None:
        hdr, buf = g.hdr, (Path(stem).with_suffix(".bin")).read_bytes()
        h = {n: np.frombuffer(buf, dtype=hdr["arrays"][n]["dtype"], count=hdr["arrays"][n]["length"], offset=hdr["arrays"][n]["offset"])
             for n in ("columns.h1", "columns.h2")}
        key = {(hdr["sides"][sd], int(a), int(c)): k for k, (sd, a, c) in enumerate(zip(g.col_side, h["columns.h1"], h["columns.h2"]))}
        rid = pd.Series(np.arange(len(cls)), index=cls.root_id)
        ids, cols = [], []
        for sheet, S in (("Right OL", "R"), ("Left OL", "L")):
            d = pd.read_excel(r78_xlsx, sheet_name=sheet)
            pq = d["column"].str.extract(r"col_(\d+)_(\d+)").astype(int).values
            for t in ("R7", "R8"):
                for bid, (a, c) in zip(d[t].values, pq):
                    if bid > 0 and bid in rid.index and (S, a, c) in key:
                        ids.append(int(rid[bid])); cols.append(key[(S, a, c)])
        if restrict or drop_vnc:
            raise ValueError("r78_xlsx needs the whole CNS (restrict=False, drop_vnc=False)")
        b.r78 = (torch.as_tensor(ids, device=dev), torch.as_tensor(cols, device=dev), float(r78_gain))
        b.stats["r78_driven"] = len(ids)
    b.stats["removed_feedback_edges"] = b_removed if feedforward else 0
    b.stats.update(vnc_stats)
    return b
