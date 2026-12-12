"""Graded optic lobe from flyvis (Lappalainen et al. 2024, MIT; data/flyvis/), re-implemented in torch.

Dynamics (flyvis PPNeuronIGRSynapses): tau_i dv_i/dt = -v_i + bias_i + sum_j w_ij relu(v_j) + x_i,
tau_i = max(time_const_i, dt); w = sign x synapse count (per column offset, convex hull filled with 1)
x trained strength (per type pair); x = luminance on R1-R8 of each column. One neuron per type per hex
column (u, v), extent 15 (721 columns; Lawf1/2 on a (3, 2) stride). Integrated with forward Euler.
Started from the flyvis steady state for a uniform 0.5 luminance, as flyvis does.
"""
import json
from pathlib import Path

import matplotlib.path as mp
import numpy as np
import scipy.spatial as ss
import torch

from .config import DATA_DIR

FV = DATA_DIR / "flyvis"
EXTENT = 15


def _fill_hull(offsets, n_fill=1.0):
    """flyvis connectome.fill_hull."""
    known = np.array([o[0] for o in offsets])
    known_set = set(map(tuple, known))
    hull = ss.ConvexHull((1 + 1e-6) * known, False, "QJ")
    verts = known[hull.vertices]
    grid = np.concatenate(np.dstack(np.mgrid[known[:, 0].min(): known[:, 0].max() + 1,
                                             known[:, 1].min(): known[:, 1].max() + 1]))
    inside = grid[mp.Path(verts).contains_points(grid)]
    return offsets + [[[u, v], n_fill] for u, v in inside if (u, v) not in known_set]


class FlyvisGraded:
    def __init__(self, model="flow_0000_000_best_chkpt", device="cuda", dt=1.0):
        spec = json.loads((FV / "fib25-fib19_v2.2.json").read_text())
        ck = torch.load(FV / model, map_location="cpu", weights_only=True)["network"]
        self.dev, self.dt = device, dt
        # nodes
        self.types = [n["name"] for n in spec["nodes"]]
        typ, us, vs = [], [], []
        for k, n in enumerate(spec["nodes"]):
            su, sv = n["pattern"][1]
            for u in range(-EXTENT, EXTENT + 1):
                for v in range(max(-EXTENT, -EXTENT - u), min(EXTENT, EXTENT - u) + 1):
                    if u % su == 0 and v % sv == 0:
                        typ.append(k); us.append(u); vs.append(v)
        self.typ, self.u, self.v = np.array(typ), np.array(us), np.array(vs)
        self.N = len(typ)
        where = {(t, u, v): i for i, (t, u, v) in enumerate(zip(typ, us, vs))}
        tid = {t: k for k, t in enumerate(self.types)}
        # edges
        specs = [e for k, e in enumerate(spec["edges"]) if k != 117]   # Lawf1 -> Lawf1: no edges on the grid
        strength, sign = ck["edges_syn_strength"].numpy(), ck["edges_sign"].numpy()
        rows, cols, vals, n_groups, counts = [], [], [], 0, []
        for p, e in enumerate(specs):
            offs = _fill_hull(e["offsets"]) if len(e["offsets"]) >= 3 else e["offsets"]
            a, b = tid[e["src"]], tid[e["tar"]]
            src = np.where(self.typ == a)[0]
            for (du, dv), n_syn in offs:
                got = False
                for i in src:
                    j = where.get((b, self.u[i] + du, self.v[i] + dv))
                    if j is not None:
                        rows.append(j); cols.append(i); vals.append(sign[p] * n_syn * strength[p]); got = True
                if got:
                    n_groups += 1; counts.append(n_syn)
        # self-check against the checkpoint: same number of (type pair, offset) groups and synapse counts
        ck_counts = np.sort(np.exp(ck["edges_syn_count"].numpy()))
        assert n_groups == len(ck_counts), (n_groups, len(ck_counts))
        assert np.allclose(np.sort(counts), ck_counts, rtol=1e-4), "synapse counts differ from the checkpoint"
        self.W = torch.sparse_coo_tensor(np.array([rows, cols]), np.array(vals, np.float32),
                                         (self.N, self.N)).coalesce().to_sparse_csr().to(device)
        self.bias = torch.as_tensor(ck["nodes_bias"].numpy()[self.typ], device=device)
        self.tau = torch.as_tensor(np.maximum(1000 * ck["nodes_time_const"].numpy()[self.typ], dt), device=device)  # ms
        self.inp = torch.as_tensor(np.where(np.isin(self.typ, [tid[f"R{i}"] for i in range(1, 9)]))[0], device=device)
        self.inp_col = None
        cols_uv = sorted(set(zip(self.u[self.inp.cpu().numpy()], self.v[self.inp.cpu().numpy()])))
        self.col_uv = np.array(cols_uv)
        cidx = {c: k for k, c in enumerate(cols_uv)}
        self.inp_col = torch.as_tensor([cidx[(self.u[i], self.v[i])] for i in self.inp.cpu().numpy()], device=device)
        self.state = None
        self.n_edges = len(vals)

    def col_xy(self, spacing_deg=5.0, rot=0, flip=False):
        """Column centres in degrees (same hex embedding as flysim.looming_brain.hex_deg, u -> p, v -> q),
        optionally rotated by rot x 60 deg and mirrored, to align with the FlyWire eye frame."""
        p, q = self.col_uv[:, 0].astype(float), self.col_uv[:, 1].astype(float)
        xy = np.c_[(p + q) * spacing_deg / 2, (q - p) * spacing_deg * np.sqrt(3) / 2]
        if flip:
            xy[:, 1] *= -1
        a = np.radians(60 * rot)
        return xy @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])

    def step(self, lum_cols):
        """lum_cols: (n_columns,) luminance tensor. Returns the new state v (N,)."""
        x = torch.zeros(self.N, device=self.dev)
        x[self.inp] = lum_cols[self.inp_col]
        drive = self.bias + self.W @ torch.relu(self.state) + x
        self.state = self.state + self.dt / self.tau * (drive - self.state)
        return self.state

    def reset(self, t_pre=1000):
        """flyvis steady_state: start at the biases, run a uniform 0.5 luminance for t_pre ms."""
        self.state = self.bias.clone()
        half = torch.full((len(self.col_uv),), 0.5, device=self.dev)
        for _ in range(int(t_pre / self.dt)):
            self.step(half)

    def central(self, t):
        """Index of the central-column neuron of type t."""
        k = self.types.index(t)
        return int(np.where((self.typ == k) & (self.u == 0) & (self.v == 0))[0][0])

    def of_type(self, t):
        return np.where(self.typ == self.types.index(t))[0]
