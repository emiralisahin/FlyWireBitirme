"""Dual brain (opt-in): looming via the graded MaleCNS model, phototaxis via the spiking FlyWire LIF.

- Phototaxis: unchanged default pipeline (GeometricPolicy): light bearing -> Retinotopy bump on R7/R8 -> LIFBrain
  (FlyWire, research preset) -> 200-step snapshot of the descending neurons -> ridge decoder -> turn
  (< 0 = turn left). AOTU019 L / R rates from the same snapshot are reported, not used.
- Looming: flysim.graded_brain.malecns_brain(add_optic_edges=True, feedforward=True) (PROJECT_STATE 16.25):
  column luminance -> lamina -> ... -> DNp01 L / R rate (model units, max 10). The state persists between calls
  (5 ms per step); escape is triggered when either DNp01 exceeds `theta`.
The two networks are separate (different connectomes, GPU tensors and time steps); they share only the scene.
The scene is given as a light bearing (for the LIF, as the default policy) plus column luminance (for the graded
brain); turning camera frames into column luminance is not implemented here.
"""
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .brain import LIFBrain
from .config import DATA_DIR, ROOT, WARMUP_STEPS
from .decoder import RETINO_PATH, TurnDecoder
from .graded_brain import malecns_brain
from .retinotopy import Retinotopy

DEG = math.pi / 180
FFB = ROOT / "data" / "fruit_fly_brain"


class GradedLoom:
    """Graded MaleCNS looming detector (layered network of PROJECT_STATE 16.25): column luminance -> DNp01 L / R."""

    def __init__(self, theta=0.5, warm_steps=40, theta_x=None, inh_scale=1.0, lc_scale=1.0, pvlp010_scale=1.0):
        self.g = malecns_brain(ROOT / "data_malecns", FFB / "optic", FFB / "fitted-params.json",
                               add_optic_edges=True, feedforward=True,
                               drop_vnc=os.environ.get("FLYSIM_NO_VNC") == "1")   # opt-in diagnostic (16.43)
        gs = np.array([s[:1].upper() for s in self.g.side])
        self.dnp01 = {s: torch.as_tensor(np.where((self.g.types == "DNp01") & (gs == s))[0], device=self.g.dev) for s in "LR"}
        self.az = torch.as_tensor(self.g.col_az, device=self.g.dev)
        self.el = torch.as_tensor(self.g.col_el, device=self.g.dev)
        if inh_scale != 1.0 or lc_scale != 1.0 or pvlp010_scale != 1.0:      # opt-in (16.31-32): scale DNp01's inhibitory / LPLC2+LC4 input edges, in memory
            W = self.g.WT; crow, v = W.crow_indices(), W.values().clone()
            lc = torch.as_tensor(np.isin(self.g.types, ["LPLC2", "LC4"]), device=v.device)[W.col_indices()]
            pv = torch.as_tensor(self.g.types == "PVLP010", device=v.device)[W.col_indices()]   # 16.39: PVLP010 -> DNp01, on top of inh_scale
            for i in torch.cat(list(self.dnp01.values())).tolist():
                a, b = int(crow[i]), int(crow[i + 1]); seg = v[a:b]
                seg[seg < 0] *= inh_scale; seg[(seg > 0) & lc[a:b]] *= lc_scale; seg[(seg < 0) & pv[a:b]] *= pvlp010_scale
            self.g.WT = torch.sparse_csr_tensor(crow, W.col_indices(), v, size=W.shape)
        self.theta, self.warm_steps, self.theta_x = theta, warm_steps, theta_x   # theta_x: opt-in threshold on DNp01 membrane x (16.30)
        self.reset()

    def reset(self, lum=None):
        """Graded state to the bias, then `warm_steps` steps of `lum` (default grey): skips the start-up transient."""
        self.g.reset(1)
        lum = torch.full((len(self.az),), 0.5, device=self.g.dev) if lum is None else lum
        with torch.no_grad():
            for _ in range(self.warm_steps):
                self.g.step(self.g.ext(lum[:, None]))

    def luminance(self, light_bearing=None, disc=None, light_radius=20.0):
        """Column luminance: grey 0.5, bright 20 deg disc at the light bearing (deg, + = left), dark disc
        (az_deg, el_deg, radius_deg; az + = right, the graded model's frame) at 0.05."""
        lum = torch.full((len(self.az),), 0.5, device=self.g.dev)
        ang = lambda a, e: torch.acos((math.sin(e * DEG) * torch.sin(self.el) + math.cos(e * DEG) * torch.cos(self.el)
                                       * torch.cos(self.az - a * DEG)).clamp(-1, 1))
        if light_bearing is not None:
            lum[ang(-light_bearing, 0.0) < light_radius * DEG] = 1.0
        if disc is not None:
            lum[ang(disc[0], disc[1]) < disc[2] * DEG] = 0.05
        return lum

    @torch.no_grad()
    def loom_step(self, lum):
        """One 5 ms graded step; returns DNp01 (L, R) rate and whether escape is triggered."""
        r = self.g.step(self.g.ext(lum[:, None]))[:, 0]
        d = tuple(float(r[self.dnp01[s]].mean()) for s in "LR")
        if self.theta_x is not None:
            return d, max(float(self.g.x[self.dnp01[s], 0].mean()) for s in "LR") > self.theta_x
        return d, max(d) > self.theta


class DualBrain(GradedLoom):
    """GradedLoom plus the default phototaxis LIF (FlyWire research preset + ridge decoder)."""

    def __init__(self, theta=0.5, warm_steps=40):
        self.lif = LIFBrain()
        self.retino = Retinotopy(self.lif)
        self.dec = TurnDecoder.load(RETINO_PATH)
        tt = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
        ty = pd.Series(tt.primary_type.values, index=tt.root_id).reindex(self.lif.classification.root_id).fillna("").to_numpy(dtype=str)
        sd = self.lif.classification.side.fillna("?").to_numpy(dtype=str)
        self.aotu = {s: torch.as_tensor(np.where((ty == "AOTU019") & (sd == side))[0], device=self.lif.dev)
                     for s, side in (("L", "left"), ("R", "right"))}
        super().__init__(theta, warm_steps)

    @torch.no_grad()
    def phototaxis(self, bearing_rad):
        """Same arithmetic as GeometricPolicy (LIFBrain.snapshot) plus AOTU019 L / R rates (Hz)."""
        b = self.lif; I = self.retino.current(bearing_rad); n = b.p.snapshot_steps
        b.reset()
        for _ in range(WARMUP_STEPS):
            b.step(I)
        out = torch.zeros(len(b.out_idx), device=b.dev); acc = torch.zeros(b.N, device=b.dev)
        for _ in range(n):
            s = b.step(I); out += s[b.outT]; acc += s
        turn = float(np.clip(self.dec.predict((out / n).cpu().numpy()), -1.0, 1.0))
        aotu = tuple(float(acc[self.aotu[s]].mean()) * 1000 / (n * b.p.dt) for s in "LR")
        return turn, aotu
