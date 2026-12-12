"""Map a light bearing onto R7/R8 photoreceptor input neurons (retinotopic bump)."""
import numpy as np
import pandas as pd
import torch

from .brain import LIFBrain
from .config import DATA_DIR, RetinotopyParams


def _parse_pos(s: str) -> list[int]:
    return [int(x) for x in s.strip("[]").split()]


class Retinotopy:
    def __init__(self, brain: LIFBrain, params: RetinotopyParams = RetinotopyParams()):
        self.brain, self.p = brain, params

        vis = pd.read_csv(DATA_DIR / "visual_neuron_types.csv.gz")
        if params.use_columns:   # hex column (p, q) -> grid position, centred on each eye's grid
            coords = pd.read_csv(DATA_DIR / params.column_file)
            coords["x"], coords["y"] = coords["p"] + coords["q"], (coords["q"] - coords["p"]) * np.sqrt(3)
        else:
            coords = pd.read_csv(DATA_DIR / "coordinates.csv.gz")
            xyz = np.array([_parse_pos(s) for s in coords["position"]])
            coords["x"], coords["y"] = xyz[:, 0], xyz[:, 1]

        r78 = vis[vis["type"].isin(["R7", "R8"])].merge(
            coords[["root_id", "x", "y"]], on="root_id").copy()
        r78["theta"] = 0.0
        for side, center in (("left", params.left_eye_center),
                             ("right", params.right_eye_center)):
            m = r78["side"] == side
            if params.use_columns:
                center = r78.loc[m, ["x", "y"]].mean().values
            dx, dy = r78.loc[m, "x"] - center[0], r78.loc[m, "y"] - center[1]
            r78.loc[m, "theta"] = np.arctan2(dy, -dx) if side == "left" else np.arctan2(dy, dx)
        theta_of = dict(zip(r78["root_id"], r78["theta"]))

        cls = brain.classification
        self._L = self._pair(cls.iloc[brain.in_left]["root_id"].values, theta_of)
        self._R = self._pair(cls.iloc[brain.in_right]["root_id"].values, theta_of)

    def _pair(self, roots, theta_of):
        idx = [i for i, r in enumerate(roots) if r in theta_of]
        th = np.array([theta_of[roots[i]] for i in idx], dtype=np.float32)
        return torch.tensor(idx, dtype=torch.long, device=self.brain.dev), th

    def _bump(self, rel_ang: float, theta: np.ndarray) -> torch.Tensor:
        d = rel_ang - theta
        d = np.arctan2(np.sin(d), np.cos(d))
        w = np.exp(-0.5 * (d / self.p.sigma) ** 2).astype(np.float32)
        return torch.from_numpy(w).to(self.brain.dev)

    def current(self, rel_ang: float) -> torch.Tensor:
        """Input current for a light at bearing `rel_ang` (rad, relative to heading)."""
        b, base = self.brain, self.brain.p.base_current
        I = torch.zeros(b.N, device=b.dev)
        I[b.inL] = base
        I[b.inR] = base
        for ids, th, tgt in ((*self._L, b.inL), (*self._R, b.inR)):
            if len(ids):
                I[tgt[ids]] = self._bump(rel_ang, th) * self.p.gain + base
        return I
