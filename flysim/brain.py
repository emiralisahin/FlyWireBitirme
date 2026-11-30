"""FlyWire connectome leaky-integrate-and-fire network (GPU, sparse)."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from .config import DATA_DIR, LIFParams


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


class LIFBrain:
    def __init__(self, params: LIFParams = LIFParams(), device: str | None = None):
        self.p = params
        self.dev = device or default_device()

        W = sp.load_npz(DATA_DIR / "W.npz")
        io = np.load(DATA_DIR / "io_idx.npz")
        self.in_left, self.in_right, self.out_idx = io["in_left"], io["in_right"], io["out_idx"]
        self.N = W.shape[0]

        wt = W.T.tocsr()
        self.WT = torch.sparse_csr_tensor(
            torch.from_numpy(wt.indptr).long(), torch.from_numpy(wt.indices).long(),
            torch.from_numpy(wt.data).float(), size=W.shape).to(self.dev)
        self.outT = torch.from_numpy(self.out_idx).long().to(self.dev)
        self.inL = torch.from_numpy(self.in_left).long().to(self.dev)
        self.inR = torch.from_numpy(self.in_right).long().to(self.dev)

        # Side of every descending (output) neuron
        cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
        cls.columns = [c.strip().lower().replace(" ", "_") for c in cls.columns]
        self.classification = cls
        sides = cls.iloc[self.out_idx]["side"].values
        self.out_left = np.where(sides == "left")[0]
        self.out_right = np.where(sides == "right")[0]

        self.v = torch.full((self.N,), self.p.v_rest, device=self.dev)
        self.s = torch.zeros((self.N,), device=self.dev)

    def reset(self):
        self.v.fill_(self.p.v_rest)
        self.s.zero_()

    def step(self, i_ext: torch.Tensor) -> torch.Tensor:
        p = self.p
        self.v = (self.v + p.dt / p.tau * (p.v_rest - self.v)
                  + p.w_syn * (self.WT @ self.s) + i_ext)
        self.s = (self.v >= p.thr).float()
        self.v = torch.where(self.s > 0, torch.full_like(self.v, p.v_reset), self.v)
        return self.s

    def zero_current(self) -> torch.Tensor:
        return torch.zeros(self.N, device=self.dev)

    def snapshot(self, i_ext: torch.Tensor, n_steps: int | None = None,
                 warmup: int = 0) -> torch.Tensor:
        """Reset, optionally warm up, then return mean output firing rates."""
        n_steps = n_steps or self.p.snapshot_steps
        self.reset()
        for _ in range(warmup):
            self.step(i_ext)
        rates = torch.zeros(len(self.out_idx), device=self.dev)
        for _ in range(n_steps):
            rates += self.step(i_ext)[self.outT]
        return rates / n_steps

    def lr_rates(self, rates: torch.Tensor) -> tuple[float, float]:
        """Mean descending-neuron rate on the left and right side."""
        l = float(rates[self.out_left].mean()) if len(self.out_left) else 0.0
        r = float(rates[self.out_right].mean()) if len(self.out_right) else 0.0
        return l, r
