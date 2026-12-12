"""Closed-loop phototaxis with the AOTU019 readout instead of the ridge decoder (opt-in, W unchanged).

    FLYSIM_RESEARCH=0 python scripts/eval_aotu019.py <k> vision <x> <y> --tag <tag>
The brain's outputs become the two AOTU019 neurons (left, right) and the decoder becomes
turn = clip(-k * (AOTU019_L - AOTU019_R) [Hz], -1, 1); turn < 0 is left. In the current-based
model a light on the left drives AOTU019_L above AOTU019_R (outputs/upstream_readout.txt).
Everything else is scripts/eval_positions.py unchanged.
"""
import runpy
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim.brain as fb
import flysim.sim as fsim

k = float(sys.argv.pop(1))
_init = fb.LIFBrain.__init__


def init(self, *a, **kw):
    _init(self, *a, **kw)
    t = self.classification
    ty = __import__("pandas").read_csv(fb.DATA_DIR / "consolidated_cell_types.csv.gz")
    ty = dict(zip(ty.root_id, ty.primary_type))
    tt = np.array([ty.get(r, "") for r in t.root_id])
    L = np.where((tt == "AOTU019") & (t.side.values == "left"))[0]
    R = np.where((tt == "AOTU019") & (t.side.values == "right"))[0]
    assert len(L) == len(R) == 1, (L, R)
    self.out_idx = np.r_[L, R]
    self.outT = torch.as_tensor(self.out_idx, dtype=torch.long, device=self.dev)


class Rule:
    def predict(self, rates):
        l, r = 1000.0 * np.asarray(rates, float)[:2] / 1.0      # spikes/step -> Hz (dt 1 ms)
        return float(np.clip(-k * (l - r), -1.0, 1.0))


fb.LIFBrain.__init__ = init
fsim.load_or_train = lambda *a, **kw: Rule()
sys.argv[0] = str(Path(__file__).resolve().parent / "eval_positions.py")
runpy.run_path(sys.argv[0], run_name="__main__")
