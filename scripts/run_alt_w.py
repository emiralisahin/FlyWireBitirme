"""Run a project script against W_alt without touching the project.

Usage: python scripts/run_alt_w.py <W_alt.npz|default> <out_dir> <script.py> [args...]
- <W_alt.npz>: every load of data/W.npz returns that file; LIFBrain.classification is padded with
  'vnc' rows so per-neuron lookups work for the appended VNC block.
- OUTPUT_DIR is redirected to <out_dir> so outputs/ is never written.
"""
import runpy
import sys
from pathlib import Path

import pandas as pd
import scipy.sparse as sp

mode, out_dir, script = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.argv = [script] + sys.argv[4:]
out_dir.mkdir(parents=True, exist_ok=True)

import flysim.config as cfg
cfg.OUTPUT_DIR = out_dir

if mode != "default":
    alt_w = Path(mode)
    _load = sp.load_npz
    sp.load_npz = lambda p, *a, **k: _load(alt_w if Path(p).name == "W.npz" else p, *a, **k)
    import flysim.brain as fb
    _init = fb.LIFBrain.__init__

    def init(self, *a, **k):
        _init(self, *a, **k)
        cls = self.classification
        pad = self.N - len(cls)
        if pad > 0:
            extra = pd.DataFrame({c: ["vnc"] * pad for c in cls.columns})
            extra["root_id"] = -1 - pd.RangeIndex(pad)
            self.classification = pd.concat([cls, extra], ignore_index=True)
    fb.LIFBrain.__init__ = init

runpy.run_path(script, run_name="__main__")
