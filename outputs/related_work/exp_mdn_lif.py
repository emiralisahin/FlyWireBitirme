"""Does MDN fire in our LIF connectome when LC4 + LPLC2 are driven (the looming drive used in scripts/brain_viz.py)? Run: PYTHONPATH=. python outputs/related_work/exp_mdn_lif.py"""
import numpy as np, pandas as pd, torch
from flysim.brain import LIFBrain
from flysim.config import Config, DATA_DIR, WARMUP_STEPS

cfg = Config(); br = LIFBrain(cfg.lif); cls = br.classification; ct = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz"); vis = pd.read_csv(DATA_DIR / "visual_neuron_types.csv.gz")
prim = dict(zip(ct.root_id, ct.primary_type.astype(str))); dn_types = np.array([prim.get(r, "?") for r in cls.iloc[br.out_idx].root_id.values])
root2row = dict(zip(cls.root_id.values, np.arange(len(cls))))
idx = {t: np.where(dn_types == t)[0] for t in ("DNp01", "DNp02", "DNp04", "DNp11", "MDN")}; print({k: len(v) for k, v in idx.items()})
dev = br.dev; lc = torch.tensor([root2row[r] for r in vis[vis.type.isin(["LC4", "LPLC2"])].root_id if r in root2row], dtype=torch.long, device=dev)
pv = [root2row[r] for r in ct[ct.primary_type == "PVLP141"].root_id if r in root2row]; pvt = torch.tensor(pv, dtype=torch.long, device=dev); print("PVLP141 neurons:", len(pv))
base = br.p.base_current; hz = 1000.0 / cfg.lif.dt
print("LC4+LPLC2 current | mean rate in Hz (LIF steps of 1 ms, max 1000):  DNp01   DNp02   DNp04   DNp11     MDN | PVLP141")
for g in (0, 3, 5, 8, 12, 20):
    I = torch.zeros(br.N, device=dev); I[br.inL] = base; I[br.inR] = base; I[lc] = g
    s = br.snapshot(I, warmup=WARMUP_STEPS)                                    # DN rates
    # PVLP141 rate needs a full-network run: reuse step() directly
    br.reset(); acc = 0.0
    for k in range(WARMUP_STEPS + cfg.lif.snapshot_steps):
        sp_ = br.step(I)
        if k >= WARMUP_STEPS: acc = acc + sp_[pvt].mean()
    pvr = float(acc) / cfg.lif.snapshot_steps * hz; r = s.cpu().numpy()
    print(f"  {g:5.1f}           |                                          " + " ".join(f"{r[idx[t]].mean() * hz:7.1f}" for t in ("DNp01", "DNp02", "DNp04", "DNp11", "MDN")) + f" | {pvr:7.1f}")
