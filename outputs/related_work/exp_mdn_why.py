"""Why is the LC4/LPLC2 -> PVLP141 -> MDN path silent in our LIF? Direct weights, and MDN's response when PVLP141 (or MDN's other inputs) are driven directly.
Run: PYTHONPATH=. python outputs/related_work/exp_mdn_why.py"""
import numpy as np, pandas as pd, scipy.sparse as sp, torch
from flysim.brain import LIFBrain
from flysim.config import Config, DATA_DIR, WARMUP_STEPS

cfg = Config(); br = LIFBrain(cfg.lif); cls = br.classification; ct = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
prim = dict(zip(ct.root_id, ct.primary_type.astype(str))); N = br.N; ptype = np.array([prim.get(r, "?") for r in cls.root_id.values]); hz = 1000.0 / cfg.lif.dt
W = sp.load_npz(DATA_DIR / "W.npz").tocsr(); pv = np.where(ptype == "PVLP141")[0]; mdn = np.where(ptype == "MDN")[0]; lc = np.where(np.isin(ptype, ["LC4", "LPLC2"]))[0]
print("PVLP141 neurons", len(pv), "| MDN neurons", len(mdn))
print("direct synapses PVLP141 -> MDN (per pair):\n", W[pv][:, mdn].toarray())
print("LC4/LPLC2 -> PVLP141 (summed synapses, per PVLP141 neuron):", np.asarray(W[lc][:, pv].sum(0)).ravel(), "| LC neurons connected to PVLP141:", int((W[lc][:, pv].sum(1) != 0).sum()), "of", len(lc))
pre = W[:, mdn].tocsr(); w = np.asarray(pre.sum(1)).ravel(); print(f"inputs onto MDN: excitatory {w[w > 0].sum():.0f} from {int((w > 0).sum())} neurons, inhibitory {w[w < 0].sum():.0f} from {int((w < 0).sum())} neurons; PVLP141 share of the excitatory total: {w[pv].sum() / w[w > 0].sum():.1%}")
print("Per-spike effect: one PVLP141 spike changes MDN potential by w_syn x weight =", [f"{cfg.lif.w_syn * W[p, mdn].toarray().max():.1f}" for p in pv], "mV (spike threshold distance", cfg.lif.thr - cfg.lif.v_rest, "mV)")
dev = br.dev; base = br.p.base_current; rows = []
def run(target, g, label):
    I = torch.zeros(N, device=dev); I[br.inL] = base; I[br.inR] = base; I[torch.tensor(target, dtype=torch.long, device=dev)] = g
    br.reset(); acc = torch.zeros(len(mdn), device=dev); pvs = 0.0
    for k in range(WARMUP_STEPS + cfg.lif.snapshot_steps):
        s = br.step(I)
        if k >= WARMUP_STEPS: acc += s[torch.tensor(mdn, device=dev)]; pvs += float(s[torch.tensor(pv, device=dev)].mean())
    return float(acc.mean()) / cfg.lif.snapshot_steps * hz, pvs / cfg.lif.snapshot_steps * hz
print("\ncurrent injected directly into PVLP141 -> (MDN rate Hz, PVLP141 rate Hz):")
for g in (0, 6, 8, 10, 20, 40, 80): m, p = run(pv, g, "pv"); print(f"  {g:3d}: MDN {m:6.1f} Hz | PVLP141 {p:6.1f} Hz")
print("current injected into the LC4+LPLC2 neurons (as in the visualizer) -> MDN, PVLP141:")
for g in (0, 8, 12, 20, 40): m, p = run(lc, g, "lc"); print(f"  {g:3d}: MDN {m:6.1f} Hz | PVLP141 {p:6.1f} Hz")
print("baseline MDN rate with only the tonic visual-input current:", f"{run(pv, 0, 'base')[0]:.1f} Hz")
