"""Task 1: which descending neurons (and which looming-pathway neurons) connect to MDN in our FlyWire weight matrix W (rows = pre, columns = post).
Run: PYTHONPATH=. python outputs/related_work/exp_mdn.py"""
import numpy as np, pandas as pd, scipy.sparse as sp
from flysim.config import DATA_DIR

W = sp.load_npz(DATA_DIR / "W.npz").tocsr(); io = np.load(DATA_DIR / "io_idx.npz"); out_idx = io["out_idx"]
cls = pd.read_csv(DATA_DIR / "classification.csv.gz"); ct = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz"); vis = pd.read_csv(DATA_DIR / "visual_neuron_types.csv.gz")
prim = dict(zip(ct.root_id, ct.primary_type.astype(str))); N = W.shape[0]; ptype = np.array([prim.get(r, "?") for r in cls.root_id.values]); is_dn = np.zeros(N, bool); is_dn[out_idx] = True
print(f"W: {W.shape}, nnz {W.nnz}, weight range {W.data.min():.3g}..{W.data.max():.3g} ({'signed' if W.data.min() < 0 else 'non-negative'}), integers: {bool(np.allclose(W.data, np.round(W.data)))}")
mdn = np.where(ptype == "MDN")[0]; print(f"MDN neurons: {len(mdn)} (all in the descending-neuron set: {bool(is_dn[mdn].all())}); sides {pd.Series(cls.iloc[mdn]['side'].values).value_counts().to_dict()}")

# 1) direct DN -> MDN, by DN type
Wm = W[:, mdn].tocsr(); pre_w = np.asarray(Wm.sum(1)).ravel(); pre_n = np.diff(Wm.indptr)
print(f"\nTotal input weight onto MDN: {pre_w.sum():.0f} from {int((pre_w != 0).sum())} presynaptic neurons; from descending neurons: {pre_w[is_dn].sum():.0f} ({int((pre_w[is_dn] != 0).sum())} DNs)")
df = pd.DataFrame(dict(type=ptype, w=pre_w, dn=is_dn)); g = df[df.w != 0].groupby("type").agg(w=("w", "sum"), n=("w", "size"), dn=("dn", "max")).sort_values("w", ascending=False)
print("\nTop presynaptic cell types onto MDN (weight, n neurons, is DN):"); print(g.head(12).to_string(float_format=lambda x: f"{x:.0f}"))
print("\nDirect weight onto MDN from the DN types asked about:")
for t in ("DNp01", "DNp02", "DNp04", "DNp11", "DNp03", "DNp05", "DNp06", "DNp07", "DNp09", "DNp10", "DNp12"):
    m = ptype == t; print(f"  {t:6s} neurons in W: {int(m.sum()):2d} (DN set: {int((m & is_dn).sum())}) | weight onto MDN: {pre_w[m].sum():8.1f}")
dn_nz = g[g.dn == True]; print(f"\nAll DN types with a direct synapse onto MDN ({len(dn_nz)} types):"); print(dn_nz.head(15).to_string(float_format=lambda x: f"{x:.0f}") if len(dn_nz) else "  none")

# 2) 2-hop: DN type -> any neuron -> MDN
print("\n2-hop weight (DN -> X -> MDN), DN types asked about:")
W2 = (W @ Wm).tocsr(); r2 = np.asarray(W2.sum(1)).ravel()
for t in ("DNp01", "DNp02", "DNp04", "DNp11"): m = ptype == t; print(f"  {t:6s} {r2[m].sum():10.1f}")
# intermediates for DNp02/04/11/01
for t in ("DNp01", "DNp02", "DNp04", "DNp11"):
    m = np.where(ptype == t)[0]
    if not len(m): continue
    via = np.asarray((W[m].multiply(pre_w[None, :])).sum(0)).ravel(); top = np.argsort(via)[::-1][:5]; top = [i for i in top if via[i] > 0]
    print(f"  {t} -> X -> MDN, top intermediates: " + (", ".join(f"{ptype[i]}({via[i]:.0f})" for i in top) if top else "none"))

# 3) looming pathway: LC4 + LPLC2 -> MDN over 1-3 hops
root2row = dict(zip(cls.root_id.values, np.arange(N))); lc = {t: np.array([root2row[r] for r in vis[vis.type == t].root_id if r in root2row]) for t in ("LC4", "LPLC2")}
print("\nLooming pathway (LC4 / LPLC2) -> MDN: total path weight over 1 / 2 / 3 hops (paths of that exact length):")
for t, rows in lc.items():
    A = W[rows]; h1 = float(A[:, mdn].sum()); A2 = (A @ W).tocsr(); h2 = float(A2[:, mdn].sum()); h3 = float((A2 @ W).tocsr()[:, mdn].sum()); print(f"  {t:6s} ({len(rows)} neurons): {h1:12.1f} / {h2:12.1f} / {h3:14.1f}")
A2 = (W[np.concatenate(list(lc.values()))] @ W).tocsr(); mid = np.asarray(A2.sum(0)).ravel() * pre_w; mid_dn = mid * is_dn; top = np.argsort(mid_dn)[::-1][:6]
print("  2-hop LC4/LPLC2 -> DN -> MDN, intermediate DN types: " + (", ".join(f"{ptype[i]}({mid_dn[i]:.0f})" for i in top if mid_dn[i] > 0) or "none"))
print("  strongest direct targets of LC4/LPLC2 among DNs (weight): " + ", ".join(f"{ptype[i]}({v:.0f})" for i, v in sorted(((i, float(W[np.concatenate(list(lc.values()))][:, i].sum())) for i in out_idx), key=lambda x: -x[1])[:8] if v > 0))

# 4) proper 2-hop intermediates LC4/LPLC2 -> X -> MDN (X any neuron): contribution of X = (weight LC -> X) x (weight X -> MDN)
print("\n2-hop LC4/LPLC2 -> X -> MDN, strongest intermediates X (type, is DN, path weight), per source:")
for t, rows in lc.items():
    via = np.asarray(W[rows].sum(0)).ravel() * pre_w; dfv = pd.DataFrame(dict(type=ptype, dn=is_dn, v=via)); dfv = dfv[dfv.v != 0].groupby("type").agg(v=("v", "sum"), dn=("dn", "max"), n=("v", "size")).sort_values("v", ascending=False)
    pos, neg = dfv[dfv.v > 0], dfv[dfv.v < 0].sort_values("v")
    print(f"  {t}: net {via.sum():.0f}; excitatory paths {pos.v.sum():.0f}, inhibitory paths {neg.v.sum():.0f}; via DN intermediates: {dfv[dfv.dn == True].v.sum():.0f}")
    print("     top +: " + ", ".join(f"{i}({r.v:.0f}{', DN' if r.dn else ''})" for i, r in pos.head(6).iterrows()) + "   | top -: " + ", ".join(f"{i}({r.v:.0f})" for i, r in neg.head(3).iterrows()))
