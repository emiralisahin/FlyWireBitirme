"""Option A: FlyWire brain W + MaleCNS VNC block -> scratchpad W_alt.npz (default W untouched).

Added edges (MaleCNS v1.0, traced bodies, >= 5 synapses per edge, like FlyWire W):
  DN -> VNC, VNC -> VNC, VNC -> AN, VNC -> DN.
DN/AN are bridged to FlyWire by (flywireType, side); per-group synapses are split so that
a VNC target keeps its total input from a DN group (DN -> VNC: sum / k_flywire) and a
FlyWire AN/DN keeps the mean per-neuron input (VNC -> AN/DN: sum / k_malecns).
Sign by presynaptic consensus NT with the FlyWire rule (ACh/DA/OCT/5HT +, GABA/Glu/HA -).
Usage: python -I scripts/build_malecns_vnc_w.py <malecns_dir> <bitirme_data_dir> <out_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from safetensors.numpy import safe_open

mc_dir, data_dir, out_dir = map(Path, sys.argv[1:4])
VNC = {"vnc_intrinsic", "vnc_sensory", "vnc_motor", "vnc_efferent", "vnc_endocrine", "vnc_tbc", "vnc_sensory_tbc"}
DN = {"descending_neuron", "descending_neuron_tbc", "sensory_descending", "efferent_descending"}
AN = {"ascending_neuron", "sensory_ascending", "sensory_ascending_tbc", "efferent_ascending"}
SIGN = {"acetylcholine": 1, "dopamine": 1, "octopamine": 1, "serotonin": 1,
        "gaba": -1, "glutamate": -1, "histamine": -1}

# ---- MaleCNS tables
nr = pd.read_parquet(mc_dir / "neurons.parquet")
nr = nr[nr.status == "Traced"].set_index("body_id")
nt = pd.read_parquet(mc_dir / "neurotransmitters.parquet")
print("nt columns:", nt.columns.tolist())
idcol = "body_id" if "body_id" in nt else nt.columns[0]
nt = nt.set_index(idcol)
ntcol = "consensus_nt" if "consensus_nt" in nt else [c for c in nt.columns if "nt" in c][0]

with safe_open(str(mc_dir / "model.safetensors"), "np") as f:
    nid = f.get_tensor("neuron_id")
    cnt = f.get_tensor("synapse_count")
    keep = cnt >= 5
    cnt = cnt[keep]
    src = nid[f.get_tensor("edge_src")[keep]]
    dst = nid[f.get_tensor("edge_dst")[keep]]
del nid
sc = nr.superclass.reindex(src).values
dc = nr.superclass.reindex(dst).values
isV = lambda a: np.isin(a, list(VNC))
isD = lambda a: np.isin(a, list(DN))
isA = lambda a: np.isin(a, list(AN))
kinds = {"DN->VNC": isD(sc) & isV(dc), "VNC->VNC": isV(sc) & isV(dc),
         "VNC->AN": isV(sc) & isA(dc), "VNC->DN": isV(sc) & isD(dc)}
sel = np.zeros(len(src), bool)
for k, m in kinds.items():
    print(f"{k:9s} edges {m.sum():8d}  synapses {cnt[m].sum():9d}")
    sel |= m
src, dst, cnt, sc, dc = src[sel], dst[sel], cnt[sel].astype(np.float64), sc[sel], dc[sel]

# sign from presynaptic NT
ntv = nt[ntcol].reindex(src).fillna("unclear").str.lower().values
sgn = np.array([SIGN.get(x, 1) for x in ntv], np.float64)   # unclear -> +1 (reported below)
print("presyn NT of added edges (by synapses):",
      pd.Series(cnt, index=ntv).groupby(level=0).sum().astype(int).to_dict())

# ---- FlyWire side
cl = pd.read_csv(data_dir / "classification.csv.gz")
ty = pd.read_csv(data_dir / "consolidated_cell_types.csv.gz").set_index("root_id").primary_type
fw = pd.DataFrame({"i": np.arange(len(cl)), "type": ty.reindex(cl.root_id).values,
                   "side": cl.side.map({"left": "L", "right": "R", "center": "M"}).values})
N0 = len(cl)
fw_groups = {k: g.i.values for k, g in fw.dropna(subset=["type"]).groupby(["type", "side"])}
fw_by_type = {k: g.i.values for k, g in fw.dropna(subset=["type"]).groupby("type")}

def mc_group(body):
    r = nr.loc[body]
    side = r.somaSide if isinstance(r.somaSide, str) and r.somaSide in "LRM" else r.rootSide
    return r.flywireType, side

def fw_members(ftype, side):
    if not isinstance(ftype, str):
        return None
    m = fw_groups.get((ftype, side))
    return m if m is not None else fw_by_type.get(ftype)

# MaleCNS group sizes (for VNC -> AN/DN mean-per-neuron split)
bridge = nr[nr.superclass.isin(DN | AN)].copy()
bridge["side"] = np.where(bridge.somaSide.isin(["L", "R", "M"]), bridge.somaSide, bridge.rootSide)
k_mc = bridge.groupby(["flywireType", "side"]).size()

vnc_bodies = np.array(sorted(nr.index[nr.superclass.isin(VNC)]))
vidx = pd.Series(N0 + np.arange(len(vnc_bodies)), index=vnc_bodies)

rows, cols, vals = [], [], []
unmapped = {"DN": set(), "AN": set()}
mapped = {"DN": set(), "AN": set()}
for s, d, c, g, s_c, d_c in zip(src, dst, cnt, sgn, sc, dc):
    w = c * g
    if s_c in VNC and d_c in VNC:
        rows.append(vidx[s]); cols.append(vidx[d]); vals.append(w)
    elif s_c in DN:                       # DN -> VNC
        ft, sd = mc_group(s); m = fw_members(ft, sd)
        if m is None: unmapped["DN"].add(s); continue
        mapped["DN"].add(s)
        for i in m: rows.append(i); cols.append(vidx[d]); vals.append(w / len(m))
    else:                                 # VNC -> AN / DN
        kind = "AN" if d_c in AN else "DN"
        ft, sd = mc_group(d); m = fw_members(ft, sd)
        if m is None: unmapped[kind].add(d); continue
        mapped[kind].add(d)
        k = int(k_mc.get((ft, sd), 1))
        for i in m: rows.append(vidx[s]); cols.append(i); vals.append(w / k)

for k in ("DN", "AN"):
    print(f"{k}: bodies bridged {len(mapped[k])}, unmapped (no flywireType in FlyWire) {len(unmapped[k])}")
W0 = sp.load_npz(data_dir / "W.npz").tocsr()
N = N0 + len(vnc_bodies)
add = sp.coo_matrix((np.array(vals, np.float32), (rows, cols)), shape=(N, N)).tocsr()
add.sum_duplicates()
W0.resize((N, N))
Walt = (W0 + add).tocsr().astype(np.float32)
assert (Walt[:N0, :N0] != sp.load_npz(data_dir / "W.npz")).nnz == 0, "brain block changed"
out_dir.mkdir(parents=True, exist_ok=True)
sp.save_npz(out_dir / "W_alt.npz", Walt)
pd.DataFrame({"i": vidx.values, "body_id": vidx.index,
              "type": nr.type.reindex(vidx.index).values,
              "superclass": nr.superclass.reindex(vidx.index).values}).to_csv(out_dir / "vnc_index.csv", index=False)
print(f"W_alt {Walt.shape}, nnz {Walt.nnz} (brain {W0.nnz - 0}, added {add.nnz}), VNC neurons {len(vnc_bodies)}")
# self-check: DNp01 and AN_GNG_187 got VNC edges
for t in ("DNp01", "DNa01", "DNa02", "AN_GNG_187"):
    ii = fw_by_type.get(t, [])
    o = add[ii].sum() if len(ii) else 0; i_ = add[:, ii].sum() if len(ii) else 0
    print(f"  {t}: added out {o:+.0f}, added in {i_:+.0f}")
