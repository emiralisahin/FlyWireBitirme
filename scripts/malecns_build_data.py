"""Build data_malecns/ (Option B, PROJECT_STATE section 16.13): the FlyWire data files rebuilt from
MaleCNS v1.0 (traced bodies only, whole CNS: brain, optic lobes, VNC). data/ is never touched.

    python -I scripts/malecns_build_data.py <malecns_dir> [out_dir=data_malecns]

<malecns_dir> holds QuixiAI/MaleCNS model.safetensors, neurons.parquet, neurotransmitters.parquet.
Conventions copied from the FlyWire files so the pipeline runs unchanged:
- W.npz: W[pre, post] = signed synapse count, >= 5 synapses per edge. Sign from the neuron's NT
  (consensus_nt, else celltype_predicted_nt, else predicted_nt): GABA / glutamate -1, everything
  else +1. Histamine counts +1 (photoreceptors): the FlyWire predictions call most R cells
  cholinergic, so this keeps the visual drive excitatory as in the FlyWire model.
- root_id = MaleCNS body id; primary_type = flywireType when present (so every type name the code
  uses, e.g. DNp01, T4a, AN_GNG_187, R7, R8, R1-6, matches), else the MaleCNS type.
- io_idx: inputs = photoreceptors (R1-6, R7, R8) per eye; outputs = all descending neurons.
- column_assignment: p = assignedOlHex1, q = assignedOlHex2 where MaleCNS has them. Neurons that the
  pipeline needs in column space but MaleCNS leaves unassigned get the synapse-weighted mean column
  of their hex-assigned partners: R7 / R8 from their postsynaptic targets, T4 from presynaptic Mi1,
  T5 from presynaptic Tm1 (looming_brain.py already does the same for R1-6 with L1-L3).
- coordinates: soma location (MaleCNS voxels); photoreceptors have none (not used by the pipeline in
  MaleCNS mode: retinotopy uses columns).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from safetensors.numpy import safe_open

mc = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent.parent / "data_malecns"
out.mkdir(parents=True, exist_ok=True)

nr = pd.read_parquet(mc / "neurons.parquet")
nr = nr[nr.status == "Traced"].sort_values("body_id").reset_index(drop=True)
N = len(nr)
pos = pd.Series(np.arange(N), index=nr.body_id.values)
ptype = nr.flywireType.where(nr.flywireType.notna(), nr.type)
side = nr.somaSide.where(nr.somaSide.isin(["L", "R", "M"]), nr.rootSide)
side = side.map({"L": "left", "R": "right", "M": "center"})
print(f"traced neurons {N}; side known {side.notna().sum()}")

# ---- W
nt = pd.read_parquet(mc / "neurotransmitters.parquet").set_index("body")
ntn = nt.consensus_nt.where(nt.consensus_nt != "unclear", nt.celltype_predicted_nt)
ntn = ntn.where(ntn.notna() & (ntn != "unclear"), nt.predicted_nt)
ntn = ntn.reindex(nr.body_id).fillna("unknown").str.lower().values
sign = np.where(np.isin(ntn, ["gaba", "glutamate"]), -1.0, 1.0).astype(np.float32)
print("NT used:", pd.Series(ntn).value_counts().to_dict())
with safe_open(str(mc / "model.safetensors"), "np") as f:
    nid = f.get_tensor("neuron_id")
    cnt = f.get_tensor("synapse_count")
    k = cnt >= 5
    cnt = cnt[k]
    src = pos.reindex(nid[f.get_tensor("edge_src")[k]]).values
    dst = pos.reindex(nid[f.get_tensor("edge_dst")[k]]).values
del nid
ok = ~(np.isnan(src) | np.isnan(dst))
src, dst, cnt = src[ok].astype(np.int64), dst[ok].astype(np.int64), cnt[ok].astype(np.float32)
W = sp.csr_matrix((cnt * sign[src], (src, dst)), shape=(N, N), dtype=np.float32)
W.sum_duplicates()
sp.save_npz(out / "W.npz", W)
print(f"W {W.shape}, nnz {W.nnz}, negative {(W.data < 0).mean():.3f}")

# ---- annotation tables
SUPER = {"ol_intrinsic": "optic", "ol_sensory": "sensory", "cb_intrinsic": "central",
         "cb_sensory": "sensory", "cb_sensory_tbc": "sensory", "visual_projection": "visual_projection",
         "visual_projection_tbc": "visual_projection", "visual_centrifugal": "visual_centrifugal",
         "descending_neuron": "descending", "descending_neuron_tbc": "descending",
         "ascending_neuron": "ascending", "sensory_ascending": "sensory_ascending",
         "cb_motor": "motor", "cb_endocrine": "endocrine"}
sup = nr.superclass.map(SUPER).fillna(nr.superclass)
pd.DataFrame({"root_id": nr.body_id, "flow": np.nan, "super_class": sup, "class": nr["class"],
              "sub_class": nr.subclass, "hemilineage": np.nan, "side": side,
              "nerve": nr.entryNerve}).to_csv(out / "classification.csv.gz", index=False)
pd.DataFrame({"root_id": nr.body_id, "primary_type": ptype, "additional_type(s)": nr.type}).to_csv(
    out / "consolidated_cell_types.csv.gz", index=False)
vis = nr.superclass.isin(["ol_intrinsic", "ol_sensory", "visual_projection", "visual_projection_tbc",
                          "visual_centrifugal"])
pd.DataFrame({"root_id": nr.body_id[vis], "type": ptype[vis], "family": np.nan, "subsystem": np.nan,
              "category": np.nan, "side": side[vis]}).to_csv(out / "visual_neuron_types.csv.gz", index=False)
soma = nr.somaLocation.where(nr.somaLocation.notna(), nr.tosomaLocation)
has = soma.notna()
pd.DataFrame({"root_id": nr.body_id[has],
              "position": ["[" + " ".join(str(s).strip("[]").replace(",", " ").split()) + "]"
                           for s in soma[has]],
              "supervoxel_id": np.nan}).to_csv(out / "coordinates.csv.gz", index=False)
print(f"coordinates: {has.sum()} neurons with a soma location")

# ---- column assignment
p = nr.assignedOlHex1.values.astype(float)
q = nr.assignedOlHex2.values.astype(float)
direct = ~np.isnan(p)
Wa = abs(W)
def mean_col(rows, M):
    """synapse-weighted mean (p, q) over hex-assigned partners; M[row, partner]."""
    sub = M[rows][:, np.where(direct)[0]]
    w = np.asarray(sub.sum(1)).ravel()
    pp = np.asarray(sub @ p[direct]).ravel() / np.maximum(w, 1e-9)
    qq = np.asarray(sub @ q[direct]).ravel() / np.maximum(w, 1e-9)
    return np.where(w > 0, pp, np.nan), np.where(w > 0, qq, np.nan)
derived = []
rules = [(["R7", "R8"], Wa, None),                                   # R7/R8 -> their targets
         (["T4a", "T4b", "T4c", "T4d"], Wa.T.tocsr(), "Mi1"),        # presynaptic Mi1
         (["T5a", "T5b", "T5c", "T5d"], Wa.T.tocsr(), "Tm1")]        # presynaptic Tm1
for types, M, partner in rules:
    rows = np.where(ptype.isin(types).values & ~direct)[0]
    if partner is not None:
        keep = (ptype.values == partner) & direct
        M = (M @ sp.diags(keep.astype(np.float32))).tocsr()
    pp, qq = mean_col(rows, M)
    p[rows], q[rows] = pp, qq
    derived.append(rows)
    print(f"derived columns {types}: {np.isfinite(pp).sum()} of {len(rows)}")
keep = ~np.isnan(p)
ca = pd.DataFrame({"root_id": nr.body_id[keep], "hemisphere": side[keep], "type": ptype[keep],
                   "column_id": np.nan, "x": np.nan, "y": np.nan, "p": p[keep], "q": q[keep]})
ca = ca[ca.hemisphere.isin(["left", "right"])]
ca.to_csv(out / "column_assignment.csv.gz", index=False)
print(f"column_assignment: {len(ca)} rows; {ca.type.isin(['R7', 'R8']).sum()} R7/R8")

# ---- io_idx
pr = ptype.isin(["R1-6", "R7", "R8"]).values
in_left = np.where(pr & (side == "left").values)[0]
in_right = np.where(pr & (side == "right").values)[0]
out_idx = np.where(nr.superclass.isin(["descending_neuron", "descending_neuron_tbc"]).values)[0]
np.savez(out / "io_idx.npz", in_left=in_left, in_right=in_right, out_idx=out_idx)
print(f"io_idx: in_left {len(in_left)}, in_right {len(in_right)} (photoreceptors without a side: "
      f"{(pr & side.isna().values).sum()}), out_idx {len(out_idx)}")
for t in ("R1-6", "R7", "R8"):
    m = (ptype == t).values
    print(f"  {t}: {m.sum()} traced (L {(m & (side == 'left').values).sum()}, R {(m & (side == 'right').values).sum()})")
