"""Is AN08B098 (axo-axonic input to DNp01) in our FlyWire W? Checks FlyWire
annotations, then BANC (brain + VNC). Writes outputs/axo_axonic_check.txt."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

from flysim.config import DATA_DIR, OUTPUT_DIR

lines = []
out = lambda s="": (lines.append(s), print(s))
t = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz")
cls = pd.read_csv(DATA_DIR / "classification.csv.gz")
names = pd.concat([t["primary_type"], t["additional_type(s)"]]).dropna().astype(str)
out(f"FlyWire annotations mentioning AN08B098: {int(names.str.contains('AN08B098').sum())}; "
    f"any type containing 'AN08': {int(names.str.contains('AN08').sum())}")

# ascending inputs to DNp01 in W, for comparison
ty = pd.Series(t["primary_type"].values, index=t["root_id"]).reindex(cls["root_id"]).fillna("").values
W = sp.load_npz(DATA_DIR / "W.npz").tocsc()
for j in np.where(ty == "DNp01")[0]:
    col = W[:, j]
    asc = [(ty[i], int(w)) for i, w in zip(col.indices, col.data) if cls["super_class"][i] == "ascending"]
    out(f"FlyWire W, DNp01 {cls['side'][j]}: ascending inputs {asc}")

a = pd.read_csv(DATA_DIR / "banc" / "attributes.gz", low_memory=False)
an = a[a["Primary Cell Type"] == "AN08B098"]
dn = set(a.loc[a["Primary Cell Type"] == "DNp01", "Root ID"])
out(f"BANC AN08B098: {len(an)} neurons, NT {an['Predicted NT type'].value_counts().to_dict()}, "
    f"{an['Community labels'].astype(str).str.contains('soma in VNC').sum()} with soma in VNC")
hits = pd.concat(ch[ch.pre_root_id.isin(set(an["Root ID"])) & ch.post_root_id.isin(dn)]
                 for ch in pd.read_csv(DATA_DIR / "banc" / "connections.gz", chunksize=2_000_000))
out(f"BANC AN08B098 -> DNp01: {int(hits.syn_count.sum())} synapses from "
    f"{hits.pre_root_id.nunique()} neurons, by neuropil {hits.groupby('neuropil').syn_count.sum().to_dict()}")
(OUTPUT_DIR / "axo_axonic_check.txt").write_text("\n".join(lines), encoding="utf-8")
