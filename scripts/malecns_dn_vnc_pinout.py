"""DN -> VNC pinout from MaleCNS v1.0 (traced, >= 5 synapses/edge), aggregated by type.
Usage: python -I scripts/malecns_dn_vnc_pinout.py <malecns_dir> <out_csv>
CSV: dn_type (MaleCNS), dn_flywireType, vnc_type, vnc_superclass, n_edges, synapses, consensus_nt (of DN)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import safe_open

mc, out = Path(sys.argv[1]), Path(sys.argv[2])
VNC = {"vnc_intrinsic", "vnc_sensory", "vnc_motor", "vnc_efferent", "vnc_endocrine", "vnc_tbc", "vnc_sensory_tbc"}
DN = {"descending_neuron", "descending_neuron_tbc", "sensory_descending", "efferent_descending"}
nr = pd.read_parquet(mc / "neurons.parquet")
nr = nr[nr.status == "Traced"].set_index("body_id")
nt = pd.read_parquet(mc / "neurotransmitters.parquet").set_index("body").consensus_nt
with safe_open(str(mc / "model.safetensors"), "np") as f:
    nid = f.get_tensor("neuron_id")
    cnt = f.get_tensor("synapse_count")
    k = cnt >= 5
    src, dst, cnt = nid[f.get_tensor("edge_src")[k]], nid[f.get_tensor("edge_dst")[k]], cnt[k]
sc, dc = nr.superclass.reindex(src).values, nr.superclass.reindex(dst).values
m = np.isin(sc, list(DN)) & np.isin(dc, list(VNC))
e = pd.DataFrame({"src": src[m], "dst": dst[m], "syn": cnt[m]})
e["dn_type"] = nr.type.reindex(e.src).values
e["dn_flywireType"] = nr.flywireType.reindex(e.src).values
e["vnc_type"] = nr.type.reindex(e.dst).fillna("untyped").values
e["vnc_superclass"] = dc[m]
p = (e.groupby(["dn_type", "dn_flywireType", "vnc_type", "vnc_superclass"], dropna=False)
      .agg(n_edges=("syn", "size"), synapses=("syn", "sum")).reset_index()
      .sort_values(["dn_type", "synapses"], ascending=[True, False]))
p["dn_nt"] = p.dn_type.map(pd.Series(nt.reindex(nr.index).values, index=nr.type.values).groupby(level=0).first())
p.to_csv(out, index=False)
print(f"{len(p)} rows, {p.dn_type.nunique()} DN types, {p.synapses.sum()} synapses -> {out}")
for t in ("DNp01", "DNa01", "DNa02"):
    s = p[p.dn_type == t]
    tot = s.synapses.sum()
    mot = s[s.vnc_superclass == "vnc_motor"].synapses.sum()
    print(f"\n{t}: {tot} synapses to VNC ({mot} direct to motor neurons); top 8:")
    print(s.head(8)[["vnc_type", "vnc_superclass", "n_edges", "synapses"]].to_string(index=False))
