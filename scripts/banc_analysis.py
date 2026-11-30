"""BANC connectivity check (data/banc/attributes.gz, connections.gz): DNp01 / MDN / motor neurons. Read-only; prints a report and writes outputs/banc/*.csv."""
import pandas as pd
from pathlib import Path
a = pd.read_csv("data/banc/attributes.gz"); c = pd.read_csv("data/banc/connections.gz", usecols=["pre_root_id", "post_root_id", "syn_count"])
e = c.groupby(["pre_root_id", "post_root_id"], as_index=False).syn_count.sum()           # sum over neuropils
lab = a.set_index("Root ID"); name = lambda i: str(lab.at[i, "Primary Cell Type"]) if i in lab.index else "?"
ids = lambda m: set(a.loc[m, "Root ID"])
ct = a["Primary Cell Type"].astype(str)
dnp01, mdn = ids(ct == "DNp01"), ids(ct == "MDN"); motor = ids(a["Super Class"] == "motor")
print(f"edges {len(e):,} (min syn_count {e.syn_count.min()}), DNp01 {len(dnp01)}, MDN {len(mdn)}, motor {len(motor)}")
def direct(src, dst): d = e[e.pre_root_id.isin(src) & e.post_root_id.isin(dst)]; return d
def top(src, n=10, by="cell type"):
    d = e[e.pre_root_id.isin(src)].copy(); d["post"] = d.post_root_id.map(name); d["cls"] = d.post_root_id.map(lambda i: lab.at[i, "Super Class"] if i in lab.index else "?")
    g = d.groupby(["post", "cls"], as_index=False).agg(syn=("syn_count", "sum"), n_neurons=("post_root_id", "nunique")).sort_values("syn", ascending=False); return g.head(n)
Path("outputs/banc").mkdir(parents=True, exist_ok=True)
print("\n1. DNp01 -> MDN direct:", direct(dnp01, mdn).syn_count.sum(), "synapses,", len(direct(dnp01, mdn)), "edges")
print("\n2. DNp01 top downstream targets (by cell type):"); t = top(dnp01, 15); print(t.to_string(index=False)); t.to_csv("outputs/banc/dnp01_targets.csv", index=False)
print("\n3. DNp01 -> motor direct:", direct(dnp01, motor).syn_count.sum(), "synapses")
print("4. MDN -> motor direct:", direct(mdn, motor).syn_count.sum(), "synapses"); print("   MDN top targets:"); t = top(mdn, 10); print(t.to_string(index=False)); t.to_csv("outputs/banc/mdn_targets.csv", index=False)
# 2-hop
d1 = e[e.pre_root_id.isin(dnp01)]; mid = set(d1.post_root_id)
h2m = e[e.pre_root_id.isin(mid) & e.post_root_id.isin(mdn)].merge(d1[["post_root_id", "syn_count"]].rename(columns={"post_root_id": "pre_root_id", "syn_count": "s1"}), on="pre_root_id")
print("\nDNp01 -> X -> MDN (2-hop): intermediates", h2m.pre_root_id.nunique(), "path weight sum(s1*s2) =", int((h2m.s1 * h2m.syn_count).sum()))
if len(h2m): print(h2m.assign(X=h2m.pre_root_id.map(name)).groupby("X").apply(lambda g: pd.Series({"s1": g.s1.sum(), "s2": g.syn_count.sum()})).sort_values("s2", ascending=False).head(8).to_string())
h2o = e[e.pre_root_id.isin(mid) & e.post_root_id.isin(motor)].merge(d1[["post_root_id", "syn_count"]].rename(columns={"post_root_id": "pre_root_id", "syn_count": "s1"}), on="pre_root_id")
print("\nDNp01 -> X -> motor (2-hop): intermediates", h2o.pre_root_id.nunique(), "motor neurons reached", h2o.post_root_id.nunique(), "total s2", h2o.syn_count.sum())
g = h2o.assign(X=h2o.pre_root_id.map(name), M=h2o.post_root_id.map(name)).groupby("X").agg(s1=("s1", "first"), s2=("syn_count", "sum")).sort_values("s2", ascending=False); print(g.head(8).to_string())
# MDN-related inputs: LC4/LPLC2/PVLP141 -> MDN
for p in ("LC4", "LPLC2", "PVLP141"):
    s = ids(ct == p); print(f"\n{p}: {len(s)} neurons; -> MDN direct {direct(s, mdn).syn_count.sum()}; -> DNp01 direct {direct(s, dnp01).syn_count.sum()}")
print("\nMDN top inputs:"); d = e[e.post_root_id.isin(mdn)].copy(); d["pre"] = d.pre_root_id.map(name); print(d.groupby("pre").syn_count.sum().sort_values(ascending=False).head(8).to_string())
