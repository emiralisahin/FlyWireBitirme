"""MaleCNS only: R7/R8 columns from Janelia's optic-column-type-assignments-v1.0.xlsx (data/).
Sheets 'Right OL' / 'Left OL': column ME_<side>_col_<p>_<q> -> R7 / R8 bodyId (-99 = none).
Writes data_malecns/column_assignment_r78.csv.gz = data_malecns/column_assignment.csv.gz with every R7/R8
row replaced by the table's column (p, q from the column name); other rows unchanged.
Use with RetinotopyParams(column_file="column_assignment_r78.csv.gz") under FLYSIM_DATA=malecns.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data_malecns"
xl = ROOT / "data" / "optic-column-type-assignments-v1.0.xlsx"
ca = pd.read_csv(D / "column_assignment.csv.gz")
vis = pd.read_csv(D / "visual_neuron_types.csv.gz")
rows = []
for sheet, hemi in (("Right OL", "right"), ("Left OL", "left")):
    d = pd.read_excel(xl, sheet_name=sheet)
    pq = d["column"].str.extract(r"ME_[LR]_col_(\d+)_(\d+)").astype(float)
    assert pq.notna().all().all(), "unexpected column name"
    for t in ("R7", "R8"):
        m = d[t] > 0
        rows.append(pd.DataFrame({"root_id": d.loc[m, t].astype(np.int64).values, "hemisphere": hemi, "type": t,
                                  "column_id": np.nan, "x": np.nan, "y": np.nan,
                                  "p": pq.loc[m, 0].values, "q": pq.loc[m, 1].values}))
    print(f"{sheet}: {len(d)} columns; R7 {int((d.R7 > 0).sum())}, R8 {int((d.R8 > 0).sum())} body ids")
new = pd.concat(rows)
assert new.root_id.is_unique
new = new[new.root_id.isin(vis.root_id)]
old = ca[ca.type.isin(["R7", "R8"])].merge(new[["root_id", "p", "q"]], on="root_id", suffixes=("", "_f"))
print(f"in MaleCNS: {len(new)} R7/R8; previously derived {len(old)}, same column {int(((old.p == old.p_f) & (old.q == old.q_f)).sum())}; "
      f"newly placed {len(new) - len(old)}")
out = pd.concat([ca[~ca.root_id.isin(new.root_id)], new])
out.to_csv(D / "column_assignment_r78.csv.gz", index=False)
print(f"wrote {D / 'column_assignment_r78.csv.gz'}: {len(out)} rows")
