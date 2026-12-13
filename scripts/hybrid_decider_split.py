"""Which part first triggered each graded_hybrid trial: M_cum == 1 at the first frozen step = radial front-end
(sim_hybrid.run_hybrid marks front-end-decided steps), else graded DNp01.  python scripts/hybrid_decider_split.py DIR"""
import glob, sys
import pandas as pd
n = {}
for f in sorted(glob.glob(f"{sys.argv[1]}/graded_hyb_*_[LCR].csv")):
    d = pd.read_csv(f); side = "centre" if f.endswith("_C.csv") else "side"; fr = d.index[d.frozen > 0]
    who = "neither" if not len(fr) else ("front-end" if d.M_cum[fr[0]] == 1 else "DNp01")
    n[(side, who)] = n.get((side, who), 0) + 1
print(sys.argv[1], {f"{s}/{w}": v for (s, w), v in sorted(n.items())})
