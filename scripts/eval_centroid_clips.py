"""Offline check of centroid_sector_score on the recorded clips (flow computed once per clip, all cutoffs evaluated from it).
    venv_flygym/Scripts/python.exe scripts/eval_centroid_clips.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expansion import centroid_sector_score, flow_of, foe_sector_score
from test_expansion import read_gray, synth

R, P = "outputs/camera_real/raw/", "outputs/camera_real/raw_paper_phone/"
CLIPS = [("webcam approach", R + "B_slow.mp4"), ("webcam approach", R + "B_med.mp4"), ("webcam approach", R + "B_fast.mp4"), ("webcam lateral", R + "H.mp4"),
         ("webcam moving light (A)", R + "A.mp4"), ("webcam static", R + "C.mp4"), ("phone approach", P + "B_med_1.mp4"), ("phone approach", P + "B_med_2.mp4"),
         ("phone approach", P + "B_med_3.mp4"), ("phone lateral", P + "H_clean_v2.mp4"), ("phone static", P + "C.mp4")]
CUTS = (0.1, 1.0); MINPIX = 20; THR = 0.35


print(f"\n{'clip':26s} {'cut':>4s} {'frames':>6s} | moving px p10/p50/p90 | valid(>={MINPIX}px) | mean score(valid) | %valid>{THR} | %all>{THR} | %valid>{THR} with min_pix 50")
for label, path in CLIPS:
    g = read_gray(path); fl = [flow_of(a, b) for a, b in zip(g[:-1], g[1:])]
    for cut in CUTS:
        npx = np.array([int((np.hypot(f[..., 0], f[..., 1]) > cut).sum()) for f in fl]); sc = np.array([centroid_sector_score(f, min_mag=cut, min_pix=MINPIX)[0] for f in fl]); v = npx >= MINPIX
        v50 = npx >= 50; a50 = (np.array([centroid_sector_score(f, min_mag=cut, min_pix=50)[0] for f in fl]) > THR)[v50].mean() if v50.any() else float("nan")
        fo = [foe_sector_score(f, cut, MINPIX) for f in fl]; fs = np.array([x[0] for x in fo]); fu = np.mean([x[3] == 'foe' for x in fo])
        print(f"FOE {label:22s} {cut:4.1f} valid {v.mean():4.0%} mean {fs[v].mean() if v.any() else float('nan'):+.2f} %valid>0.35 {(fs[v] > THR).mean() if v.any() else float('nan'):4.0%} %all>0.35 {(fs > THR).mean():4.0%} foe-used {fu:4.0%} [{Path(path).stem}]", flush=True)
        print(f"{label:26s} {cut:4.1f} {len(fl):6d} | {np.percentile(npx, 10):6.0f}/{np.percentile(npx, 50):6.0f}/{np.percentile(npx, 90):6.0f} | {v.mean():6.0%}     | {sc[v].mean() if v.any() else float('nan'):+.2f}              | {(sc[v] > THR).mean() if v.any() else float('nan'):6.0%}     | {(sc > THR).mean():6.0%}   | {a50:6.0%}   [{Path(path).stem}]", flush=True)
