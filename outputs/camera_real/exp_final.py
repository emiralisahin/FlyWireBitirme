"""Final phone analysis on the existing clips: C, B_med_1/2/3, H_clean_v2 (iPhone, fixed paper, moving camera), hfov 67.
Run: PYTHONPATH=. python outputs/camera_real/exp_final.py   -> prints the tables, writes outputs/camera_real/final_phone_*.csv"""
from functools import partial
import numpy as np, pandas as pd, cv2
from flysim.calibration import read_real, run_trigger, episodes, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming import LoomingFrontEnd
from flysim.looming_radial import RadialLoomingFrontEnd

R = "outputs/camera_real/raw_paper_phone/"; HF = 67.0; O = "outputs/camera_real/"
i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
names = ["C", "B_med_1", "B_med_2", "B_med_3", "H_clean_v2"]; B = names[1:4]; clips = {k: read_real(R + k + ".mp4", 320) for k in names}
FE = {"old": LoomingFrontEnd, "radial": RadialLoomingFrontEnd, "radial+norm": partial(RadialLoomingFrontEnd, contrast_normalize=True, eps=0.03)}
sk = int(SKIP_S * 30); S = {fe: {k: replay(fr, None, maps, HF, fps=nm, frontend=F) for k, (fr, ts, nm) in clips.items()} for fe, F in FE.items()}
mx = lambda fe, k: float(S[fe][k].M_avg.values[sk:].max())

# 1) signals
t1 = pd.DataFrame({fe: {k: mx(fe, k) for k in names} for fe in FE}); t1.to_csv(O + "final_phone_signal.csv")
print("TABLE 1  signal max (hfov 67)"); print(t1.to_string(float_format=lambda x: f"{x:.2e}"))
print("  H_clean_v2 / C (lateral motion over the static noise floor): " + ", ".join(f"{fe} {mx(fe, 'H_clean_v2') / mx(fe, 'C'):.1f}x" for fe in FE))
print("  B_med mean / C: " + ", ".join(f"{fe} {np.mean([mx(fe, b) for b in B]) / mx(fe, 'C'):.1f}x" for fe in FE))

# 2) ratios per take, mean +- std
rows = []
for fe in FE:
    b = np.array([mx(fe, k) for k in B]); h = mx(fe, "H_clean_v2")
    rows.append(dict(frontend=fe, take1=b[0], take2=b[1], take3=b[2], mean=b.mean(), std=b.std(ddof=1), cv=b.std(ddof=1) / b.mean(), H_clean_v2=h, ratio_mean=b.mean() / h, ratio_t1=b[0] / h, ratio_t2=b[1] / h, ratio_t3=b[2] / h, ratio_worst=b.min() / h))
t2 = pd.DataFrame(rows); t2.to_csv(O + "final_phone_ratios.csv", index=False)
print("\nTABLE 2  B_med per take, mean +- std (n=3, ddof=1), ratio to H_clean_v2"); print(t2.to_string(index=False, float_format=lambda x: f"{x:.2e}" if x < 0.1 else f"{x:.2f}"))
sens = pd.read_csv(O + "exp_batch1_ratios.csv")[["frontend", "ratio@65", "ratio@67", "ratio@70", "min_take_ratio@65", "min_take_ratio@67", "min_take_ratio@70"]]
print("  FOV sensitivity (same FOV for all clips; from exp_batch1):"); print(sens.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# 3) sanity geometry
def geom(fr):
    G = np.array(fr); thr = 0.5 * np.median(G[:30]); dark = G < thr; frac = dark.mean((1, 2)); H, W = G.shape[1:]; hh, edge = [], []
    for m in dark:
        n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); j = 1 + int(np.argmax(st[1:, 4]))
        x, y, w, h, a = st[j]; hh.append(h); edge.append(x <= 2 or y <= 2 or x + w >= W - 3 or y + h >= H - 3)
    return frac, np.array(hh), np.array(edge)
print("\nTABLE 3  sanity (paper = pixels below half the wall luminance)")
for k in names:
    fr, ts, nm = clips[k]; frac, hh, edge = geom(fr); t = np.arange(len(fr)) / nm
    if k in ("C", "H_clean_v2"):
        print(f"  {k:11s} dark fraction {frac.min():.3f}-{frac.max():.3f} ((max-min)/mean {(frac.max() - frac.min()) / frac.mean():.0%}); paper height {hh.min()}-{hh.max()} px ({hh.max() / hh.min():.2f}x); edge contact: {'none' if not edge.any() else f'{edge.mean():.0%} of frames'}")
    else:
        g = np.where(frac > 1.15 * frac[:30].mean())[0]
        print(f"  {k:11s} dark fraction {frac[:30].mean():.3f} -> {frac[-15:].mean():.3f} (max {frac.max():.3f}); paper height {hh[:30].mean():.0f} -> {hh[-15:].mean():.0f} px ({hh[-15:].mean() / hh[:30].mean():.2f}x, expected: the paper approaches); approach starts at {t[g[0]]:.1f} s; edge contact: {'none' if not edge.any() else f'first at {t[np.where(edge)[0][0]]:.1f} s'}")

# 4) freeze episodes with theta = 1.3 x max(C, H_clean_v2)
print("\nTABLE 4  freeze episodes with theta = 1.3 x max(C, H_clean_v2)")
det = []
for fe in ("radial+norm", "radial", "old"):
    th = 1.3 * max(mx(fe, "C"), mx(fe, "H_clean_v2")); line = f"  [{fe:11s}] theta {th:.2e}: "; cells = []
    for k in names:
        L = S[fe][k]; fr, ts, nm = clips[k]; fz, _ = run_trigger(L.t.values, L.M_avg.values, th); ep = episodes(L.t.values, fz)
        if k.startswith("B"):
            frac = geom(fr)[0]; t0 = np.where(frac > 1.15 * frac[:30].mean())[0][0] / nm
            cells.append(f"{k}: {len(ep)} ep" + (f", first at {ep[0][0]:.1f} s (approach start {t0:.1f} s, delay {ep[0][0] - t0:.1f} s), total frozen {sum(d for _, d in ep):.1f} s" if ep else " (not detected)"))
        else: cells.append(f"{k}: {len(ep)}")
    print(line + "; ".join(cells))
