"""H_clean in isolation: file facts, paper geometry (dark area, bounding box, depth proxy) and front-end signals vs the old H.
Run: PYTHONPATH=. python outputs/camera_real/exp_hclean.py"""
import json
from functools import partial
import numpy as np, cv2
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from flysim.calibration import read_real, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming import LoomingFrontEnd
from flysim.looming_radial import RadialLoomingFrontEnd

RP, RH = "outputs/camera_real/raw_paper/", "outputs/camera_real/raw/"
i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)

# 1) file facts
cap = cv2.VideoCapture(RP + "H_clean.mp4"); W0, H0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); fps0 = cap.get(cv2.CAP_PROP_FPS); n0 = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
cj = json.load(open(RP + "H_clean.capture.json"))
fr, ts, nom = read_real(RP + "H_clean.mp4"); H, W = fr[0].shape; t = np.arange(len(fr)) / nom
print(f"FILE: {W0}x{H0}, container fps {fps0:.2f}, {n0} frames, duration {n0 / fps0:.1f} s | capture.json: fps {cj['fps']}, worst read gap {cj['worst_gap_ms']} ms | processed at {W}x{H}")

# 2) signals
FE = {"old": LoomingFrontEnd, "radial": RadialLoomingFrontEnd, "radial+norm(0.03)": partial(RadialLoomingFrontEnd, contrast_normalize=True, eps=0.03)}
sk = int(SKIP_S * 30); sig = {fe: replay(fr, None, maps, 60.0, fps=nom, frontend=F) for fe, F in FE.items()}
old_h = {"old": 1.47e-2, "radial": 3.40e-3, "radial+norm(0.03)": 8.53e-3}                      # earlier paper H (arm visible, paper entering/leaving), from exp_paper
print("\nSIGNAL MAX (after 0.5 s):  front-end | H_clean | old H | ratio new/old")
for fe in FE:
    m = float(sig[fe].M_avg.values[sk:].max()); print(f"  {fe:18s} {m:.2e} | {old_h[fe]:.2e} | {m / old_h[fe]:.2f}x   (peak at t={sig[fe].t.values[sk:][sig[fe].M_avg.values[sk:].argmax()]:.1f}s)")
ctx = {k: read_real(p)[0] for k, p in (("C", RH + "C.mp4"), ("A", RH + "A.mp4"), ("M", RH + "M.mp4"))}
print("  context (same front-ends): " + "; ".join(f"{k} " + "/".join(f"{float(replay(v, None, maps, 60.0, fps=30.0, frontend=F).M_avg.values[sk:].max()):.1e}" for F in FE.values()) for k, v in ctx.items()) + "   [old/radial/radial+norm]")

# 3-5) paper geometry
G = np.array(fr); dark = G < 0.10
static = dark.mean(0) >= 0.95                                                          # always-dark pixels (head, clothing) are not the paper
print(f"\nstatic dark pixels excluded (head etc.): {static.mean():.1%} of the image")
frac, area_main, x0s, x1s, y0s, y1s, ncomp, ratio = [], [], [], [], [], [], [], []
for d in dark:
    d = d & ~static; frac.append(d.mean()); n, lab, st, _ = cv2.connectedComponentsWithStats(d.astype(np.uint8), connectivity=8)
    if n <= 1: area_main.append(0); x0s.append(np.nan); x1s.append(np.nan); y0s.append(np.nan); y1s.append(np.nan); ncomp.append(0); ratio.append(np.nan); continue
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); x, y, w, h, a = st[j]; area_main.append(a); x0s.append(x); x1s.append(x + w - 1); y0s.append(y); y1s.append(y + h - 1)
    big = int((st[1:, cv2.CC_STAT_AREA] > 0.01 * H * W).sum()); ncomp.append(big); ratio.append(a / max(d.sum(), 1))
frac, area_main, x0s, x1s, y0s, y1s, ratio = map(np.array, (frac, area_main, x0s, x1s, y0s, y1s, ratio)); ncomp = np.array(ncomp)
print(f"DARK-AREA FRACTION per frame: min {frac.min():.3f}, mean {frac.mean():.3f}, max {frac.max():.3f}; (max-min)/mean = {(frac.max() - frac.min()) / frac.mean():.0%}; p5-p95 {np.percentile(frac, 5):.3f}-{np.percentile(frac, 95):.3f}; std/mean {frac.std() / frac.mean():.0%}")
print(f"MAIN COMPONENT share of the dark area: mean {np.nanmean(ratio):.2f}, min {np.nanmin(ratio):.2f}; frames with >1 sizeable dark blob (arm/sleeve): {np.mean(ncomp > 1):.0%}")
tol = 2
touch = {"left": np.mean(x0s <= tol), "right": np.mean(x1s >= W - 1 - tol), "top": np.mean(y0s <= tol), "bottom": np.mean(y1s >= H - 1 - tol)}
print("BOUNDING BOX of the main dark region: x " + f"{np.nanmin(x0s):.0f}..{np.nanmax(x1s):.0f} of {W}, y {np.nanmin(y0s):.0f}..{np.nanmax(y1s):.0f} of {H}; fraction of frames touching an image edge: " + ", ".join(f"{k} {v:.0%}" for k, v in touch.items()))
wid = x1s - x0s + 1; hei = y1s - y0s + 1; cx = (x0s + x1s) / 2
print(f"PAPER SIZE: width {np.nanmin(wid):.0f}..{np.nanmax(wid):.0f} px (median {np.nanmedian(wid):.0f}), height {np.nanmin(hei):.0f}..{np.nanmax(hei):.0f} px (median {np.nanmedian(hei):.0f}); centre x range {np.nanmin(cx):.0f}..{np.nanmax(cx):.0f} px (travel {np.nanmax(cx) - np.nanmin(cx):.0f} px of {W})")
a_s = uniform_filter1d(np.nan_to_num(area_main.astype(float)), 9); rate = np.gradient(np.log(np.maximum(a_s, 1))) * nom   # relative area growth per second
print(f"DEPTH PROXY (log main-area growth rate, 1/s): mean {rate.mean():+.3f}, std {rate.std():.3f}, p95 |rate| {np.percentile(np.abs(rate), 95):.3f}, max |rate| {np.abs(rate).max():.3f}; fraction of frames growing faster than +10%/s: {np.mean(rate > 0.10):.0%}; area max/min (p5-p95) {np.percentile(a_s, 95) / max(np.percentile(a_s, 5), 1):.2f}")
for fe in ("radial+norm(0.03)",):
    a = sig[fe].M_avg.values; j = sk + int(a[sk:].argmax()); print(f"At the {fe} peak (t={t[j]:.1f}s): paper area growth {rate[j]:+.2f}/s, centre x {cx[j]:.0f}, touches: L{int(x0s[j] <= tol)} R{int(x1s[j] >= W - 1 - tol)} T{int(y0s[j] <= tol)} B{int(y1s[j] >= H - 1 - tol)}")

fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
ax[0].plot(t, frac); ax[0].set_ylabel("dark fraction"); ax[1].plot(t, x0s, label="x0"); ax[1].plot(t, x1s, label="x1"); ax[1].plot(t, y0s, label="y0"); ax[1].plot(t, y1s, label="y1"); ax[1].axhline(W - 1, ls=":", c="gray"); ax[1].legend(ncol=4); ax[1].set_ylabel("bbox px")
ax[2].plot(t, rate); ax[2].axhline(0, c="gray"); ax[2].set_ylabel("area growth /s")
for fe in FE: ax[3].semilogy(t, sig[fe].M_avg + 1e-9, label=fe)
ax[3].legend(); ax[3].set_ylabel("M_avg"); ax[3].set_xlabel("t (s)"); fig.tight_layout(); fig.savefig("outputs/camera_real/h_clean_diag.png", dpi=75)
