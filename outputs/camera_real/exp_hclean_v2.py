"""H_clean_v2 (iPhone, fixed paper on the wall, moving camera) in isolation. Run: PYTHONPATH=. python outputs/camera_real/exp_hclean_v2.py [hfov]"""
import sys
from functools import partial
import numpy as np, cv2
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from flysim.calibration import read_real, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming import LoomingFrontEnd
from flysim.looming_radial import RadialLoomingFrontEnd

HF = float(sys.argv[1]) if len(sys.argv) > 1 else 67.0
ORIG, MP4 = "outputs/camera_real/raw_paper_phone/orig/H_clean_v2.mov", "outputs/camera_real/raw_paper_phone/H_clean_v2.mp4"
i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)

# a) file facts + read stalls from the ORIGINAL timestamps
c = cv2.VideoCapture(ORIG); c.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0); pts = []
while c.grab(): pts.append(c.get(cv2.CAP_PROP_POS_MSEC))
c.release(); d = np.diff(pts); med = np.median(d)
print(f"a) ORIGINAL: HEVC 10-bit HLG HDR, 1920x1080 stored, {len(pts)} frames, {pts[-1] / 1000:.1f} s, median dt {med:.1f} ms ({1000 / med:.1f} fps), worst gap {d.max():.1f} ms, gaps > 1.5x median: {(d > 1.5 * med).sum()}")
fr, ts, nom = read_real(MP4, 320); H, W = fr[0].shape; t = np.arange(len(fr)) / nom
print(f"   CONVERTED: {MP4} -> {len(fr)} frames at {nom:.1f} fps, {len(fr) / nom:.1f} s, analysed at {W}x{H} (from 640x360), hfov {HF:.0f} deg")

# b) signals
FE = {"old": LoomingFrontEnd, "radial": RadialLoomingFrontEnd, "radial+norm(0.03)": partial(RadialLoomingFrontEnd, contrast_normalize=True, eps=0.03)}
sk = int(SKIP_S * 30); sig = {}; print("b) SIGNAL MAX (after 0.5 s), hfov 65 / 67 / 70:")
for fe, F in FE.items():
    r = {hf: replay(fr, None, maps, hf, fps=nom, frontend=F) for hf in (65.0, HF, 70.0)}; sig[fe] = r[HF]
    mx = {hf: float(v.M_avg.values[sk:].max()) for hf, v in r.items()}; print(f"   {fe:18s} {mx[65.0]:.2e} / {mx[HF]:.2e} / {mx[70.0]:.2e}   (peak at t={t[sk:][r[HF].M_avg.values[sk:].argmax()]:.1f}s at hfov {HF:.0f})")

# c-e) paper geometry
G = np.array(fr); thr = 0.5 * np.median(G[:30]); dark = G < thr
print(f"c-e) paper = pixels below {thr:.3f} (half the wall luminance {np.median(G[:30]):.3f}); static dark pixels (>=95% of frames): {(dark.mean(0) >= 0.95).mean():.1%}")
frac = dark.mean((1, 2)); X0, X1, Y0, Y1, CX, CY, MAINR = [], [], [], [], [], [], []
for m in dark:
    n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    if n <= 1: X0.append(np.nan); X1.append(np.nan); Y0.append(np.nan); Y1.append(np.nan); CX.append(np.nan); CY.append(np.nan); MAINR.append(np.nan); continue
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); x, y, w, h, a = st[j]; X0.append(x); X1.append(x + w - 1); Y0.append(y); Y1.append(y + h - 1); CX.append(cen[j][0]); CY.append(cen[j][1]); MAINR.append(a / max(m.sum(), 1))
X0, X1, Y0, Y1, CX, CY, MAINR = map(np.array, (X0, X1, Y0, Y1, CX, CY, MAINR)); hei = Y1 - Y0 + 1; wid = X1 - X0 + 1
v_dark = (frac.max() - frac.min()) / frac.mean()
print(f"c) DARK-AREA FRACTION: min {frac.min():.3f}, max {frac.max():.3f}, mean {frac.mean():.3f}, std/mean {frac.std() / frac.mean():.0%}, (max-min)/mean {v_dark:.0%}  [rule: < 20%]; main component share of dark area: mean {np.nanmean(MAINR):.2f}, min {np.nanmin(MAINR):.2f}")
print(f"d) PAPER HEIGHT: min {np.nanmin(hei):.0f}, max {np.nanmax(hei):.0f} px, ratio {np.nanmax(hei) / np.nanmin(hei):.2f}x (p5-p95 ratio {np.nanpercentile(hei, 95) / np.nanpercentile(hei, 5):.2f}x)  [rule: < 1.2x]; width {np.nanmin(wid):.0f}..{np.nanmax(wid):.0f} px")
tol = 2; edges = {"left": X0 <= tol, "right": X1 >= W - 1 - tol, "top": Y0 <= tol, "bottom": Y1 >= H - 1 - tol}; anyedge = np.zeros(len(t), bool)
for k, e in edges.items():
    anyedge |= e; idx = np.where(e)[0]
    print(f"e) touches {k:6s} edge: {e.mean():.0%} of frames" + (f"; timestamps {t[idx[0]]:.1f}-{t[idx[-1]]:.1f} s ({len(idx)} frames)" if len(idx) else ""))
print(f"   ANY edge contact: {'YES' if anyedge.any() else 'no'}" + (f" ({anyedge.mean():.0%} of frames)" if anyedge.any() else "") + f"; bounding box x {np.nanmin(X0):.0f}..{np.nanmax(X1):.0f} of {W}, y {np.nanmin(Y0):.0f}..{np.nanmax(Y1):.0f} of {H}")

# f) shake: residual of the paper centroid after removing the slow sweep
dpp = HF / W                                                                            # degrees per analysed pixel (horizontal)
sx, sy = uniform_filter1d(CX, 15), uniform_filter1d(CY, 15); rx, ry = CX - sx, CY - sy
vx = np.gradient(uniform_filter1d(CX, 7)) * nom * dpp
rev = int((np.diff(np.sign(vx[np.abs(vx) > 2])) != 0).sum())
print(f"f) SWEEP: centre x {np.nanmin(CX):.0f}..{np.nanmax(CX):.0f} px ({(np.nanmax(CX) - np.nanmin(CX)) * dpp:.0f} deg of {HF:.0f}), speed p50 {np.nanpercentile(np.abs(vx), 50):.0f} / p95 {np.nanpercentile(np.abs(vx), 95):.0f} deg/s, direction reversals {rev}; vertical centre range {np.nanmin(CY):.0f}..{np.nanmax(CY):.0f} px ({(np.nanmax(CY) - np.nanmin(CY)) * dpp:.1f} deg)")
jit = np.hypot(np.gradient(rx), np.gradient(ry)) * nom * dpp
print(f"   SHAKE: residual after 0.5 s smoothing: x RMS {np.nanstd(rx) * dpp:.2f} deg, y RMS {np.nanstd(ry) * dpp:.2f} deg; high-frequency speed p50 {np.nanpercentile(jit, 50):.1f} / p99 {np.nanpercentile(jit, 99):.1f} deg/s; frames > 4 sigma of the speed: {int((jit > np.nanmean(jit) + 4 * np.nanstd(jit)).sum())}")
a = sig["radial"].M_avg.values; ok = ~np.isnan(jit) & (np.arange(len(a)) > 20)
best = max((np.corrcoef(np.roll(np.nan_to_num(jit), L)[ok], a[ok])[0, 1], L) for L in range(-6, 7)); bl = max((np.corrcoef(np.roll(np.nan_to_num(np.abs(vx)), L)[ok], a[ok])[0, 1], L) for L in range(-6, 7))
print(f"   radial signal vs shake speed: r={best[0]:+.2f} (lag {best[1]}); vs |sweep speed|: r={bl[0]:+.2f} (lag {bl[1]}); radial trace spikes (>5x its median): {int((a[sk:] > 5 * np.median(a[sk:])).sum())} frames")

# comparison
print("\nCOMPARISON (old / radial / radial+norm):")
print("   old H (webcam, arm visible, paper entering/leaving) : 1.47e-2 / 3.40e-3 / 8.53e-3")
print("   H_clean (webcam, elbow arc)                          : 1.08e-2 / 2.31e-3 / 4.54e-3")
print("   H_clean_v2 (iPhone, fixed paper, moving camera)      : " + " / ".join(f"{float(sig[fe].M_avg.values[sk:].max()):.2e}" for fe in FE))
print("   context webcam: A 7.2e-3 / 1.1e-3 / 1.1e-3, C 6.7e-5 / 5.1e-5 / 4.0e-5  (different camera: not directly comparable)")

# decision rule
ok1, ok2, ok3 = v_dark < 0.20, np.nanmax(hei) / np.nanmin(hei) < 1.2, not anyedge.any()
print(f"\nDECISION RULE: dark-area variation {v_dark:.0%} (<20%): {'PASS' if ok1 else 'FAIL'} | height ratio {np.nanmax(hei) / np.nanmin(hei):.2f}x (<1.2x): {'PASS' if ok2 else 'FAIL'} | no edge contact: {'PASS' if ok3 else 'FAIL'}")

fig, ax = plt.subplots(4, 1, figsize=(11, 10), sharex=True)
ax[0].plot(t, frac); ax[0].set_ylabel("dark fraction"); ax[1].plot(t, X0, label="x0"); ax[1].plot(t, X1, label="x1"); ax[1].plot(t, Y0, label="y0"); ax[1].plot(t, Y1, label="y1"); ax[1].axhline(W - 1, ls=":", c="gray"); ax[1].axhline(H - 1, ls=":", c="gray"); ax[1].legend(ncol=4); ax[1].set_ylabel("bbox px")
ax[2].plot(t, rx * dpp, label="x resid"); ax[2].plot(t, ry * dpp, label="y resid"); ax[2].legend(); ax[2].set_ylabel("shake (deg)")
for fe in FE: ax[3].semilogy(t, sig[fe].M_avg + 1e-9, label=fe)
ax[3].legend(); ax[3].set_ylabel("M_avg"); ax[3].set_xlabel("t (s)"); fig.tight_layout(); fig.savefig("outputs/camera_real/h_clean_v2_diag.png", dpi=75)
