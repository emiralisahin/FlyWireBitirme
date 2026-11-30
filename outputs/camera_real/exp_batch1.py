"""Phone Batch 1: C + B_med_1/2/3 vs the lateral baseline H_clean_v2 (all iPhone, same stored orientation, same conversion).
Run: PYTHONPATH=. python outputs/camera_real/exp_batch1.py"""
from functools import partial
import numpy as np, pandas as pd, cv2
from scipy.ndimage import uniform_filter1d
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from flysim.calibration import read_real, run_trigger, episodes, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming import LoomingFrontEnd
from flysim.looming_radial import RadialLoomingFrontEnd

R = "outputs/camera_real/raw_paper_phone/"; HF = 67.0
i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
names = ["C", "B_med_1", "B_med_2", "B_med_3", "H_clean_v2"]; clips = {k: read_real(R + k + ".mp4", 320) for k in names}
FE = {"old": LoomingFrontEnd, "radial": RadialLoomingFrontEnd, "radial+norm": partial(RadialLoomingFrontEnd, contrast_normalize=True, eps=0.03)}
sk = int(SKIP_S * 30)

# luminance / contrast per clip (exposure consistency between the baseline and the new clips)
print("LUMINANCE (first 1 s): clip | wall median | paper median | wall/paper contrast ratio | duration s")
for k, (fr, ts, nm) in clips.items():
    g = np.array(fr[:30]); wall = float(np.median(g)); paper = float(np.median(g[g < 0.5 * wall])) if (g < 0.5 * wall).any() else float("nan")
    print(f"  {k:11s} {wall:.3f} | {paper:.3f} | {wall / paper:.1f}x | {len(fr) / nm:.1f}")

S = {}                                                                                  # S[hfov][fe][clip] = replay log
for hf in (65.0, HF, 70.0):
    S[hf] = {fe: {k: replay(fr, None, maps, hf, fps=nm, frontend=F) for k, (fr, ts, nm) in clips.items()} for fe, F in FE.items()}
mx = lambda hf, fe, k: float(S[hf][fe][k].M_avg.values[sk:].max())

print(f"\n=== SIGNAL MAX per clip, hfov {HF:.0f} ===")
tab = pd.DataFrame({fe: {k: mx(HF, fe, k) for k in names} for fe in FE}); print(tab.to_string(float_format=lambda x: f"{x:.2e}")); tab.to_csv("outputs/camera_real/exp_batch1_signal.csv")
print("\n=== B_med takes: mean +- std (n=3, ddof=1) and ratio to H_clean_v2 (hfov 65 / 67 / 70) ===")
rows = []
for fe in FE:
    cells = []
    for hf in (65.0, HF, 70.0):
        b = np.array([mx(hf, fe, f"B_med_{i}") for i in (1, 2, 3)]); h = mx(hf, fe, "H_clean_v2"); cells.append((b.mean(), b.std(ddof=1), h, b.mean() / h, b.min() / h))
        if hf == HF: bm, bs, hh = b.mean(), b.std(ddof=1), h
    rows.append(dict(frontend=fe, B_mean=bm, B_std=bs, B_cv=bs / bm, H_clean_v2=hh, **{f"ratio@{int(hf)}": c[3] for hf, c in zip((65, 67, 70), cells)}, **{f"min_take_ratio@{int(hf)}": c[4] for hf, c in zip((65, 67, 70), cells)}))
r = pd.DataFrame(rows); print(r.to_string(index=False, float_format=lambda x: f"{x:.2e}" if x < 0.1 else f"{x:.2f}")); r.to_csv("outputs/camera_real/exp_batch1_ratios.csv", index=False)
for fe in ("radial", "radial+norm"):
    rr = r[r.frontend == fe].iloc[0]; print(f"  {fe}: mean/H = {rr['ratio@67']:.2f}x at 67 deg -> {'CLEARS' if rr['ratio@67'] >= 2 else 'does NOT clear'} 2x; at 65 / 70 deg: {rr['ratio@65']:.2f}x / {rr['ratio@70']:.2f}x; worst single take at 67: {rr['min_take_ratio@67']:.2f}x")

print("\n=== THRESHOLD = 1.3 x max(C, H_clean_v2) (per front-end, hfov 67): freeze episodes (onset s, duration s) ===")
for fe in FE:
    th = 1.3 * max(mx(HF, fe, "C"), mx(HF, fe, "H_clean_v2")); out = {}
    for k in names:
        L = S[HF][fe][k]; fz, _ = run_trigger(L.t.values, L.M_avg.values, th); out[k] = episodes(L.t.values, fz)
    print(f"  [{fe}] theta {th:.2e}: " + "; ".join(f"{k}: {len(v)}" + (f" {v}" if v and k.startswith('B') else "") for k, v in out.items()))

print("\n=== GEOMETRY ===")
def geom(fr, thr_frac=0.5):
    G = np.array(fr); thr = thr_frac * np.median(G[:30]); dark = G < thr; frac = dark.mean((1, 2)); X0, X1, Y0, Y1 = [], [], [], []
    for m in dark:
        n, lab, st, cen = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8); j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])) if n > 1 else None
        if j is None: X0.append(np.nan); X1.append(np.nan); Y0.append(np.nan); Y1.append(np.nan)
        else: x, y, w, h, a = st[j]; X0.append(x); X1.append(x + w - 1); Y0.append(y); Y1.append(y + h - 1)
    return frac, np.array(X0), np.array(X1), np.array(Y0), np.array(Y1)
dpp = HF / 320.0
for k in names:
    fr, ts, nm = clips[k]; H, W = fr[0].shape; t = np.arange(len(fr)) / nm; frac, X0, X1, Y0, Y1 = geom(fr); tol = 2
    edge = (X0 <= tol) | (X1 >= W - 1 - tol) | (Y0 <= tol) | (Y1 >= H - 1 - tol); wid = (X1 - X0 + 1) * dpp
    s = f"  {k:11s} dark fraction {frac.min():.3f}..{frac.max():.3f} (start {frac[:15].mean():.3f}, end {frac[-10:].mean():.3f}); paper width {np.nanmin(wid):.0f}..{np.nanmax(wid):.0f} deg"
    if k.startswith("B"):
        grow = np.where(frac > 1.15 * frac[:30].mean())[0]; t0 = t[grow[0]] if len(grow) else float("nan")
        es = np.gradient(uniform_filter1d(np.nan_to_num(wid), 5)) * nm / 2                  # one edge, deg/s
        s += f"; approach starts (area +15%) at {t0:.1f}s; edge speed (one edge) p50 {np.nanpercentile(es[grow[0]:], 50):.0f} / p95 {np.nanpercentile(es[grow[0]:], 95):.0f} deg/s" if len(grow) else ""
        e = np.where(edge)[0]; s += f"; edge contact: {'none' if not len(e) else f'first at {t[e[0]]:.1f}s (paper width {wid[e[0]]:.0f} deg, {edge.mean():.0%} of frames)'}"
    else:
        s += f"; edge contact: {'none' if not edge.any() else f'{edge.mean():.0%} of frames'}"
    print(s)

print("\n=== WHERE THE B_med SIGNAL PEAKS (radial+norm, hfov 67) vs the approach ===")
for i in (1, 2, 3):
    k = f"B_med_{i}"; L = S[HF]["radial+norm"][k]; fr, ts, nm = clips[k]; frac = geom(fr)[0]; t = L.t.values; j = sk + int(L.M_avg.values[sk:].argmax())
    print(f"  {k}: peak {L.M_avg.values[j]:.2e} at t={t[j]:.1f}s, dark fraction there {frac[j]:.3f} (start {frac[:30].mean():.3f}, max {frac.max():.3f} at t={t[frac.argmax()]:.1f}s)")

fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=False)
for k in names:
    L = S[HF]["radial+norm"][k]; ax[0].semilogy(L.t, L.M_avg + 1e-9, label=k)
ax[0].legend(); ax[0].set_ylabel("M_avg radial+norm")
for k in names:
    L = S[HF]["radial"][k]; ax[1].semilogy(L.t, L.M_avg + 1e-9, label=k)
ax[1].set_ylabel("M_avg radial")
for k in names[1:4]:
    ax[2].plot(np.arange(len(clips[k][0])) / 30, geom(clips[k][0])[0], label=k)
ax[2].set_ylabel("dark fraction"); ax[2].legend(); fig.tight_layout(); fig.savefig("outputs/camera_real/batch1_diag.png", dpi=75)
