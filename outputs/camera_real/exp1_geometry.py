"""Experiment 1: synthetic expanding disc composited onto the REAL static clip C (real wall + real sensor noise), through the real camera path
(Pinhole 60 deg, 320x180, same R1-6 retinotopic mapping, same front-end, delay = 1 frame). Run: PYTHONPATH=. python outputs/camera_real/exp1_geometry.py"""
import numpy as np, pandas as pd, cv2
from flysim.calibration import read_real
from flysim.camera_replay import Pinhole, neuron_azimuth, replay
R = "outputs/camera_real/raw/"; i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)

# 1) real hand contrast vs the wall, from B_fast / B_slow while the hand is still a partial object
for k in ("B_fast", "B_slow"):
    fr, ts, nom = read_real(R + k + ".mp4"); ref = np.median(np.array(fr[:20]), 0); out = []
    for j in range(len(fr)):
        m = np.abs(fr[j] - ref) > 0.08
        if 0.05 < m.mean() < 0.5: out.append(fr[j][m].mean() - ref[m].mean())
    print(f"{k}: real hand-minus-wall luminance (frames where the hand covers 5-50% of the image): median {np.median(out):+.3f}  range {np.min(out):+.3f}..{np.max(out):+.3f}  (n={len(out)}); wall ~{ref.mean():.3f}")

# 2) disc through the real path
bg, ts, nom = read_real(R + "C.mp4"); ref = np.median(np.array(bg), 0); H, W = bg[0].shape; cam = Pinhole(W, H, 60.0); xs, ys = np.meshgrid(np.arange(W), np.arange(H)); fps = nom
def composite(T, contrast, el_deg, still=2.0, S=0.10, d0=0.60, d1=0.08):
    out = []
    for i, f in enumerate(bg):
        t = i / fps; d = d0 if t < still else max(d0 + (d1 - d0) * (t - still) / T, d1); rho = np.arctan(S / d)
        cx = (W - 1) / 2; cy = (H - 1) / 2 - cam.f * np.tan(np.deg2rad(el_deg)); r = cam.f * np.tan(rho)
        m = cv2.GaussianBlur((((xs - cx) ** 2 + (ys - cy) ** 2) < r ** 2).astype(np.float32), (0, 0), 1.5)       # soft edge
        out.append(np.clip(f + contrast * m, 0, 1))
    return out
rows = []
for T, tn in ((1.5, "fast 1.5s"), (5.0, "slow 5s")):
    for el, en in ((0, "centred"), (-25, "from below")):
        for c, cn in ((-0.27, "dark -0.27 (synthetic-like)"), (+0.05, "faint +0.05 (real-like)")):
            L = replay(composite(T, c, el), None, maps, 60.0, fps=fps); a = L.M_avg.values[15:]
            rows.append(dict(approach=tn, geometry=en, contrast=cn, M_avg_max=a.max(), t_at_max=L.t.values[15:][a.argmax()])); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("outputs/camera_real/exp1_geometry.csv", index=False)
print("reference: real B takes 1.3e-3..2.3e-3 | real H 4.0e-3 | real A 7.2e-3 | synthetic B 2.7e-2 | thresholds C+H 5.2e-3, M_p95 9.1e-3, M_max 1.6e-2")
