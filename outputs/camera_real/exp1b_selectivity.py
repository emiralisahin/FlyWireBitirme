"""Experiment 1b: expansion vs lateral translation vs static, equal contrast, matched ANGULAR EDGE SPEED v (deg/s), through the real camera path on the real static clip C
(real wall + real sensor noise, Pinhole 60 deg 320x180, same front-end). Disc visible and still for 2 s, then moves; signal max taken after 1 s.
expansion: centred, radius 6 deg -> 40 deg at v.  translation: fixed radius R, centre -25 -> +25 deg at v.  static: radius 20 deg centred.
Run: PYTHONPATH=. python outputs/camera_real/exp1b_selectivity.py"""
import numpy as np, pandas as pd, cv2
from flysim.calibration import read_real
from flysim.camera_replay import Pinhole, neuron_azimuth, replay
R = "outputs/camera_real/raw/"; i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
bg, ts, nom = read_real(R + "C.mp4"); H, W = bg[0].shape; cam = Pinhole(W, H, 60.0); xs, ys = np.meshgrid(np.arange(W), np.arange(H)); fps = nom; STILL = 2.0
def clip(az_fn, rho_fn, contrast):
    out = []
    for i, f in enumerate(bg):
        t = i / fps; az, rho = az_fn(max(t - STILL, 0.0)), rho_fn(max(t - STILL, 0.0))
        cx = (W - 1) / 2 - cam.f * np.tan(np.deg2rad(az)); r = cam.f * np.tan(np.deg2rad(rho))
        m = cv2.GaussianBlur((((xs - cx) ** 2 + (ys - (H - 1) / 2) ** 2) < r ** 2).astype(np.float32), (0, 0), 1.5)
        out.append(np.clip(f + contrast * m, 0, 1))
    return out
def smax(frames):
    L = replay(frames, None, maps, 60.0, fps=fps); return float(L.M_avg.values[int(1.0 * fps):].max())
rows = []
for cn, c in (("dark -0.27", -0.27), ("faint +0.05", +0.05)):
    st = smax(clip(lambda s: 0.0, lambda s: 20.0, c))
    for v in (10, 20, 40):
        ex = smax(clip(lambda s: 0.0, lambda s: min(6 + v * s, 40.0), c))
        for Rr in (10, 20):
            tr = smax(clip(lambda s: min(-25 + v * s, 25.0), lambda s: Rr, c))
            rows.append(dict(contrast=cn, v_deg_s=v, trans_radius_deg=Rr, expansion=ex, translation=tr, static=st, ratio_exp_over_trans=ex / tr)); print(rows[-1], flush=True)
d = pd.DataFrame(rows); d.to_csv("outputs/camera_real/exp1b_selectivity.csv", index=False)
print(d.to_string(index=False, float_format=lambda x: f"{x:.2e}" if x < 1 else f"{x:.2f}"))
