"""Experiment 1 grid (hand-sized disc, centred vs from below, dark vs faint, fast vs slow) on the old and the radial front-end. Run: PYTHONPATH=. python outputs/camera_real/exp_radial_geometry.py"""
import numpy as np, pandas as pd, cv2
from flysim.calibration import read_real
from flysim.camera_replay import Pinhole, neuron_azimuth, replay
from flysim.looming import LoomingFrontEnd
from flysim.looming_radial import RadialLoomingFrontEnd
R = "outputs/camera_real/raw/"; i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
bg, ts, fps = read_real(R + "C.mp4"); H, W = bg[0].shape; cam = Pinhole(W, H, 60.0); xs, ys = np.meshgrid(np.arange(W), np.arange(H))
def composite(T, c, el, still=2.0, S=0.10, d0=0.60, d1=0.08):
    out = []
    for i, f in enumerate(bg):
        t = i / fps; d = d0 if t < still else max(d0 + (d1 - d0) * (t - still) / T, d1); rho = np.arctan(S / d)
        cy = (H - 1) / 2 - cam.f * np.tan(np.deg2rad(el)); r = cam.f * np.tan(rho)
        m = cv2.GaussianBlur((((xs - (W - 1) / 2) ** 2 + (ys - cy) ** 2) < r ** 2).astype(np.float32), (0, 0), 1.5); out.append(np.clip(f + c * m, 0, 1))
    return out
rows = []
for T, tn in ((1.5, "fast"), (5.0, "slow")):
    for el, en in ((0, "centred"), (-25, "from below")):
        for c, cn in ((-0.27, "dark"), (0.05, "faint")):
            fr = composite(T, c, el); r = {fe: float(replay(fr, None, maps, 60.0, fps=fps, frontend=F).M_avg.values[15:].max()) for fe, F in (("old", LoomingFrontEnd), ("radial", RadialLoomingFrontEnd))}
            rows.append(dict(approach=tn, geometry=en, contrast=cn, **r)); print(rows[-1], flush=True)
d = pd.DataFrame(rows); d.to_csv("outputs/camera_real/exp_radial_geometry.csv", index=False); print(d.to_string(index=False, float_format=lambda x: f"{x:.2e}"))
