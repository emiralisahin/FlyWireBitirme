"""Radial-opponency front-end vs the old front-end: (1) Experiment 1b grid, (2) real clips signal max, (3) recalibrated thresholds + freeze episodes.
Run: PYTHONPATH=. python outputs/camera_real/exp_radial.py"""
import numpy as np, pandas as pd, cv2
from flysim.calibration import read_real, run_trigger, episodes, threshold_options, SKIP_S
from flysim.camera_replay import Pinhole, neuron_azimuth, replay
from flysim.looming import LoomingFrontEnd
from flysim.looming_radial import RadialLoomingFrontEnd
R = "outputs/camera_real/raw/"; i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
FE = {"old": LoomingFrontEnd, "radial": RadialLoomingFrontEnd}

# ---- (1) experiment 1b on both front-ends
bg, ts, nom = read_real(R + "C.mp4"); H, W = bg[0].shape; cam = Pinhole(W, H, 60.0); xs, ys = np.meshgrid(np.arange(W), np.arange(H)); fps = nom; STILL = 2.0
def clip(az_fn, rho_fn, c):
    out = []
    for i, f in enumerate(bg):
        s = max(i / fps - STILL, 0.0); cx = (W - 1) / 2 - cam.f * np.tan(np.deg2rad(az_fn(s))); r = cam.f * np.tan(np.deg2rad(rho_fn(s)))
        m = cv2.GaussianBlur((((xs - cx) ** 2 + (ys - (H - 1) / 2) ** 2) < r ** 2).astype(np.float32), (0, 0), 1.5); out.append(np.clip(f + c * m, 0, 1))
    return out
def smax(frames, fe): return float(replay(frames, None, maps, 60.0, fps=fps, frontend=FE[fe]).M_avg.values[int(fps):].max())
rows = []
for cn, c in (("dark -0.27", -0.27), ("faint +0.05", +0.05)):
    st = {fe: smax(clip(lambda s: 0.0, lambda s: 20.0, c), fe) for fe in FE}
    for v in (10, 20, 40):
        ex = {fe: smax(clip(lambda s: 0.0, lambda s: min(6 + v * s, 40.0), c), fe) for fe in FE}
        for Rr in (10, 20):
            tr = {fe: smax(clip(lambda s: min(-25 + v * s, 25.0), lambda s: Rr, c), fe) for fe in FE}
            rows.append(dict(contrast=cn, v=v, R=Rr, **{f"exp_{k}": ex[k] for k in FE}, **{f"trans_{k}": tr[k] for k in FE}, **{f"static_{k}": st[k] for k in FE},
                             ratio_old=ex["old"] / tr["old"], ratio_radial=ex["radial"] / tr["radial"])); print(rows[-1], flush=True)
d = pd.DataFrame(rows); d.to_csv("outputs/camera_real/exp_radial_1b.csv", index=False)
print("\n=== Experiment 1b (ratio = expansion / translation) ==="); print(d[["contrast", "v", "R", "exp_old", "trans_old", "ratio_old", "exp_radial", "trans_radial", "ratio_radial", "static_radial"]].to_string(index=False, float_format=lambda x: f"{x:.2e}" if abs(x) < 0.1 else f"{x:.2f}"))
print("ratio_old mean %.2f | ratio_radial mean %.2f, min %.2f, max %.2f" % (d.ratio_old.mean(), d.ratio_radial.mean(), d.ratio_radial.min(), d.ratio_radial.max()))

# ---- (2)+(3) real clips
names = ["A", "B_slow", "B_med", "B_fast", "C", "H", "M"]; clips = {k: read_real(R + k + ".mp4") for k in names}; sig = {fe: {} for fe in FE}
for fe in FE:
    for k, (fr, ts_, nm) in clips.items(): sig[fe][k] = replay(fr, None, maps, 60.0, fps=nm, frontend=FE[fe])
print("\n=== real clips: smoothed signal max (after 0.5 s) ===")
tab = pd.DataFrame({fe: {k: sig[fe][k].M_avg.values[int(SKIP_S * 30):].max() for k in names} for fe in FE}); tab["new/old"] = tab.radial / tab.old; print(tab.to_string(float_format=lambda x: f"{x:.2e}" if x < 0.1 else f"{x:.2f}"))
res = {}
for fe in FE:
    opts = threshold_options({k: v.M_avg.values for k, v in sig[fe].items()}, 30.0); res[fe] = opts
    print(f"\n[{fe}] thresholds: " + ", ".join(f"{n} {v:.2e}" for n, v in opts.items()))
    out = []
    for n, th in opts.items():
        out.append({"threshold": n, "theta": th, **{k: len(episodes(v.t.values, run_trigger(v.t.values, v.M_avg.values, th)[0])) for k, v in sig[fe].items()}})
    print(pd.DataFrame(out).to_string(index=False, float_format=lambda x: f"{x:.2e}"))
    pd.DataFrame(out).to_csv(f"outputs/camera_real/exp_radial_episodes_{fe}.csv", index=False)
tab.to_csv("outputs/camera_real/exp_radial_real_signal.csv")
