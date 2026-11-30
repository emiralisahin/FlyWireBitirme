"""Contrast-normalisation floor sweep (eps = 0.01, 0.03, 0.05, 0.10) on the black-paper clips (+ C, A, M from raw/), plain radial as reference.
Run: PYTHONPATH=. python outputs/camera_real/exp_floor_sweep.py"""
from functools import partial
import numpy as np, pandas as pd
from flysim.calibration import read_real, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming_radial import RadialLoomingFrontEnd
RP, RH = "outputs/camera_real/raw_paper/", "outputs/camera_real/raw/"; i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
clips = {k: read_real(RP + k + ".mp4") for k in ("B_slow", "B_med", "B_fast", "H")}; clips.update({k: read_real(RH + k + ".mp4") for k in ("C", "A", "M")})
FE = {"plain radial": RadialLoomingFrontEnd, **{f"floor {e:.2f}": partial(RadialLoomingFrontEnd, contrast_normalize=True, eps=e) for e in (0.01, 0.03, 0.05, 0.10)}}
sk = int(SKIP_S * 30); S = {fe: {k: float(replay(fr, None, maps, 60.0, fps=nm, frontend=F).M_avg.values[sk:].max()) for k, (fr, ts, nm) in clips.items()} for fe, F in FE.items()}
sig = pd.DataFrame(S).T[["B_slow", "B_med", "B_fast", "H", "A", "C", "M"]]; print("=== signal max ==="); print(sig.to_string(float_format=lambda x: f"{x:.2e}"))
r = pd.DataFrame({"B_slow/H": sig.B_slow / sig.H, "B_med/H": sig.B_med / sig.H, "B_fast/H": sig.B_fast / sig.H, "Bavg/H": sig[["B_slow", "B_med", "B_fast"]].mean(1) / sig.H,
                  "Bmin/H": sig[["B_slow", "B_med", "B_fast"]].min(1) / sig.H, "Bavg/A": sig[["B_slow", "B_med", "B_fast"]].mean(1) / sig.A, "Bmin/max(A,M)": sig[["B_slow", "B_med", "B_fast"]].min(1) / sig[["A", "M"]].max(1),
                  "Bmin/C": sig[["B_slow", "B_med", "B_fast"]].min(1) / sig.C, "A/C": sig.A / sig.C})
print("\n=== ratios ==="); print(r.to_string(float_format=lambda x: f"{x:.2f}")); sig.to_csv("outputs/camera_real/exp_floor_signal.csv"); r.to_csv("outputs/camera_real/exp_floor_ratios.csv")
# how often does the floor bind? fraction of in-FOV columns (per frame, B_med) whose local mean luminance is below eps
import numpy as np
from flysim.camera_replay import Pinhole, columns_from_neurons, neuron_luminance
fr = clips["B_med"][0]; cam = Pinhole(fr[0].shape[1], fr[0].shape[0], 60.0); fl = []
for f in fr:
    c = columns_from_neurons(neuron_luminance(cam.columns(f), t16), t16); ok = ~np.isnan(c); fl.append(np.nanmin(c))
print("\nB_med: darkest in-FOV column luminance per frame: median %.3f, min %.3f; frames with darkest column < 0.03: %.0f%%, < 0.05: %.0f%%, < 0.10: %.0f%%" % (np.median(fl), np.min(fl), 100 * np.mean(np.array(fl) < 0.03), 100 * np.mean(np.array(fl) < 0.05), 100 * np.mean(np.array(fl) < 0.10)))
