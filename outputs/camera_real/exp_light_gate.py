"""Does the phototaxis light detector (a column >= 0.05 brighter than the held background, as in scripts/brain_viz.py) stay quiet on real wall footage without a light?
Phone clips (hfov 67): fraction of frames above the gate. Run: PYTHONPATH=. python outputs/camera_real/exp_light_gate.py"""
import numpy as np
from flysim.calibration import read_real
from flysim.camera_replay import Pinhole, columns_from_neurons, neuron_azimuth, neuron_luminance
ids78, th78 = neuron_azimuth(["R7", "R8"]); R = "outputs/camera_real/raw_paper_phone/"
for k in ("C", "H_clean_v2", "B_med_1", "B_med_2", "B_med_3"):
    fr, ts, nm = read_real(R + k + ".mp4", 320); h, w = fr[0].shape; cam = Pinhole(w, h, 67.0); bgs = []; con = []
    for f in fr:
        cols = cam.columns(f); c78 = columns_from_neurons(neuron_luminance(cols, th78), th78)
        if len(bgs) < 10: bgs.append(float(np.nanmedian(cols)))
        bg = float(np.median(bgs)); ok = ~np.isnan(c78); con.append(float(np.max((c78 - bg)[ok])))
    con = np.array(con); print(f"{k:11s}: contrast of the brightest column above the held background: median {np.median(con):.3f}, max {con.max():.3f}; frames above the 0.05 gate: {np.mean(con > 0.05):.0%}")
