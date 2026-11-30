from functools import partial
import numpy as np
from flysim.calibration import read_real, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming_radial import RadialLoomingFrontEnd
i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78); R = "outputs/camera_real/raw_paper_phone/"; sk = int(SKIP_S * 30)
FE = {"radial": RadialLoomingFrontEnd, "radial+norm": partial(RadialLoomingFrontEnd, contrast_normalize=True, eps=0.03)}
B = {i: read_real(R + f"B_med_{i}.mp4", 320) for i in (1, 2, 3)}; H = read_real(R + "H_clean_v2.mp4", 320)
for fe, F in FE.items():
    b = np.mean([float(replay(fr, None, maps, 67.0, fps=nm, frontend=F).M_avg.values[sk:].max()) for fr, ts, nm in B.values()])
    out = []
    for hf in (61.4, 67.0, 67.4, 75.0, 83.4):
        h = float(replay(H[0], None, maps, hf, fps=H[2], frontend=F).M_avg.values[sk:].max()); out.append(f"H at {hf:.0f} deg: B/H = {b / h:.2f}x")
    print(f"{fe}: B_med mean (hfov 67) {b:.2e} | " + " | ".join(out))
