from functools import partial
import numpy as np, pandas as pd
from flysim.calibration import read_real, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming_radial import RadialLoomingFrontEnd
i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
R = "outputs/camera_real/raw_paper/"; names = ["B_slow", "B_med", "B_fast", "H", "H_clean"]; clips = {k: read_real(R + k + ".mp4") for k in names}
FE = {"radial": RadialLoomingFrontEnd, "radial+norm": partial(RadialLoomingFrontEnd, contrast_normalize=True)}; sk = int(SKIP_S * 30)
rows = []
for fe, F in FE.items():
    for hf in (60, 65, 67, 70, 75):
        mx = {k: float(replay(fr, None, maps, float(hf), fps=nm, frontend=F).M_avg.values[sk:].max()) for k, (fr, ts, nm) in clips.items()}
        rows.append(dict(frontend=fe, hfov=hf, **mx, **{"Bavg/Hclean": np.mean([mx["B_slow"], mx["B_med"], mx["B_fast"]]) / mx["H_clean"], "Bmin/Hclean": min(mx["B_slow"], mx["B_med"], mx["B_fast"]) / mx["H_clean"]}))
d = pd.DataFrame(rows); print(d.to_string(index=False, float_format=lambda x: f"{x:.2e}" if x < 0.1 else f"{x:.2f}"))
for fe in FE:
    s = d[d.frontend == fe].set_index("hfov"); print(fe, "change 65->70 deg in signal max (%):", {k: round(100 * (s.loc[70, k] / s.loc[65, k] - 1)) for k in names}, "| Bavg/Hclean 65->70: %.2f -> %.2f" % (s.loc[65, "Bavg/Hclean"], s.loc[70, "Bavg/Hclean"]))
d.to_csv("outputs/camera_real/hfov_sensitivity.csv", index=False)
