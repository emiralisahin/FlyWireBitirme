"""Preview: radial front-end with and without contrast_normalize on the EXISTING clips (hand / light, not paper). Run: PYTHONPATH=. python outputs/camera_real/exp_contrast_preview.py"""
from functools import partial
import pandas as pd
from flysim.calibration import read_real, run_trigger, episodes, threshold_options, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming_radial import RadialLoomingFrontEnd
R = "outputs/camera_real/raw/"; i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
names = ["A", "B_slow", "B_med", "B_fast", "C", "H", "M"]; clips = {k: read_real(R + k + ".mp4") for k in names}
FE = {"radial": RadialLoomingFrontEnd, "radial+norm": partial(RadialLoomingFrontEnd, contrast_normalize=True)}
sig = {fe: {k: replay(fr, None, maps, 60.0, fps=nm, frontend=F) for k, (fr, ts, nm) in clips.items()} for fe, F in FE.items()}
tab = pd.DataFrame({fe: {k: sig[fe][k].M_avg.values[int(SKIP_S * 30):].max() for k in names} for fe in FE}); tab["norm/plain"] = tab["radial+norm"] / tab.radial
print(tab.to_string(float_format=lambda x: f"{x:.2e}" if x < 0.1 else f"{x:.2f}")); tab.to_csv("outputs/camera_real/exp_contrast_preview.csv")
for fe in FE:
    o = threshold_options({k: v.M_avg.values for k, v in sig[fe].items()}, 30.0); print(f"\n[{fe}] " + ", ".join(f"{n} {v:.2e}" for n, v in o.items()))
    print(pd.DataFrame([{"threshold": n, "theta": th, **{k: len(episodes(v.t.values, run_trigger(v.t.values, v.M_avg.values, th)[0])) for k, v in sig[fe].items()}} for n, th in o.items()]).to_string(index=False, float_format=lambda x: f"{x:.2e}"))
