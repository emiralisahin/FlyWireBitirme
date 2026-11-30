"""Black-paper clips (raw_paper/) vs old / radial / radial+norm front-ends, with C, A, M from raw/ and the earlier hand clips for comparison.
Run: PYTHONPATH=. python outputs/camera_real/exp_paper.py"""
from functools import partial
import numpy as np, pandas as pd
from flysim.calibration import read_real, run_trigger, episodes, threshold_options, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming import LoomingFrontEnd
from flysim.looming_radial import RadialLoomingFrontEnd
RP, RH = "outputs/camera_real/raw_paper/", "outputs/camera_real/raw/"; i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
clips = {}
for k in ("B_slow", "B_med", "B_fast", "H"): clips[k] = read_real(RP + k + ".mp4")
for k in ("C", "A", "M"): clips[k] = read_real(RH + k + ".mp4")
for k in ("B_slow", "B_med", "B_fast", "H"): clips["hand_" + k] = read_real(RH + k + ".mp4")
FE = {"old": LoomingFrontEnd, "radial": RadialLoomingFrontEnd, "radial+norm": partial(RadialLoomingFrontEnd, contrast_normalize=True)}
sig = {fe: {k: replay(fr, None, maps, 60.0, fps=nm, frontend=F) for k, (fr, ts, nm) in clips.items()} for fe, F in FE.items()}
sk = int(SKIP_S * 30); mx = lambda fe, k: float(sig[fe][k].M_avg.values[sk:].max())
order = ["B_slow", "B_med", "B_fast", "H", "C", "A", "M", "hand_B_slow", "hand_B_med", "hand_B_fast", "hand_H"]
tab = pd.DataFrame({fe: {k: mx(fe, k) for k in order} for fe in FE}); print("=== signal max (after 0.5 s) ==="); print(tab.to_string(float_format=lambda x: f"{x:.2e}")); tab.to_csv("outputs/camera_real/exp_paper_signal.csv")
pk = {fe: {k: float(sig[fe][k].t.values[sk:][sig[fe][k].M_avg.values[sk:].argmax()]) for k in order[:3]} for fe in FE}; print("\ntime of the B peak (s) per front-end:", {fe: {k: round(v, 2) for k, v in d.items()} for fe, d in pk.items()})
print("\n=== ratios ===")
rat = []
for fe in FE:
    b = {k: mx(fe, k) for k in ("B_slow", "B_med", "B_fast")}; avg = np.mean(list(b.values()))
    rat.append(dict(frontend=fe, **{f"{k}/H": b[k] / mx(fe, "H") for k in b}, **{f"{k}/A": b[k] / mx(fe, "A") for k in b}, **{f"{k}/C": b[k] / mx(fe, "C") for k in b}, **{"Bavg/H": avg / mx(fe, "H"), "Bavg/A": avg / mx(fe, "A"), "Bmin/Hmax_all": min(b.values()) / max(mx(fe, "H"), mx(fe, "A"), mx(fe, "M"))}))
rat = pd.DataFrame(rat); print(rat.to_string(index=False, float_format=lambda x: f"{x:.2f}")); rat.to_csv("outputs/camera_real/exp_paper_ratios.csv", index=False)
print("\n=== thresholds (C from raw/, H = paper H, M from raw/) and freeze episodes ===")
for fe in FE:
    o = threshold_options({"C": sig[fe]["C"].M_avg.values, "H": sig[fe]["H"].M_avg.values, "M": sig[fe]["M"].M_avg.values}, 30.0); print(f"[{fe}] " + ", ".join(f"{n} {v:.2e}" for n, v in o.items()))
    out = [{"threshold": n, "theta": th, **{k: len(episodes(sig[fe][k].t.values, run_trigger(sig[fe][k].t.values, sig[fe][k].M_avg.values, th)[0])) for k in order[:7]}} for n, th in o.items()]
    d = pd.DataFrame(out); print(d.to_string(index=False, float_format=lambda x: f"{x:.2e}")); d.to_csv(f"outputs/camera_real/exp_paper_episodes_{fe.replace('+','_')}.csv", index=False)
