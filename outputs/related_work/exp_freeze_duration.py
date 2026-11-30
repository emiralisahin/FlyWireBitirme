"""Freeze duration when the cumulative (LPLC2-like) channel triggers the freeze, against the rate (LC4-like, 120 ms) channel.
Synthetic looming disc (the visualizer scene, 8 s = 2 cycles) and the phone B_med takes. Run: PYTHONPATH=. python outputs/related_work/exp_freeze_duration.py"""
import sys
from types import SimpleNamespace
import numpy as np
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
import brain_viz as bv
from flysim.calibration import read_real, episodes
from flysim.looming import FreezeTrigger
from flysim.camera_replay import Pinhole, columns_from_neurons, edge_drive, neuron_luminance
from flysim.looming_radial import RadialLoomingFrontEnd

p = bv.Pipeline(SimpleNamespace(frontend="radial", channel="cum", tau_ms=120.0, hfov=120.0, photo_every=3))
tr = {"rate": [], "cum": []}; fe = p.new_fe(); t = np.arange(int(8 * 30)) / 30.0
for ti in t:
    f = p.front(fe, p.scene.render("B", ti))[4]; tr["rate"].append(f["avg"]); tr["cum"].append(f["cum"])
def freezes(t, x, th):
    trig = FreezeTrigger(th); fz = np.array([int(trig.update(ti, v)) for ti, v in zip(t, x)]); return episodes(t, fz), fz.mean()
print("SYNTHETIC looming disc (cycle 4 s: empty 0-0.6 s, growth 0.6-2.1 s, hold to 2.6 s, empty to 4 s); episodes (onset s, duration s):")
for ch in ("rate", "cum"):
    ep, frac = freezes(t, tr[ch], p.thetas[ch]); print(f"  {ch:5s} threshold {p.thetas[ch]:.2e}: {ep} | frozen {frac:.0%} of the time, longest {max(d for _, d in ep):.1f} s")

from flysim.camera_replay import neuron_azimuth
ids16, th16 = neuron_azimuth(["R1-6"]); R = "outputs/camera_real/raw_paper_phone/"; clips = {k: read_real(R + k + ".mp4", 320) for k in ("C", "H_clean_v2", "B_med_1", "B_med_2", "B_med_3")}
def chans(frames, nm):
    h, w = frames[0].shape; cam = Pinhole(w, h, 67.0); fe = RadialLoomingFrontEnd(dt_ms=1000 / nm, delay_ms=1000 / nm, tau_ms=120.0); o = {"rate": [], "cum": []}
    for img in frames:
        f = fe.update(edge_drive(columns_from_neurons(neuron_luminance(cam.columns(img), th16), th16))); o["rate"].append(f["avg"]); o["cum"].append(f["cum"])
    return {k: np.array(v) for k, v in o.items()}
C = {k: chans(f, nm) for k, (f, ts, nm) in clips.items()}
print("\nPHONE B_med takes (threshold = 1.3 x max over C and H_clean_v2 of the same channel): total frozen seconds and longest episode per take")
for ch in ("rate", "cum"):
    th = 1.3 * max(C["C"][ch][15:].max(), C["H_clean_v2"][ch][15:].max()); out = []
    for k in ("B_med_1", "B_med_2", "B_med_3"):
        tt = np.arange(len(C[k][ch])) / 30.0; ep, _ = freezes(tt, C[k][ch], th); out.append(f"{k[-1]}: {sum(d for _, d in ep):.1f} s total, longest {max([d for _, d in ep], default=0):.1f} s ({len(ep)} ep)")
    print(f"  {ch:5s} " + " | ".join(out))
