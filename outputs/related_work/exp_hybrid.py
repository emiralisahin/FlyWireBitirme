"""Hybrid freeze trigger (detect on the cumulative channel, release on the rate channel) vs pure cumulative vs pure rate (120 ms).
Phone: C, H_clean_v2, B_med x3 (hfov 67). Webcam: A, C, paper B_slow/B_med/B_fast (hfov 60). Synthetic: the visualizer's looming disc.
Thresholds per channel = 1.3 x max over the baseline clips (phone: C, H_clean_v2; webcam: C, A). Run: PYTHONPATH=. python outputs/related_work/exp_hybrid.py"""
import sys
from types import SimpleNamespace
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
sys.path.insert(0, "scripts"); sys.path.insert(0, ".")
from flysim.calibration import read_real, episodes
from flysim.camera_replay import Pinhole, columns_from_neurons, edge_drive, neuron_azimuth, neuron_luminance
from flysim.looming import FreezeTrigger
from flysim.looming_radial import HybridFreezeTrigger, RadialLoomingFrontEnd, calibrate_hybrid

RP, RW, RWP = "outputs/camera_real/raw_paper_phone/", "outputs/camera_real/raw/", "outputs/camera_real/raw_paper/"; ids16, th16 = neuron_azimuth(["R1-6"]); SK = 15
phone = {k: read_real(RP + k + ".mp4", 320) for k in ("C", "H_clean_v2", "B_med_1", "B_med_2", "B_med_3")}
web = {"A": read_real(RW + "A.mp4", 320), "C": read_real(RW + "C.mp4", 320), **{k: read_real(RWP + k + ".mp4", 320) for k in ("B_slow", "B_med", "B_fast")}}


# unprotected_s = time during which the rate channel is above its own threshold (the object is expanding) while the trigger is NOT frozen
def chans(frames, nm, hfov):
    h, w = frames[0].shape; cam = Pinhole(w, h, hfov); fe = RadialLoomingFrontEnd(dt_ms=1000.0 / nm, delay_ms=1000.0 / nm, tau_ms=120.0); r, c = [], []
    for img in frames:
        f = fe.update(edge_drive(columns_from_neurons(neuron_luminance(cam.columns(img), th16), th16))); r.append(f["avg"]); c.append(f["cum"])
    return {"rate": np.array(r), "cum": np.array(c)}


def run(S, t, thc, thr):
    """-> {trigger: (frozen bool array)} for pure rate, pure cum and hybrid."""
    out = {}; tr = FreezeTrigger(thr); out["rate (120 ms)"] = np.array([tr.update(ti, v) for ti, v in zip(t, S["rate"])])
    tc = FreezeTrigger(thc); out["cumulative"] = np.array([tc.update(ti, v) for ti, v in zip(t, S["cum"])])
    th = HybridFreezeTrigger(thc, thr); out["hybrid A (cum detect, rate release, re-arm on cum decay)"] = np.array([th.update(ti, c, r) for ti, c, r in zip(t, S["cum"], S["rate"])])
    th = HybridFreezeTrigger(thc, thr, retrigger="rate"); out["hybrid B (as A, re-trigger when rate confirms)"] = np.array([th.update(ti, c, r) for ti, c, r in zip(t, S["cum"], S["rate"])]); return out


def table(clips, base, Bs, ref, label, dts):
    S = {k: chans(f, nm, 67.0 if label == "H_clean_v2" else 60.0) for k, (f, ts, nm) in clips.items()}
    thc, thr = calibrate_hybrid(np.concatenate([S[b]["cum"][SK:] for b in base]), np.concatenate([S[b]["rate"][SK:] for b in base]))
    print(f"thresholds: cum {thc:.2e}, rate {thr:.2e}; separation of the detection channel: B mean / {label}:  cum {np.mean([S[k]['cum'][SK:].max() for k in Bs]) / S[ref]['cum'][SK:].max():.2f}x (worst {min(S[k]['cum'][SK:].max() for k in Bs) / S[ref]['cum'][SK:].max():.2f}x), "
          f"rate {np.mean([S[k]['rate'][SK:].max() for k in Bs]) / S[ref]['rate'][SK:].max():.2f}x (worst {min(S[k]['rate'][SK:].max() for k in Bs) / S[ref]['rate'][SK:].max():.2f}x); the hybrid detects on cum, so its separation is the cum value")
    rows = []; res = {}
    for k in clips:
        t = np.arange(len(clips[k][0])) / clips[k][2]; res[k] = (t, run(S[k], t, thc, thr))
    dtf = {k: 1.0 / clips[k][2] for k in clips}
    for trig in res[Bs[0]][1]:
        cells = []
        for k in Bs:
            t, fzs = res[k]; ep = episodes(t, fzs[trig]); tot = sum(d for _, d in ep); first = ep[0][0] if ep else None
            cells.append(dict(clip=k, episodes=len(ep), total_frozen_s=tot, longest_s=max([d for _, d in ep], default=0.0), first_freeze_s=first, delay_s=(None if (first is None or k not in dts) else first - dts[k]), unprotected_s=float(((S[k]["rate"] > thr) & ~fzs[trig]).sum()) * dtf[k]))
        fp = sum(len(episodes(res[b][0], res[b][1][trig])) for b in base)
        for c in cells: rows.append(dict(trigger=trig, **c, false_freezes_on_baseline=fp))
    D = pd.DataFrame(rows); return D


def start_of(frames, nm):
    G = np.array(frames); frac = (G < 0.5 * np.median(G[:30])).mean((1, 2)); g = np.where(frac > 1.15 * frac[:30].mean())[0]; return g[0] / nm


pd.set_option("display.width", 250); fmt = lambda x: f"{x:.1f}" if isinstance(x, float) else x
dts = {k: start_of(phone[k][0], phone[k][2]) for k in ("B_med_1", "B_med_2", "B_med_3")}
print("=== PHONE: C, H_clean_v2 (baseline), B_med x3 ===")
P = table(phone, ["C", "H_clean_v2"], ["B_med_1", "B_med_2", "B_med_3"], "H_clean_v2", "H_clean_v2", dts); print(P.to_string(index=False, float_format=fmt)); P.to_csv("outputs/related_work/hybrid_phone.csv", index=False)
print("\n=== WEBCAM: C, A (baseline), paper B_slow / B_med / B_fast ===")
Wb = table(web, ["C", "A"], ["B_slow", "B_med", "B_fast"], "A", "A", {}); print(Wb.to_string(index=False, float_format=fmt)); Wb.to_csv("outputs/related_work/hybrid_webcam.csv", index=False)

import brain_viz as bv
p = bv.Pipeline(SimpleNamespace(frontend="radial", channel="cum", tau_ms=120.0, hfov=120.0, photo_every=3)); fe = p.new_fe(); t = np.arange(int(8 * 30)) / 30.0; S = {"rate": [], "cum": []}
for ti in t:
    f = p.front(fe, p.scene.render("B", ti))[4]; S["rate"].append(f["avg"]); S["cum"].append(f["cum"])
S = {k: np.array(v) for k, v in S.items()}; print("\n=== SYNTHETIC looming disc (visualizer scene; the growth lasts 0.6-2.1 s of each 4 s cycle), thresholds from moving light + static ===")
for trig, fz in run(S, t, p.thetas["cum"], p.thetas["rate"]).items():
    ep = episodes(t, fz); print(f"  {trig:58s} {ep} | total {sum(d for _, d in ep):.1f} s, longest {max(d for _, d in ep):.1f} s, unprotected expansion {float(((S['rate'] > p.thetas['rate']) & ~fz).sum()) / 30:.1f} s")
