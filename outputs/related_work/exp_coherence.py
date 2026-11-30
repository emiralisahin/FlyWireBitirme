"""Follow-up to Task 3 / Task 2: (a) how coherent is the outward flow of the real approach in our 1-D column representation, (b) coherence-gate sweep, (c) latency of the cumulative (LPLC2-like) channel.
Run: PYTHONPATH=. python outputs/related_work/exp_coherence.py"""
import numpy as np, pandas as pd
from flysim.calibration import read_real, run_trigger, episodes
from flysim.camera_replay import Pinhole, columns_from_neurons, edge_drive, neuron_azimuth, neuron_luminance
from flysim.looming_radial import RadialLoomingFrontEnd

RP, RW, RWP = "outputs/camera_real/raw_paper_phone/", "outputs/camera_real/raw/", "outputs/camera_real/raw_paper/"; ids16, th16 = neuron_azimuth(["R1-6"]); SK = 15
phone = {k: read_real(RP + k + ".mp4", 320) for k in ("C", "H_clean_v2", "B_med_1", "B_med_2", "B_med_3")}
web = {"A": read_real(RW + "A.mp4", 320), "C": read_real(RW + "C.mp4", 320), **{k: read_real(RWP + k + ".mp4", 320) for k in ("B_slow", "B_med", "B_fast")}}


def series(frames, nm, hfov, **kw):
    h, w = frames[0].shape; cam = Pinhole(w, h, hfov); fe = RadialLoomingFrontEnd(dt_ms=1000.0 / nm, delay_ms=1000.0 / nm, tau_ms=50.0, **kw); rate, cum, frac = [], [], []
    for img in frames:
        e = edge_drive(columns_from_neurons(neuron_luminance(cam.columns(img), th16), th16)); f = fe.update(e); rate.append(f["rate"]); cum.append(f["cum"])
        if len(fe.hist) > fe.delay_steps:                                            # fraction of active columns with outward flow, for the best centre of the plain (sum) bank
            en, ed = fe.hist[-1], fe.hist[0]; v = (ed[fe.idx] * en[None, :] - ed[None, :] * en[fe.idx]) * (fe.o != 0); sl = np.maximum((v * fe.left).sum(1), 0); sr = np.maximum((v * fe.right).sum(1), 0); j = int(np.argmin(-np.minimum(sl, sr)))
            es = en + ed; act = es > max(0.02, 0.2 * es.max()); fr = []
            for side in (fe.left[j], fe.right[j]):
                m = side & act; fr.append(float((v[j][m] > 0).mean()) if m.any() else np.nan)
            frac.append(np.nanmin(fr) if not np.all(np.isnan(fr)) else np.nan)
        else: frac.append(np.nan)
    return np.array(rate), np.array(cum), np.array(frac)


base = {k: series(f, nm, 67.0) for k, (f, ts, nm) in phone.items()}
print("(a) fraction of ACTIVE columns with outward flow (smaller of the two sides, best centre), frames where the signal is above the clip's own 80th percentile:")
for k in phone:
    r, c, fr = base[k]; hi = r > np.nanpercentile(r[SK:], 80); print(f"  {k:11s} median {np.nanmedian(fr[hi]):.2f}, 25-75% {np.nanpercentile(fr[hi], 25):.2f}-{np.nanpercentile(fr[hi], 75):.2f}, share of frames above 0.7: {np.nanmean(fr[hi] > 0.7):.0%}")

print("\n(b) coherence-gate sweep (sum pooling, tau 50 ms): phone B_med mean / H_clean_v2 | worst take | takes detected at 1.3 x max(C,H) | webcam B_avg / A")
Bp = ("B_med_1", "B_med_2", "B_med_3")
for coh in (None, 0.3, 0.4, 0.5, 0.6, 0.7):
    kw = {} if coh is None else dict(coherence=coh); ph = {k: series(f, nm, 67.0, **kw)[0] for k, (f, ts, nm) in phone.items()}; wb = {k: series(f, nm, 60.0, **kw)[0] for k, (f, ts, nm) in web.items()}
    mxp = lambda k: float(ph[k][SK:].max()); th = 1.3 * max(mxp("C"), mxp("H_clean_v2")); b = np.array([mxp(k) for k in Bp]); det = 0
    for k in Bp:
        t = np.arange(len(phone[k][0])) / phone[k][2]; det += len(episodes(t, run_trigger(t, ph[k], th)[0])) > 0
    bw = np.mean([float(wb[k][SK:].max()) for k in ("B_slow", "B_med", "B_fast")]); a = float(wb["A"][SK:].max())
    print(f"  coherence {str(coh):4s}: B/H {b.mean() / mxp('H_clean_v2'):5.2f}x | worst {b.min() / mxp('H_clean_v2'):5.2f}x | detected {det}/3 | webcam B_avg/A {bw / a:5.2f}x")

print("\n(c) latency (first threshold crossing minus approach start), phone B_med, threshold = 1.3 x max(C, H) of the same channel:")
starts = {}
for k in Bp:
    G = np.array(phone[k][0]); frac = (G < 0.5 * np.median(G[:30])).mean((1, 2)); g = np.where(frac > 1.15 * frac[:30].mean())[0]; starts[k] = g[0] / phone[k][2]
for label, idx in (("rate (LC4-like, tau 50 ms)", 0), ("cum  (LPLC2-like, tau 500 ms)", 1)):
    th = 1.3 * max(base["C"][idx][SK:].max(), base["H_clean_v2"][idx][SK:].max()); out = []
    for k in Bp:
        t = np.arange(len(phone[k][0])) / phone[k][2]; x = base[k][idx]; hit = np.where(x > th)[0]; out.append(f"{k[-1]}: " + (f"{t[hit[0]] - starts[k]:+.1f}s" if len(hit) else "not detected"))
    print(f"  {label:30s} " + ", ".join(out))
