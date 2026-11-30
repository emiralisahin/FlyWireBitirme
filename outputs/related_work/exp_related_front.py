"""Tasks 2 + 3: LC4 / LPLC2 channel split and median + coherence + 120 ms variants of the radial front-end.
Phone set (hfov 67): C, H_clean_v2, B_med_1/2/3.   Webcam set (hfov 60): A, C, paper B_slow/B_med/B_fast (A was never recorded on the phone).
Run: PYTHONPATH=. python outputs/related_work/exp_related_front.py"""
from functools import partial
import numpy as np, pandas as pd, cv2
from scipy.ndimage import uniform_filter1d
from flysim.calibration import read_real, run_trigger, episodes
from flysim.camera_replay import Pinhole, columns_from_neurons, edge_drive, neuron_azimuth, neuron_luminance
from flysim.looming_radial import RadialLoomingFrontEnd

RP, RW, RWP = "outputs/camera_real/raw_paper_phone/", "outputs/camera_real/raw/", "outputs/camera_real/raw_paper/"
ids16, th16 = neuron_azimuth(["R1-6"]); SK = 15
phone = {k: read_real(RP + k + ".mp4", 320) for k in ("C", "H_clean_v2", "B_med_1", "B_med_2", "B_med_3")}
web = {"A": read_real(RW + "A.mp4", 320), "C": read_real(RW + "C.mp4", 320), **{k: read_real(RWP + k + ".mp4", 320) for k in ("B_slow", "B_med", "B_fast")}}
VAR = {"radial (baseline)": {}, "+ tau 120 ms": dict(tau_ms_override=120), "+ median": dict(agg="median"), "+ coherence 0.7": dict(coherence=0.7), "median + coh + 120 ms": dict(agg="median", coherence=0.7, tau_ms_override=120)}


def run_fe(frames, nm, hfov, kw):
    h, w = frames[0].shape; cam = Pinhole(w, h, hfov); fe = RadialLoomingFrontEnd(dt_ms=1000.0 / nm, delay_ms=1000.0 / nm, tau_ms=50.0, **kw); o = {"rate": [], "cum": []}
    for img in frames:
        e = edge_drive(columns_from_neurons(neuron_luminance(cam.columns(img), th16), th16)); f = fe.update(e); o["rate"].append(f["rate"]); o["cum"].append(f["cum"])
    return {k: np.array(v) for k, v in o.items()}


def geom_start(frames, nm):
    G = np.array(frames); dark = G < 0.5 * np.median(G[:30]); frac = dark.mean((1, 2)); g = np.where(frac > 1.15 * frac[:30].mean())[0]; return (g[0] / nm) if len(g) else float("nan")


sig = {}                                                                                  # sig[variant][set][clip] = dict(rate, cum)
for name, kw in VAR.items():
    sig[name] = {"phone": {k: run_fe(f, nm, 67.0, kw) for k, (f, ts, nm) in phone.items()}, "web": {k: run_fe(f, nm, 60.0, kw) for k, (f, ts, nm) in web.items()}}
    print(f"computed {name}", flush=True)
mx = lambda name, st, k, ch="rate": float(sig[name][st][k][ch][SK:].max())
Bp = ("B_med_1", "B_med_2", "B_med_3"); starts = {k: geom_start(phone[k][0], phone[k][2]) for k in Bp}

print("\n=== TASK 3  variants of the radial front-end ===")
print("PHONE (C, H_clean_v2, B_med x3; hfov 67)   threshold = 1.3 x max(C, H_clean_v2)")
rows = []
for name in VAR:
    c, h = mx(name, "phone", "C"), mx(name, "phone", "H_clean_v2"); b = np.array([mx(name, "phone", k) for k in Bp]); th = 1.3 * max(c, h); det, delays, eps = 0, [], []
    for k in Bp:
        t = np.arange(len(phone[k][0])) / phone[k][2]; fz, _ = run_trigger(t, sig[name]["phone"][k]["rate"], th); ep = episodes(t, fz); eps.append(len(ep))
        if ep: det += 1; delays.append(ep[0][0] - starts[k])
    fzC = len(episodes(np.arange(len(phone["C"][0])) / 30.0, run_trigger(np.arange(len(phone["C"][0])) / 30.0, sig[name]["phone"]["C"]["rate"], th)[0]))
    rows.append(dict(variant=name, C=c, H=h, B_mean=b.mean(), B_std=b.std(ddof=1), B_over_H=b.mean() / h, worst_take_over_H=b.min() / h, H_over_C=h / c, takes_detected=f"{det}/3", episodes_per_take=eps, first_freeze_delay_s=[round(d, 1) for d in delays], C_false_freezes=fzC))
P = pd.DataFrame(rows); print(P.to_string(index=False, float_format=lambda x: f"{x:.2e}" if abs(x) < 0.1 else f"{x:.2f}")); P.to_csv("outputs/related_work/task3_phone.csv", index=False)
print("\nWEBCAM (A, C, paper B_slow/B_med/B_fast; hfov 60)")
rows = []
for name in VAR:
    a, c = mx(name, "web", "A"), mx(name, "web", "C"); b = np.array([mx(name, "web", k) for k in ("B_slow", "B_med", "B_fast")]); rows.append(dict(variant=name, A=a, C=c, A_over_C=a / c, B_slow=b[0], B_med=b[1], B_fast=b[2], Bavg_over_A=b.mean() / a, Bmin_over_A=b.min() / a))
Wb = pd.DataFrame(rows); print(Wb.to_string(index=False, float_format=lambda x: f"{x:.2e}" if abs(x) < 0.1 else f"{x:.2f}")); Wb.to_csv("outputs/related_work/task3_webcam.csv", index=False)

print("\n=== TASK 2  LC4 / LPLC2 split (phone): rate channel = LC4-like, cum channel = LPLC2-like (leaky integral, tau 500 ms) ===")
for name in ("radial (baseline)", "median + coh + 120 ms"):
    ch = {s: {k: mx(name, "phone", k, s) for k in phone} for s in ("rate", "cum")}
    th = {s: 1.3 * max(ch[s]["C"], ch[s]["H_clean_v2"]) for s in ch}; res = {}
    for k in phone:
        z = (0.2 * sig[name]["phone"][k]["cum"] / th["cum"] + 0.35 * sig[name]["phone"][k]["rate"] / th["rate"]) / 0.55; res[k] = float(z[SK:].max())
    Bm = lambda d: np.mean([d[k] for k in Bp])
    print(f"[{name}]  B_med mean / H_clean_v2:  rate (LC4-like) {Bm(ch['rate']) / ch['rate']['H_clean_v2']:.2f}x | cum (LPLC2-like) {Bm(ch['cum']) / ch['cum']['H_clean_v2']:.2f}x | combined 0.2*size + 0.35*velocity (each normalised to its own threshold) {Bm(res) / res['H_clean_v2']:.2f}x   | worst take: rate {min(ch['rate'][k] for k in Bp) / ch['rate']['H_clean_v2']:.2f}x, cum {min(ch['cum'][k] for k in Bp) / ch['cum']['H_clean_v2']:.2f}x, combined {min(res[k] for k in Bp) / res['H_clean_v2']:.2f}x")

# oracle channels from the segmented paper (what the split could do with perfect size / velocity estimates)
print("\nORACLE channels from segmentation (paper angular width in deg = 'size', its growth rate / 2 = 'velocity' of one edge), phone clips:")
def oracle(frames, nm, hfov=67.0):
    G = np.array(frames); H, W = G.shape[1:]; f = (W / 2) / np.tan(np.deg2rad(hfov) / 2); thr = 0.5 * np.median(G[:30]); ang = []
    for g in G:
        n, lab, st, cen = cv2.connectedComponentsWithStats((g < thr).astype(np.uint8), connectivity=8); j = 1 + int(np.argmax(st[1:, 4])); x0, x1 = st[j, 0], st[j, 0] + st[j, 2]
        ang.append(np.degrees(np.arctan((x1 - W / 2) / f) - np.arctan((x0 - W / 2) / f)))
    ang = uniform_filter1d(np.array(ang), 7); vel = np.gradient(ang) * nm / 2; return ang, vel
O = {k: oracle(f, nm) for k, (f, ts, nm) in phone.items()}
for k in phone: print(f"  {k:11s} size {O[k][0].min():.0f}..{O[k][0].max():.0f} deg, max edge velocity {O[k][1][SK:].max():+.1f} deg/s, max |velocity| {np.abs(O[k][1][SK:]).max():.1f} deg/s")
sz = {k: O[k][0].max() for k in phone}; vl = {k: O[k][1][SK:].max() for k in phone}
print(f"  B_med mean / H_clean_v2: size {np.mean([sz[k] for k in Bp]) / sz['H_clean_v2']:.2f}x (not selective: it only says the approaching paper is bigger) | velocity {np.mean([vl[k] for k in Bp]) / max(vl['H_clean_v2'], 1e-6):.1f}x (H_clean_v2 velocity max {vl['H_clean_v2']:.2f} deg/s vs C {vl['C']:.2f})")
