"""Combine the two winners: cumulative (LPLC2-like) channel and the 120 ms average. Phone: C, H_clean_v2, B_med x3 (hfov 67). Webcam: A, C, paper B_slow/B_med/B_fast (hfov 60).
Channels: rate50 = baseline (leaky average 50 ms); rate120 = leaky average 120 ms; cum_m = leaky integral (500 ms) of the raw expansion m (independent of the 120 ms);
cum_a = the same integral fed by the 120 ms average. Combined z = (0.2 * size + 0.35 * velocity) / 0.55 with each channel divided by its own threshold (1.3 x max over the baseline clips: C and H_clean_v2 on the phone, C and A on the webcam).
Run: PYTHONPATH=. python outputs/related_work/exp_combine.py"""
import numpy as np, pandas as pd
from flysim.calibration import read_real, run_trigger, episodes
from flysim.camera_replay import Pinhole, columns_from_neurons, edge_drive, neuron_azimuth, neuron_luminance
from flysim.looming_radial import RadialLoomingFrontEnd

RP, RW, RWP = "outputs/camera_real/raw_paper_phone/", "outputs/camera_real/raw/", "outputs/camera_real/raw_paper/"; ids16, th16 = neuron_azimuth(["R1-6"]); SK = 15; TAU_C = 0.5
phone = {k: read_real(RP + k + ".mp4", 320) for k in ("C", "H_clean_v2", "B_med_1", "B_med_2", "B_med_3")}
web = {"A": read_real(RW + "A.mp4", 320), "C": read_real(RW + "C.mp4", 320), **{k: read_real(RWP + k + ".mp4", 320) for k in ("B_slow", "B_med", "B_fast")}}


def integ(x, dt):
    out, c, d = [], 0.0, float(np.exp(-dt / TAU_C))
    for v in x: c = c * d + v * dt; out.append(c)
    return np.array(out)


def chans(frames, nm, hfov):
    h, w = frames[0].shape; cam = Pinhole(w, h, hfov); f50 = RadialLoomingFrontEnd(dt_ms=1000.0 / nm, delay_ms=1000.0 / nm, tau_ms=50.0); f120 = RadialLoomingFrontEnd(dt_ms=1000.0 / nm, delay_ms=1000.0 / nm, tau_ms=120.0)
    m, r50, r120 = [], [], []
    for img in frames:
        e = edge_drive(columns_from_neurons(neuron_luminance(cam.columns(img), th16), th16)); a = f50.update(e); b = f120.update(e); m.append(a["m"]); r50.append(a["avg"]); r120.append(b["avg"])
    dt = 1.0 / nm; m, r50, r120 = map(np.array, (m, r50, r120)); return dict(rate50=r50, rate120=r120, cum_m=integ(m, dt), cum_a=integ(r120, dt))


def evaluate(S, clips, base, Bs, ref, label, dts):
    """S[clip] = channel dict. base = clips that set the threshold; ref = the confounder clip (H_clean_v2 or A); Bs = approach clips."""
    mx = lambda k, c: float(S[k][c][SK:].max()); th = {c: 1.3 * max(mx(b, c) for b in base) for c in ("rate50", "rate120", "cum_m", "cum_a")}
    for k in S: S[k]["z_m50"] = (0.2 * S[k]["cum_m"] / th["cum_m"] + 0.35 * S[k]["rate50"] / th["rate50"]) / 0.55; S[k]["z_a120"] = (0.2 * S[k]["cum_a"] / th["cum_a"] + 0.35 * S[k]["rate120"] / th["rate120"]) / 0.55
    cfg = [("4. baseline: rate + 50 ms", "rate50"), ("2. rate + 120 ms", "rate120"), ("1a. cumulative (raw m) [120 ms irrelevant]", "cum_m"), ("1b. cumulative fed by the 120 ms average", "cum_a"), ("3. combined 0.2 size + 0.35 velocity, 120 ms", "z_a120"), ("3b. combined, 50 ms + raw-m cumulative", "z_m50")]
    rows = []
    for name, c in cfg:
        thc = 1.3 * max(mx(b, c) for b in base); b = np.array([mx(k, c) for k in Bs]); r = mx(ref, c); eps, dl = [], []
        for k in Bs:
            t = np.arange(len(clips[k][0])) / clips[k][2]; ep = episodes(t, run_trigger(t, S[k][c], thc)[0]); eps.append(len(ep)); dl.append(round(ep[0][0] - dts[k], 1) if ep and k in dts else None)
        fzb = sum(len(episodes(np.arange(len(clips[x][0])) / clips[x][2], run_trigger(np.arange(len(clips[x][0])) / clips[x][2], S[x][c], thc)[0])) for x in base)
        rows.append({"config": name, f"B_mean/{label}": b.mean() / r, "worst_take": b.min() / r, "episodes_per_take": eps, "first_freeze_delay_s": dl, "false_freezes_on_baseline_clips": fzb})
    return pd.DataFrame(rows)


def start_of(frames, nm):
    G = np.array(frames); frac = (G < 0.5 * np.median(G[:30])).mean((1, 2)); g = np.where(frac > 1.15 * frac[:30].mean())[0]; return g[0] / nm


SP = {k: chans(f, nm, 67.0) for k, (f, ts, nm) in phone.items()}; SW = {k: chans(f, nm, 60.0) for k, (f, ts, nm) in web.items()}
Bp = ["B_med_1", "B_med_2", "B_med_3"]; Bw = ["B_slow", "B_med", "B_fast"]; dts = {k: start_of(phone[k][0], phone[k][2]) for k in Bp}
pd.set_option("display.width", 250)
print("PHONE: B_med mean / H_clean_v2; threshold = 1.3 x max(C, H_clean_v2) of the same channel (episodes per take for B_med_1/2/3)")
P = evaluate(SP, phone, ["C", "H_clean_v2"], Bp, "H_clean_v2", "H", dts); print(P.to_string(index=False, float_format=lambda x: f"{x:.2f}")); P.to_csv("outputs/related_work/combine_phone.csv", index=False)
print("\nWEBCAM: paper B_slow/B_med/B_fast mean / A; threshold = 1.3 x max(C, A) of the same channel (episodes per take for B_slow/B_med/B_fast)")
Wb = evaluate(SW, web, ["C", "A"], Bw, "A", "A", {}); print(Wb.to_string(index=False, float_format=lambda x: f"{x:.2f}")); Wb.to_csv("outputs/related_work/combine_webcam.csv", index=False)
