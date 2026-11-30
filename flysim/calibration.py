"""Threshold calibration for the looming freeze trigger (additive: nothing in looming.py / camera_replay.py is modified).

    python -m flysim.calibration --synth              # motion-inclusive vs static vs adaptive threshold on the synthetic clips A, B, C, Cgray
    python -m flysim.calibration --real DIR [--hfov 60] [--sat-mask] [--photo-every 3] [--theta M_max]
                                                  # DIR: A.mp4 (moving light), B*.mp4 (B.mp4, B_slow.mp4, ... approach), C.mp4 (static),
                                                  # M.mp4 (motion baseline, 20-30 s), optional H.mp4 (moving hand, no light)

The front-end signal (M_avg) does not depend on the trigger, so each clip is pushed through the front-end once and the
trigger variants are replayed on the logged signal.
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .camera_replay import FPS, HFOV_DEG, neuron_azimuth, replay, side_by_side, synth_clip
from .config import OUTPUT_DIR
from .looming import FreezeTrigger, calibrate_threshold

SKIP_S = 0.5                                              # ignore the start-up of the leaky average
RELEASE = 0.7                                             # same release ratio as FreezeTrigger's default


# ------------------------------------------------------------------ calibration
def motion_baseline_clip(seconds=24.0, seed=101):
    """Static scene + moving bright light: sweeps left->right, right->left, left->right (continuous, no jumps), 8 s each at the speed of clip A."""
    n = max(1, round(seconds / 8.0)); fwd = synth_clip("A", 8.0, seed)
    return [f for k in range(n) for f in (fwd if k % 2 == 0 else fwd[::-1])]


def motion_inclusive_threshold(avg, fps=FPS, margin=1.3):
    """Threshold = margin x max of the smoothed front-end signal over a motion-baseline clip (start-up ignored)."""
    return calibrate_threshold(np.asarray(avg)[int(SKIP_S * fps):], margin)


class AdaptiveThreshold:
    """theta = max(theta, margin x p99 of the last `window` s of the smoothed signal), re-evaluated every `every` s. Never decreases.
    skip_frozen: do not feed samples that arrive while frozen (otherwise a real event raises its own threshold)."""
    def __init__(self, theta0, window=10.0, every=1.0, margin=1.3, pct=99.0, skip_frozen=False):
        self.theta, self.window, self.every, self.margin, self.pct, self.skip = theta0, window, every, margin, pct, skip_frozen
        self.buf, self.next = [], every

    def update(self, t, avg, frozen):
        if not (frozen and self.skip):
            self.buf.append((t, avg))
        if t >= self.next:
            self.next += self.every
            vals = [v for tt, v in self.buf if tt > t - self.window]
            self.buf = [(tt, v) for tt, v in self.buf if tt > t - self.window]
            if len(vals) >= 5:
                self.theta = max(self.theta, self.margin * float(np.percentile(vals, self.pct)))
        return self.theta


def run_trigger(t, avg, theta, adaptive=None):
    """Replay the freeze trigger on a logged signal. Returns (frozen[int], theta trace). adaptive: AdaptiveThreshold or None (fixed theta)."""
    trig = FreezeTrigger(theta); fz, th = [], []
    for ti, a in zip(t, avg):
        if adaptive is not None:
            trig.theta = adaptive.update(ti, a, trig.frozen); trig.rel = RELEASE * trig.theta
        fz.append(int(trig.update(ti, a))); th.append(trig.theta)
    return np.array(fz), np.array(th)


def episodes(t, fz):
    """[(onset s, duration s)] of every freeze episode."""
    f = np.r_[0, fz, 0]; on = np.where(np.diff(f) == 1)[0]; off = np.where(np.diff(f) == -1)[0]
    return [(round(float(t[a]), 2), round(float(t[min(b, len(t)) - 1] - t[a]), 2)) for a, b in zip(on, off)]


# ------------------------------------------------------------------ synthetic test
def synth_main(out):
    ids16, th16 = neuron_azimuth(["R1-6"]); ids78, th78 = neuron_azimuth(["R7", "R8"]); maps = (ids16, th16, ids78, th78)
    sig = lambda frames, fps=FPS: replay(frames, None, maps, fps=fps)[["t", "M_avg"]]
    static = sig(synth_clip("C", 20.0, 11)); motion = sig(motion_baseline_clip(24.0, 101))
    th_static = motion_inclusive_threshold(static.M_avg.values); th_motion = motion_inclusive_threshold(motion.M_avg.values)
    print(f"static baseline (20 s)  max {static.M_avg.values[15:].max():.2e} -> 1.3 x max = {th_static:.3e}")
    print(f"motion baseline (24 s)  max {motion.M_avg.values[15:].max():.2e} -> 1.3 x max = {th_motion:.3e}")
    clips = {"A": synth_clip("A", 8.0, 21), "B": synth_clip("B", 8.0, 31), "C": synth_clip("C", 8.0, 41), "Cgray": synth_clip("G", 8.0, 51)}
    sigs = {k: sig(v) for k, v in clips.items()}
    variants = {"static": lambda s: run_trigger(s.t.values, s.M_avg.values, th_static),
                "motion_inclusive": lambda s: run_trigger(s.t.values, s.M_avg.values, th_motion),
                "adaptive": lambda s: run_trigger(s.t.values, s.M_avg.values, th_static, AdaptiveThreshold(th_static)),
                "adaptive_skip_frozen": lambda s: run_trigger(s.t.values, s.M_avg.values, th_static, AdaptiveThreshold(th_static, skip_frozen=True))}
    rows, fig_data = [], {}
    for name, fn in variants.items():
        for k, s in sigs.items():
            fz, th = fn(s); ep = episodes(s.t.values, fz); fig_data[(name, k)] = (s, th, fz)
            hit = [e for e in ep if 1.0 <= e[0] <= 4.0] if k == "B" else None           # B: object visible from t = 1 s
            rows.append(dict(variant=name, clip=k, theta_start=th[0], theta_end=th[-1], max_M_avg=s.M_avg.max(), episodes=len(ep),
                             onsets_s=[e[0] for e in ep], false_positives=(len(ep) if k != "B" else len([e for e in ep if e not in hit])),
                             detected=(bool(hit) if k == "B" else None), first_detection_s=(hit[0][0] if hit else None), frozen_frames=int(fz.sum())))
    tab = pd.DataFrame(rows); tab.to_csv(out / "threshold_table.csv", index=False)
    print(tab[["variant", "clip", "theta_start", "theta_end", "max_M_avg", "episodes", "onsets_s", "false_positives", "detected", "first_detection_s"]].to_string(index=False, float_format=lambda x: f"{x:.2e}"))
    json.dump(dict(theta_static=th_static, theta_motion_inclusive=th_motion, rows=tab.to_dict("records")), open(out / "summary.json", "w"), indent=1, default=str)
    plot_synth(fig_data, out / "synthetic_signals.png")


def plot_synth(fig_data, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    names = ["static", "motion_inclusive", "adaptive", "adaptive_skip_frozen"]; clips = ["A", "B", "C", "Cgray"]
    fig, ax = plt.subplots(len(names), len(clips), figsize=(16, 9), sharex=True, sharey=True)
    for i, n in enumerate(names):
        for j, k in enumerate(clips):
            s, th, fz = fig_data[(n, k)]; a = ax[i, j]
            a.semilogy(s.t, s.M_avg + 1e-9, lw=1); a.semilogy(s.t, th, "r--", lw=1); a.fill_between(s.t, 1e-6, 1e-1, where=fz > 0, color="r", alpha=0.15)
            a.set_ylim(1e-6, 1e-1)
            if i == 0: a.set_title(f"clip {k}")
            if j == 0: a.set_ylabel(n, fontsize=8)
    fig.suptitle("smoothed front-end signal (blue), threshold (red dashed), frozen (shaded)"); fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)


# ------------------------------------------------------------------ real footage
def read_real(path, width=320):
    """Video -> (frames [0,1] gray downscaled to `width`, timestamps s, nominal fps). Raises if the file can't be read."""
    cap = cv2.VideoCapture(str(path)); fr, ts = [], []
    while True:
        ok, im = cap.read()
        if not ok:
            break
        ts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        fr.append(cv2.resize(g, (width, round(g.shape[0] * width / g.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
    nominal = cap.get(cv2.CAP_PROP_FPS); cap.release()
    if len(fr) < 30:
        raise RuntimeError(f"{path}: only {len(fr)} frames readable")
    return fr, np.array(ts), nominal


def timing_report(ts, nominal):
    """Frame-rate / dropped-frame check from the container timestamps (a gap > 1.5 x median interval counts as dropped frame(s))."""
    d = np.diff(ts); med = float(np.median(d)) if len(d) else 0.0
    if med <= 0:                                           # container without timestamps -> trust nominal fps
        return dict(fps=float(nominal), nominal_fps=float(nominal), dropped=0, note="no timestamps in container")
    gaps = d[d > 1.5 * med]
    return dict(fps=float((len(ts) - 1) / (ts[-1] - ts[0])), nominal_fps=float(nominal), dropped=int(sum(round(g / med) - 1 for g in gaps)), n_gaps=int(len(gaps)), worst_gap_ms=float(d.max() * 1000))


def percentile_threshold(avg, fps=FPS, margin=1.3, pct=95.0):
    """Outlier-robust alternative: margin x the pct-th percentile of the smoothed signal (start-up ignored). Exceeds its own baseline by design in the top (100-pct)% of frames."""
    return margin * float(np.percentile(np.asarray(avg)[int(SKIP_S * fps):], pct))


def threshold_options(sig, fps=FPS):
    """All candidate thresholds from the calibration clips (sig: name -> M_avg array): M_max (motion baseline, 1.3 x max), M_p95, and a hand-motion-without-light option
    C+H_max (1.3 x max over static C plus an optional 'H' clip of a moving hand with no light source) or C_max (static only) when no H clip exists."""
    skip = int(SKIP_S * fps); opt = {"M_max": motion_inclusive_threshold(sig["M"], fps), "M_p95": percentile_threshold(sig["M"], fps)}
    if "H" in sig:
        opt["C+H_max"] = 1.3 * float(max(np.max(sig["C"][skip:]), np.max(sig["H"][skip:])))
    else:
        opt["C_max"] = 1.3 * float(np.max(sig["C"][skip:]))
    return opt


def real_main(folder, out, hfov, sat_mask=False, photo_every=3, theta_name="M_max"):
    """Needs M.mp4, C.mp4, A.mp4 and at least one B*.mp4 (B.mp4, B_slow.mp4, ...); optional H.mp4. Evaluates every threshold option with and without the saturation mask
    (front-end only, fast), then runs the brain pass (phototaxis every `photo_every` frames) with `theta_name` and `sat_mask` for the videos and turn statistics."""
    from .camera_replay import Phototaxis
    from .config import Config
    folder = Path(folder); vid = lambda p: p.suffix.lower() in (".mp4", ".mov", ".avi", ".mkv")
    paths = {p.stem: p for p in sorted(folder.iterdir()) if vid(p) and (p.stem in ("A", "C", "M", "H") or (p.stem.startswith("B") and "old" not in p.stem))}   # "*old*" clips are ignored
    bnames = [k for k in paths if k.startswith("B")]; missing = [k for k in "ACM" if k not in paths] + ([] if bnames else ["B*"])
    if missing:
        raise SystemExit(f"missing clips in {folder}: {missing} (need A, C, M and B*.mp4; M = motion baseline; do not substitute synthetic video)")
    out.mkdir(parents=True, exist_ok=True)
    ids16, th16 = neuron_azimuth(["R1-6"]); ids78, th78 = neuron_azimuth(["R7", "R8"]); maps = (ids16, th16, ids78, th78)
    clips = {k: read_real(p, 320) for k, p in paths.items()}; tim = {}
    for k, (fr, ts, nom) in clips.items():
        tim[k] = timing_report(ts, nom); cj = paths[k].with_suffix(".capture.json")      # recorder read stats (the mp4 is constant-fps and hides jitter)
        if cj.exists():
            tim[k]["capture"] = json.load(open(cj))
    rows, summary = [], {"hfov_deg": hfov, "timing": tim, "thresholds": {}}
    for mask in (False, True):
        sig = {k: replay(fr, None, maps, hfov, fps=tim[k]["fps"], sat_mask=mask) for k, (fr, ts, nom) in clips.items()}
        opts = threshold_options({k: v.M_avg.values for k, v in sig.items()}, tim["M"]["fps"]); summary["thresholds"]["satmask" if mask else "plain"] = opts
        print(f"\nsaturation mask {'ON' if mask else 'off'}: thresholds " + ", ".join(f"{n} {v:.2e}" for n, v in opts.items()))
        for n, th in opts.items():
            for k, v in sig.items():
                fz, _ = run_trigger(v.t.values, v.M_avg.values, th); rows.append(dict(sat_mask=mask, threshold=n, theta=th, clip=k, max_M_avg=float(v.M_avg.values[int(SKIP_S * tim[k]["fps"]):].max()), episodes=len(episodes(v.t.values, fz)), onsets_s=[e[0] for e in episodes(v.t.values, fz)]))
    tab = pd.DataFrame(rows); tab.to_csv(out / "threshold_table.csv", index=False)
    print(tab.pivot_table(index=["sat_mask", "threshold", "theta"], columns="clip", values="episodes", aggfunc="first").to_string(float_format=lambda x: f"{x:.0f}"))
    print(tab[tab.threshold == theta_name].pivot_table(index="sat_mask", columns="clip", values="max_M_avg", aggfunc="first").to_string(float_format=lambda x: f"{x:.2e}"))
    photo = Phototaxis(Config()); theta = summary["thresholds"]["satmask" if sat_mask else "plain"][theta_name]
    for k in [n for n in clips if n in ("A", "C") or n.startswith("B")]:
        fr, ts, nom = clips[k]; fps = tim[k]["fps"]
        log = replay(fr, theta, maps, hfov, fps=fps, photo=photo, bg=float(np.median(fr[0])), sat_mask=sat_mask, photo_every=photo_every)
        t = log.t.values; fz = log.frozen.values.astype(int); ep = episodes(t, fz); ms = log.frame_ms.values
        light = log.blob_peak > 0; turn = log.turn_raw.values[light]; exp = -np.sin(np.deg2rad(log.azimuth_of_max.values[light])); far = np.abs(exp) > 0.09
        summary[k] = dict(freeze_episodes=len(ep), episodes_onset_duration_s=ep, max_M_avg=float(log.M_avg.max()), theta=theta,
                          ms_per_frame_mean=float(ms.mean()), ms_per_frame_worst=float(ms.max()), effective_fps=float(1e3 / ms.mean()), frame_budget_ms=1e3 / fps,
                          turn_sign_matches_light_frac=float((np.sign(turn[far]) == np.sign(exp[far])).mean()) if far.any() else None)
        log.to_csv(out / f"{k}_log.csv", index=False); side_by_side(fr, log, theta, out / f"{k}_replay.mp4"); print(k, json.dumps(summary[k], default=str), flush=True)
    json.dump(summary, open(out / "summary.json", "w"), indent=1, default=str)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--synth", action="store_true"); ap.add_argument("--real"); ap.add_argument("--hfov", type=float, default=HFOV_DEG)
    ap.add_argument("--out"); ap.add_argument("--sat-mask", action="store_true"); ap.add_argument("--photo-every", type=int, default=3)
    ap.add_argument("--theta", default="M_max", help="threshold used for the videos: M_max | M_p95 | C+H_max | C_max"); a = ap.parse_args(argv)
    if a.synth:
        out = Path(a.out) if a.out else OUTPUT_DIR / "calibration"; out.mkdir(parents=True, exist_ok=True); synth_main(out)
    elif a.real:
        real_main(a.real, Path(a.out) if a.out else OUTPUT_DIR / "camera_real", a.hfov, a.sat_mask, a.photo_every, a.theta)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
