"""Offline camera replay: video (or frame directory) -> per-neuron retinotopic luminance -> hybrid reflex (freeze) + brain phototaxis.

    python scripts/camera_replay.py --synth                         # synthesise the clips (baseline, A, B, C, C-gray) and run the whole test
    python scripts/camera_replay.py --video clip.mp4 --theta 1e-4   # replay an existing clip / frame directory with a given threshold

Open loop: the fly does not move, so this tests the signal chain
    camera -> pinhole -> per-neuron R1-6 luminance -> edge drive (72 azimuth columns) -> bank of 7 Reichardt expansion detectors
           -> M_L, M_R -> 50 ms leaky average -> threshold -> FREEZE
    camera -> per-neuron R7/R8 luminance -> brain (W matrix, LIF, ridge decoder) -> turn  (zeroed while frozen)
Phototaxis turn convention: < 0 = turn left, > 0 = turn right; azimuth > 0 = left of the camera axis.
Uses flysim.looming unchanged (and does not touch sim.py / sim_hybrid.py / looming.py).
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from .brain import LIFBrain
from .brain_map import EscapeState
from .config import Config, DATA_DIR, OUTPUT_DIR, RetinotopyParams, WARMUP_STEPS
from .decoder import RETINO_PATH, TurnDecoder
from .looming import FreezeTrigger, LoomingFrontEnd, NC, TH, calibrate_threshold
from .retinotopy import Retinotopy, _parse_pos

OUT = OUTPUT_DIR / "camera"
FPS, HFOV_DEG, W_PX, H_PX = 30, 60.0, 320, 180


# ------------------------------------------------------------------ video I/O
def read_frames(path):
    """mp4/avi file or directory of images -> list of float32 luminance frames in [0, 1]."""
    p = Path(path); frames = []
    if p.is_dir():
        for f in sorted(p.iterdir()):
            if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
                im = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                if im is not None:
                    frames.append(im.astype(np.float32) / 255.0)
    else:
        cap = cv2.VideoCapture(str(p))
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)
        cap.release()
    return frames


def write_video(path, frames_bgr, fps=FPS):
    h, w = frames_bgr[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames_bgr:
        vw.write(f)
    vw.release()


# ------------------------------------------------------------------ retinotopic mapping
class Pinhole:
    """Pixel column -> azimuth (rad, + = left of the optical axis), pixel row -> elevation."""
    def __init__(self, w, h, hfov_deg=HFOV_DEG):
        self.w, self.h = w, h
        self.f = (w / 2) / np.tan(np.deg2rad(hfov_deg) / 2)
        x = np.arange(w) - (w - 1) / 2; y = (h - 1) / 2 - np.arange(h)
        self.az = -np.arctan2(x, self.f)                      # image right = fly right = negative azimuth
        self.el = np.arctan2(y, self.f)
        self.col_bin = np.digitize(self.az, np.linspace(-np.pi, np.pi, NC + 1)) - 1

    def columns(self, img, el_band_deg=20.0):
        """Mean luminance of each of the 72 azimuth regions over |elevation| < band. Regions outside the camera FOV -> NaN."""
        prof = img[np.abs(self.el) < np.deg2rad(el_band_deg)].mean(0)
        out = np.full(NC, np.nan)
        for k in range(NC):
            sel = self.col_bin == k
            if sel.any():
                out[k] = prof[sel].mean()
        return out


def saturated_columns(cam, img, thr=0.95, dilate=1, el_band_deg=20.0):
    """Azimuth columns (bool[NC]) containing a saturated pixel (> thr) in the elevation band, plus `dilate` neighbours each side (glare skirt)."""
    sat = (img[np.abs(cam.el) < np.deg2rad(el_band_deg)] > thr).any(0)
    m = np.zeros(NC, bool); m[np.unique(cam.col_bin[sat])] = True
    return m | np.roll(m, dilate) | np.roll(m, -dilate)


def neuron_azimuth(types):
    """Azimuth (rad) of every neuron of the given visual types, same eye centres / formulas as retinotopy.py. Returns (root_ids, theta)."""
    vis = pd.read_csv(DATA_DIR / "visual_neuron_types.csv.gz"); coords = pd.read_csv(DATA_DIR / "coordinates.csv.gz")
    xyz = np.array([_parse_pos(s) for s in coords["position"]]); coords["x"], coords["y"] = xyz[:, 0], xyz[:, 1]
    d = vis[vis.type.isin(types)].merge(coords[["root_id", "x", "y"]], on="root_id").drop_duplicates("root_id", keep="last").reset_index(drop=True)
    P = RetinotopyParams(); th = np.zeros(len(d))
    for side, ctr in (("left", P.left_eye_center), ("right", P.right_eye_center)):
        m = (d.side == side).values; dx, dy = d.x.values[m] - ctr[0], d.y.values[m] - ctr[1]
        th[m] = np.arctan2(dy, -dx) if side == "left" else np.arctan2(dy, dx)
    return d.root_id.values, th


def _bins(theta):
    return np.clip(((theta + np.pi) / (2 * np.pi / NC)).astype(int), 0, NC - 1)


def neuron_luminance(cols, theta):
    """Each neuron takes the luminance of the pixel region (azimuth bin) nearest to its azimuth; NaN if outside the camera FOV."""
    return cols[_bins(theta)]


def columns_from_neurons(lum, theta):
    """Average the per-neuron vector back into the 72 azimuth columns (NaN where no neuron sees the image)."""
    ok = ~np.isnan(lum); b = _bins(theta)
    s = np.bincount(b[ok], weights=lum[ok], minlength=NC); n = np.bincount(b[ok], minlength=NC)
    out = np.full(NC, np.nan); out[n > 0] = s[n > 0] / n[n > 0]
    return out


def edge_drive(cols):
    """R1-6 drive: luminance-edge magnitude between neighbouring azimuth columns; a full black-white step -> 1.0.
    Insensitive to uniform brightness changes (flicker / exposure). Columns outside the FOV carry 0."""
    d = np.zeros(NC); ok = ~np.isnan(cols)
    for k in range(NC):
        a, b = cols[k], cols[(k + 1) % NC]
        if ok[k] and ok[(k + 1) % NC]:
            m = abs(b - a); d[k] += 0.5 * m; d[(k + 1) % NC] += 0.5 * m
    return np.clip(d, 0, 1.5)


# ------------------------------------------------------------------ phototaxis branch (R7/R8 -> brain -> decoder)
class Phototaxis:
    def __init__(self, cfg):
        self.brain = LIFBrain(cfg.lif); self.retino = Retinotopy(self.brain, cfg.retino)
        self.dec = TurnDecoder.load(RETINO_PATH); self.base = self.brain.p.base_current; self.gain = cfg.retino.gain; self.sigma = cfg.retino.sigma
        d = np.abs(np.arctan2(np.sin(TH[:, None] - TH[None, :]), np.cos(TH[:, None] - TH[None, :])))
        self.blur = np.exp(-0.5 * (d / self.sigma) ** 2)

    def turn(self, cols78, bg):
        """Brightness above background per azimuth column (from the R7/R8 neuron vector), blurred with the trained bump width, per-neuron current."""
        b = np.nan_to_num(cols78 - bg, nan=0.0).clip(min=0)
        prof = (self.blur * b[None, :]).sum(1); peak = prof.max()
        if peak < 1e-3:
            return 0.0, 0.0
        prof = prof / peak                                      # peak 1, like the trained bump
        r, br = self.retino, self.brain
        I = torch.zeros(br.N, device=br.dev); I[br.inL] = self.base; I[br.inR] = self.base
        for ids, th, tgt in ((*r._L, br.inL), (*r._R, br.inR)):
            if len(ids):
                v = np.interp(th, np.concatenate([TH - 2 * np.pi, TH, TH + 2 * np.pi]), np.tile(prof, 3)).astype(np.float32)
                I[tgt[ids]] = torch.from_numpy(v).to(br.dev) * self.gain + self.base
        rates = br.snapshot(I, warmup=WARMUP_STEPS).cpu().numpy()
        return self.dec.predict(rates), float(peak)

    def turn_at_bearing(self, bearing):
        """Turn for a light at a known bearing (rad, + = left), through Retinotopy.current (the decoder's training input; turn() above rebuilds
        the bump from 5-deg columns and performs the same within noise). One call is one noisy draw: GPU float rounding changes which neurons
        spike, sd ~0.18 per call vs |turn| ~0.3 at 20 deg; single-draw sign correct ~96% at 20-33 deg, 60-80% at 10-20 deg. Average several calls."""
        return float(self.dec.predict(self.brain.snapshot(self.retino.current(bearing), warmup=WARMUP_STEPS).cpu().numpy())) if np.isfinite(bearing) else 0.0


# ------------------------------------------------------------------ replay
def replay(frames, theta, maps, hfov=HFOV_DEG, fps=FPS, delay_ms=None, photo=None, bg=None, keep_vectors=False, sat_mask=False, photo_every=1, frontend=None):
    """maps = (ids16, th16, ids78, th78). Returns the per-frame log (and the per-neuron luminance vectors if keep_vectors).
    sat_mask: zero the looming edge drive in columns with saturated pixels. photo_every: run the (slow) phototaxis brain every n-th frame and hold its output in between. frontend: front-end class or factory (default LoomingFrontEnd); one with `wants_lum` also receives the luminance columns."""
    ids16, th16, ids78, th78 = maps
    h, w = frames[0].shape; cam = Pinhole(w, h, hfov); dt_ms = 1000.0 / fps
    fe = (frontend or LoomingFrontEnd)(dt_ms=dt_ms, delay_ms=dt_ms if delay_ms is None else delay_ms, tau_ms=50.0)
    trig = FreezeTrigger(theta) if theta is not None else None
    rows, V16, V78 = [], [], []; held = (0.0, 0.0); esc = EscapeState()                       # default looming response: FREEZE 100 ms -> JUMP 100 ms -> RECOVER -> SAFE (open loop: the label is the intent, the fly does not move)
    for i, img in enumerate(frames):
        t_frame = time.perf_counter(); cols = cam.columns(img)
        lum16 = neuron_luminance(cols, th16); lum78 = neuron_luminance(cols, th78)
        if keep_vectors:
            V16.append(np.nan_to_num(lum16, nan=-1.0).astype(np.float16)); V78.append(np.nan_to_num(lum78, nan=-1.0).astype(np.float16))
        c16 = columns_from_neurons(lum16, th16); e = edge_drive(c16)                          # looming: R1-6 neurons
        if sat_mask:
            e[saturated_columns(cam, img)] = 0.0
        f = fe.update(e, c16) if getattr(fe, "wants_lum", False) else fe.update(e)
        frozen = trig.update(i / fps, f["avg"]) if trig else False; escape = esc.update(i / fps, trig_frozen=bool(frozen))
        if photo is not None and i % photo_every == 0:
            held = photo.turn(columns_from_neurons(lum78, th78), bg if bg is not None else float(np.nanmedian(cols)))
        turn, peak = held
        rows.append(dict(frame=i, t=i / fps, M_L=f["mL"], M_R=f["mR"], M=f["m"], M_avg=f["avg"], frozen=int(frozen), escape=escape, turn_raw=turn,
                         turn_cmd=0.0 if frozen else turn, blob_peak=peak, frame_ms=(time.perf_counter() - t_frame) * 1e3,
                         azimuth_of_max=float(np.degrees(cam.az[np.argmax(img[np.abs(cam.el) < np.deg2rad(20)].mean(0))]))))
    log = pd.DataFrame(rows)
    return (log, np.array(V16), np.array(V78)) if keep_vectors else log


# ------------------------------------------------------------------ synthetic clips
def _scene(texture, seed_tex):
    base = np.full((H_PX, W_PX), 0.35, np.float32)
    if texture:
        tex = np.random.default_rng(seed_tex).random((H_PX // 12 + 1, W_PX // 12 + 1)).astype(np.float32)
        base += 0.12 * (cv2.resize(tex, (W_PX, H_PX), interpolation=cv2.INTER_CUBIC) - 0.5)
    return base


def synth_clip(kind, seconds, seed):
    """A: bright Gaussian light sweeping left -> right. B: dark disc approaching (r = 5 cm, 1.0 m -> 5 cm at 0.5 m/s from t = 1 s, gone at 4 s).
    C: static textured scene. G: uniform gray. All with sensor noise sigma 0.03 of full scale (an assumption, not a measured webcam)."""
    rng = np.random.default_rng(seed); cam = Pinhole(W_PX, H_PX); n = int(seconds * FPS)
    scene = _scene(kind != "G", 7)
    xs, ys = np.meshgrid(np.arange(W_PX), np.arange(H_PX)); frames = []
    for i in range(n):
        t = i / FPS; im = scene.copy()
        if kind == "A":
            az = np.deg2rad(25 - 50 * np.clip((t - 0.5) / (seconds - 1.0), 0, 1)); cx = (W_PX - 1) / 2 - cam.f * np.tan(az)
            r = 7.0; g = lambda s: np.exp(-0.5 * (((xs - cx) ** 2 + (ys - H_PX / 2) ** 2) / s ** 2))
            im = np.clip(0.55 * im + 0.45 * g(r) + 0.25 * g(r * 3), 0, 1)
        elif kind == "B" and 1.0 <= t <= 4.0:
            d = max(1.0 - 0.5 * (t - 1.0), 0.05); rho = np.arctan(0.05 / d); cxp = (W_PX - 1) / 2 - cam.f * np.tan(np.deg2rad(5)); rad = cam.f * np.tan(rho)
            im[((xs - cxp) ** 2 + (ys - H_PX / 2) ** 2) < rad ** 2] = 0.08
            im = cv2.GaussianBlur(im, (0, 0), 1.0)
        frames.append(np.clip(im + 0.03 * rng.standard_normal(im.shape).astype(np.float32), 0, 1))
    return frames


def to_bgr_u8(img):
    return cv2.cvtColor((np.clip(img, 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


def side_by_side(frames, log, theta, path):
    """camera frame | retinotopic heatmap (azimuth x last 3 s) | response overlays (freeze text, averaged signal, turn arrow)"""
    h, w = frames[0].shape; cam = Pinhole(w, h); out = []; hist = []
    for i, img in enumerate(frames):
        hist.append(edge_drive(cam.columns(img)))
        heat = np.array(hist[-90:]).T; heat = np.pad(heat, ((0, 0), (90 - heat.shape[1], 0)))
        hm = cv2.resize(cv2.applyColorMap((np.clip(heat / 0.25, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), (w, h), interpolation=cv2.INTER_NEAREST)[::-1]
        row = log.iloc[i]; panel = np.zeros((h, w, 3), np.uint8); col = (0, 0, 255) if row.frozen else (80, 200, 80)
        st = getattr(row, "escape", None); col = {"FREEZE": (0, 230, 255), "JUMP": (60, 60, 255), "RECOVER": (255, 160, 70)}.get(st, col)
        cv2.putText(panel, st if st in ("FREEZE", "JUMP", "RECOVER") else ("FREEZE" if row.frozen else "walking"), (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 2)
        cv2.putText(panel, f"M_avg {row.M_avg:.1e}  thr {theta:.1e}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(panel, f"turn {row.turn_cmd:+.2f}", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.rectangle(panel, (10, 95), (10 + int(min(row.M_avg / max(theta * 2, 1e-12), 1) * 140), 105), col, -1)
        cv2.line(panel, (80, 92), (80, 108), (255, 255, 255), 1)
        cx, cy = w // 2, h - 40; L = int(np.clip(row.turn_cmd, -1, 1) * 80)
        if abs(L) > 2:
            cv2.arrowedLine(panel, (cx, cy), (cx + L, cy), (0, 200, 255), 3, tipLength=0.3)
        cv2.putText(panel, "turn: <- left   right ->", (cx - 85, cy + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        cv2.putText(panel, f"t={row.t:.2f}s", (w - 90, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        out.append(np.hstack([to_bgr_u8(img), hm, panel]))
    write_video(path, out)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--synth", action="store_true"); ap.add_argument("--video"); ap.add_argument("--theta", type=float)
    ap.add_argument("--hfov", type=float, default=HFOV_DEG)
    a = ap.parse_args(argv); OUT.mkdir(parents=True, exist_ok=True); cfg = Config()
    ids16, th16 = neuron_azimuth(["R1-6"]); ids78, th78 = neuron_azimuth(["R7", "R8"]); maps = (ids16, th16, ids78, th78)
    print(f"neurons mapped: R1-6 {len(ids16)}, R7/R8 {len(ids78)}; camera FOV {a.hfov:.0f} deg -> {np.mean(np.abs(np.degrees(th16)) <= a.hfov / 2):.1%} of R1-6 neurons see the image")
    if a.video:
        fr = read_frames(a.video); log = replay(fr, a.theta, maps, a.hfov); log.to_csv(OUT / (Path(a.video).stem + "_log.csv"), index=False); print(log.describe().T); return
    clips = {"baseline": synth_clip("C", 20.0, 11), "A": synth_clip("A", 8.0, 21), "B": synth_clip("B", 8.0, 31), "C": synth_clip("C", 8.0, 41), "Cgray": synth_clip("G", 8.0, 51)}
    for k, fr in clips.items():
        write_video(OUT / f"clip_{k}.mp4", [to_bgr_u8(f) for f in fr])
    base_log = replay(clips["baseline"], None, maps, a.hfov); skip = int(0.5 * FPS)                  # ignore the 0.5 s start-up of the leaky average
    theta = calibrate_threshold(base_log.M_avg.values[skip:], 1.3)
    print(f"baseline clip: {len(clips['baseline'])/FPS:.0f} s, smoothed front-end signal mean {base_log.M_avg.values[skip:].mean():.2e} max {base_log.M_avg.values[skip:].max():.2e}  ->  threshold = 1.3 x max = {theta:.3e}")
    photo = Phototaxis(cfg); summary = {"threshold": theta}
    for k in ("A", "B", "C", "Cgray"):
        log, V16, V78 = replay(clips[k], theta, maps, a.hfov, photo=photo, bg=float(np.median(clips[k][0])), keep_vectors=True)
        log.to_csv(OUT / f"clip_{k}_log.csv", index=False)
        np.savez_compressed(OUT / f"clip_{k}_neurons.npz", R16_luminance=V16, R78_luminance=V78, R16_root_ids=ids16, R78_root_ids=ids78, R16_azimuth=th16, R78_azimuth=th78)   # -1 = outside FOV
        frames = side_by_side(clips[k], log, theta, OUT / f"clip_{k}_replay.mp4")
        for idx, name in ((len(frames) // 8, "early"), (int(len(frames) * 0.4), "mid"), (int(len(frames) * 0.6), "late")):
            cv2.imwrite(str(OUT / f"clip_{k}_{name}.png"), frames[idx])
        fz = log.frozen.values.astype(int); on = np.where(np.diff(fz) == 1)[0]
        summary[k] = dict(freezes=int(len(on)), first_freeze_s=None if len(on) == 0 else float(log.t.values[on[0] + 1]), frozen_frames=int(fz.sum()), max_M_avg=float(log.M_avg.max()))
        print(k, summary[k], flush=True)
    A = pd.read_csv(OUT / "clip_A_log.csv"); mv = A[(A.t > 0.5) & (A.t < 7.0)]
    exp = -np.sin(np.deg2rad(mv.azimuth_of_max.values)); r = np.corrcoef(exp, mv.turn_raw.values)[0, 1]; big = np.abs(mv.azimuth_of_max.values) > 5
    summary["A_phototaxis"] = dict(corr_with_minus_sin_azimuth=float(r), sign_correct_frac=float((np.sign(mv.turn_raw.values[big]) == np.sign(exp[big])).mean()),
                                   turn_at_start=float(A.turn_raw.iloc[:10].mean()), turn_at_end=float(A.turn_raw.iloc[-10:].mean()))
    print("A phototaxis:", summary["A_phototaxis"]); json.dump(summary, open(OUT / "summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
