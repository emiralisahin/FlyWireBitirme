"""Side-by-side demo videos from real (phone) clips: input frame | retinotopic activity | response (hybrid-B trigger).

    python scripts/make_demo_video.py [--out outputs/demo_for_advisor/02_real_video] [--clips B_med_1:02a_looming,H_clean_v2:02b_lateral,C:02c_static]

Thresholds are calibrated like everywhere else (1.3 x the maximum of each channel over the baseline clips C and H_clean_v2), so the lateral and static clips are clean by
construction and B_med is the test. The phototaxis branch is idle here: these clips contain no light source, and its light detector (a column 0.05 brighter than the
background) fires on the wall's own brightness gradient (0.07-0.08 in 96-100% of the frames of C and H_clean_v2), so the turn is shown as 0.
Left: input frame. Middle: R1-6 edge drive over azimuth x the last 3 s (an expanding object draws a V). Right: freeze state, cumulative (LPLC2-like) and rate (LC4-like, 120 ms)
channels against their thresholds (tick = threshold), a 3 s history and the turn command.
"""
import os; os.environ.setdefault("FLYSIM_DATA", "flywire")   # Demos 1-5 stay on FlyWire (PROJECT_STATE 16.37)
import argparse, subprocess, sys
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.calibration import episodes, read_real
from flysim.camera_replay import Pinhole, columns_from_neurons, edge_drive, neuron_azimuth, neuron_luminance
from flysim.looming import TH
from flysim.looming_radial import HybridFreezeTrigger, RadialLoomingFrontEnd
from flysim.brain_map import BrainMap, BrainReadout, EscapeState, glow

SRC = Path("outputs/camera_real/raw_paper_phone"); HFOV = 67.0; PW, PH = 480, 270; BANNER = 74; FONT = cv2.FONT_HERSHEY_SIMPLEX; SKIP = 15
RO = {}                                                                         # filled in main(): BrainReadout + tonic input for the DNp01 readout
EXPECT = {"B_med_1": "approaching paper: expect FREEZE", "H_clean_v2": "lateral camera motion: expect NO freeze", "C": "static scene: expect NO freeze"}


def signals(frames, fps, th16):
    """-> per-frame edge drive (72,), rate, cum for one clip (radial front-end, 120 ms rate average, 500 ms integral)."""
    h, w = frames[0].shape; cam = Pinhole(w, h, HFOV); fe = RadialLoomingFrontEnd(dt_ms=1000.0 / fps, delay_ms=1000.0 / fps, tau_ms=120.0); E, R, C = [], [], []
    for img in frames:
        e = edge_drive(columns_from_neurons(neuron_luminance(cam.columns(img), th16), th16)); f = fe.update(e); E.append(e); R.append(f["avg"]); C.append(f["cum"])
    return np.array(E), np.array(R), np.array(C)


def txt(img, s, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA); cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def card(lines, size):
    im = np.full((size[1], size[0], 3), 255, np.uint8)
    for k, (s, sc, th) in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(s, FONT, sc, th); cv2.putText(im, s, ((size[0] - tw) // 2, size[1] // 3 + k * 38), FONT, sc, (20, 20, 20), th, cv2.LINE_AA)
    return im


def render(name, label, clip, th, thr_c, thr_r, th16, cols_idx, out_dir, fps_out=30):
    gray, ts_, fps = read_real(SRC / f"{clip}.mp4", 320); disp = cv2.VideoCapture(str(SRC / f"{clip}.mp4")); E, R, C = signals(gray, fps, th16)
    trig = HybridFreezeTrigger(thr_c, thr_r, retrigger="rate"); fz, wait = [], []
    for i in range(len(gray)):
        f = trig.update(i / fps, C[i], R[i]); fz.append(f); wait.append((not f) and R[i] > thr_r)
    ro, I_base, WU = RO["ro"], RO["I"], RO["wu"]; bmap = RO["map"]; esc = EscapeState(); dn = 0.0
    fz, wait = np.array(fz), np.array(wait); ep = episodes(np.arange(len(gray)) / fps, fz.astype(int))
    frames = []; W_out = PW * 4; H_out = PH + BANNER; still = None
    for i in range(len(gray)):
        ok, bgr = disp.read(); bgr = cv2.resize(bgr, (PW, PH)); t = i / fps
        left = bgr.copy(); txt(left, f"input: {clip}.mp4   t={t:5.2f} s", (8, 22))
        lo = max(0, i - 89); heat = E[lo:i + 1][:, cols_idx]; heat = np.pad(heat, ((90 - len(heat), 0), (0, 0)))          # time (rows, newest at the bottom) x azimuth (+ = left)
        mid = cv2.resize(cv2.applyColorMap((np.clip(heat / 0.3, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO), (PW, PH), interpolation=cv2.INTER_NEAREST)
        txt(mid, "retinotopic activity (R1-6 edge drive)", (8, 22)); txt(mid, f"+{HFOV / 2 + 5:.0f} deg (left)", (8, PH - 8), 0.45); txt(mid, f"-{HFOV / 2 + 5:.0f} deg (right)", (PW - 140, PH - 8), 0.45); txt(mid, "0", (PW // 2 - 4, PH - 8), 0.45)
        txt(mid, "last 3 s (now = bottom)", (8, 44), 0.45, (200, 200, 200))
        right = np.full((PH, PW, 3), 30, np.uint8); txt(right, "response (hybrid B)", (8, 22))
        txt(right, "FREEZE" if fz[i] else "GO", (8, 72), 1.4, (60, 60, 255) if fz[i] else (90, 220, 90), 3)
        if wait[i]: txt(right, "rate high - waiting to re-trigger", (150, 62), 0.5, (60, 170, 255))
        for k, (nm, val, thr, y) in enumerate((("cumulative (LPLC2-like)", C[i], thr_c, 100), ("rate, 120 ms (LC4-like)", R[i], thr_r, 140))):
            txt(right, nm, (8, y), 0.45); cv2.rectangle(right, (8, y + 6), (PW - 20, y + 20), (90, 90, 90), 1); n = int(np.clip(val / (2 * thr), 0, 1) * (PW - 30)); cv2.rectangle(right, (9, y + 7), (9 + n, y + 19), (60, 60, 255) if fz[i] else (230, 160, 60), -1)
            cv2.line(right, (8 + (PW - 28) // 2, y + 3), (8 + (PW - 28) // 2, y + 24), (255, 255, 255), 1)
        txt(right, "tick = threshold (1.3 x max over C and H_clean_v2)", (8, 178), 0.4, (190, 190, 190))
        x0, x1, y0, y1 = 8, PW - 20, 190, 244; cv2.rectangle(right, (x0, y0), (x1, y1), (70, 70, 70), 1)
        for ch, thr, col in ((C, thr_c, (230, 160, 60)), (R, thr_r, (120, 200, 255))):
            seg = np.clip(ch[max(0, i - 89):i + 1] / (2 * thr), 0, 1); xs = np.linspace(x1 - (len(seg) - 1) * (x1 - x0) / 89, x1, len(seg)).astype(int); ys = (y1 - seg * (y1 - y0 - 2)).astype(int)
            for a in range(1, len(seg)): cv2.line(right, (xs[a - 1], ys[a - 1]), (xs[a], ys[a]), col, 1, cv2.LINE_AA)
        cv2.line(right, (x0, (y0 + y1) // 2), (x1, (y0 + y1) // 2), (255, 255, 255), 1, cv2.LINE_4)
        txt(right, "turn: 0 (no light source in this clip; phototaxis idle)", (8, 262), 0.42, (190, 190, 190))
        banner = np.full((BANNER, W_out, 3), 20, np.uint8); txt(banner, "Hybrid B: B_med fires, H/C clean", (10, 24), 0.8, (255, 255, 255), 2)
        txt(banner, f"{label}  |  {EXPECT[clip]}", (10, 50), 0.6, (120, 220, 255)); txt(banner, "thresholds calibrated on C and H_clean_v2 (so those two are clean by construction; B_med is the test)", (10, 68), 0.42, (190, 190, 190))
        if i % 3 == 0: dn = ro.dnp01(I_base, min(5.0 * C[i] / thr_c, 12.0), WU)                         # DNp01 readout (LIF run with current into LC4 + LPLC2), every 3rd frame, held in between
        esc_label = esc.update(t, trig_frozen=bool(fz[i]))                                                  # FREEZE 100 ms, JUMP 100 ms, then arbitration (the jump is an intent: nothing moves in a video)
        fr = np.vstack([banner, np.hstack([left, mid, right, bmap.render(t, glow(R[i], thr_r), glow(C[i], thr_c), float(np.clip(dn / 1000.0, 0, 1)), esc_label)])]); frames.append(fr)
        if still is None and fz[i] and clip == "B_med_1" and t > 0.5: still = fr
    if still is None: still = frames[len(frames) // 2]
    hdr = card([("Real video replay - hybrid B trigger", 1.1, 2), (f"{clip}.mp4 (iPhone, fixed paper, moving camera)", 0.7, 1), (EXPECT[clip], 0.7, 1), ("one camera, one session; detection latency about 0.2 s", 0.55, 1)], (W_out, H_out))
    tmp = out_dir / f"_{name}_tmp.mp4"; vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (W_out, H_out))
    for _ in range(int(1.5 * fps_out)): vw.write(hdr)
    for fr in frames: vw.write(fr)
    vw.release(); import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out_dir / f"{name}.mp4")], check=True); tmp.unlink()
    cv2.imwrite(str(out_dir / f"{name}_still.png"), still)
    print(f"{name}: {clip}  {len(gray) / fps:.1f} s clip  freeze episodes (onset s, duration s): {ep}  frozen {fz.mean():.0%}  max cum {C[SKIP:].max() / thr_c:.1f}x thr  max rate {R[SKIP:].max() / thr_r:.1f}x thr", flush=True)
    return ep


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs/demo_for_advisor/02_real_video"); ap.add_argument("--clips", default="B_med_1:02a_looming,H_clean_v2:02b_lateral,C:02c_static"); a = ap.parse_args()
    import torch
    from flysim.brain import LIFBrain
    from flysim.config import WARMUP_STEPS, Config
    cfg = Config(); br = LIFBrain(cfg.lif); I0 = torch.zeros(br.N, device=br.dev); I0[br.inL] = br.p.base_current; I0[br.inR] = br.p.base_current; RO.update(ro=BrainReadout(br, cfg.lif.dt), I=I0, wu=WARMUP_STEPS, map=BrainMap((PW, PH)))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); ids16, th16 = neuron_azimuth(["R1-6"]); az = np.degrees(TH); cols_idx = [k for k in np.argsort(-az) if abs(az[k]) <= HFOV / 2 + 5]
    base = {}
    for k in ("C", "H_clean_v2"):
        g, ts_, fps = read_real(SRC / f"{k}.mp4", 320); _, R, C = signals(g, fps, th16); base[k] = (R[SKIP:].max(), C[SKIP:].max())
    thr_r = 1.3 * max(v[0] for v in base.values()); thr_c = 1.3 * max(v[1] for v in base.values()); print(f"thresholds: cumulative {thr_c:.2e}, rate {thr_r:.2e}")
    for item in a.clips.split(","):
        clip, name = item.split(":"); render(name, {"B_med_1": "02a", "H_clean_v2": "02b", "C": "02c"}.get(clip, name) + f" {clip}", clip, None, thr_c, thr_r, th16, cols_idx, out)


if __name__ == "__main__":
    main()
