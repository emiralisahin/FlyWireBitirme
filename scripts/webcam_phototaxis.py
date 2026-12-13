"""Demo 5: live phototaxis on a real camera. Camera -> LightDetector (flysim/light_detector.py, every frame) -> smoothed bearing ->
Phototaxis.turn_at_bearing (retinotopy -> W -> LIF -> ridge decoder over all DNs) in a background thread that samples the latest bearing.
Turn = mean of the last --turn-window brain runs (one run is a noisy draw, sd ~0.18). If that mean is not 2 standard errors from 0
(|mean| < 2 * 0.18 / sqrt(n)) the brain is undecided and the turn falls back to -sin(bearing), the decoder's own training target, computed from the
detector bearing (NOT the connectome). Inside +-5 deg (--centre-deg) the fallback is always used: there the target |sin| <= 0.087 is below one
standard error of the 5-run mean (0.08), so the brain can only look 'decided' through its 0-deg bias or through runs still from the other side
(live 20261210_111255: all 11 confident wrong-sign brain frames were at |bearing| < 5 deg, during centre crossings).
The average uses only the runs whose input bearing is on the light's current side: right after a crossing the window still holds runs from the
other side (live 20261210_111833: 2 wrong frames at -7.4/-9.2 deg; re-scored with this rule 0 wrong in both live CSVs, brain share 45 -> 44%).
CSV `runs_used` lists the runs behind each frame as input_bearing:turn. The arrow colour and the CSV `source` column say which one is shown; --no-fallback shows the brain alone.
Open loop: the camera is not on a fly, so the turn is shown as a command (arrow), not executed. q quits.
Run: PYTHONPATH=. python scripts/webcam_phototaxis.py --cam 1 [--record outputs/demo_for_advisor/05_webcam_phototaxis/demo.mp4]"""
import os; os.environ.setdefault("FLYSIM_DATA", "flywire")   # Demos 1-5 stay on FlyWire (PROJECT_STATE 16.37)
import argparse
import csv
import sys
import threading
import time

import cv2
import numpy as np

from flysim.camera_replay import Phototaxis
from flysim.config import Config
from collections import deque

from flysim.light_detector import LightDetector

RUN_SD = 0.18                                                           # sd of one brain run at a fixed bearing (measured, 8 draws x 66 angles)

ap = argparse.ArgumentParser(); ap.add_argument("--cam", default="1", help="camera index or a video file")
ap.add_argument("--hfov", type=float, default=67.0, help="deg (iPhone 67, webcam 60)"); ap.add_argument("--floor", type=float, default=0.9)
ap.add_argument("--turn-window", type=int, default=5, help="brain runs averaged (~0.5 s at 9 Hz)"); ap.add_argument("--no-fallback", action="store_true")
ap.add_argument("--centre-deg", type=float, default=5.0, help="inside this |bearing| the bearing rule is used, not the brain")
ap.add_argument("--record", default="", help="mp4 path for the composited demo"); ap.add_argument("--csv", default=f"outputs/webcam_phototaxis_{time.strftime('%Y%m%d_%H%M%S')}.csv")
a = ap.parse_args(); cap = cv2.VideoCapture(int(a.cam) if a.cam.isdigit() else a.cam)
if not cap.isOpened(): sys.exit(f"camera/video {a.cam} not available")
det = LightDetector(a.hfov, a.floor); photo = Phototaxis(Config())
shared = dict(bearing=float("nan"), turn_raw=0.0, turn_bearing=float("nan"), brain_hz=0.0, stop=False); lock = threading.Lock()


runs = deque(maxlen=a.turn_window)


def brain_worker():                                                     # one LIF snapshot (~64 ms on GPU) per loop on the newest bearing; no light -> turn 0
    while not shared["stop"]:
        with lock: b = shared["bearing"]
        t0 = time.perf_counter(); turn = photo.turn_at_bearing(b)
        if not np.isfinite(b): time.sleep(0.03)
        with lock:
            if not np.isfinite(b): runs.clear()
            else: runs.append((b, float(turn)))                          # keep each run's input bearing: the average uses only runs on the light's current side
            shared.update(turn_raw=float(turn), turn_bearing=b, brain_hz=1.0 / max(time.perf_counter() - t0, 1e-3))


threading.Thread(target=brain_worker, daemon=True).start(); vw = None; t0 = time.time(); k = 0
COL = {"TRACK": (0, 255, 0), "HOLD": (0, 220, 255), "NONE": (150, 150, 150)}
with open(a.csv, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["frame", "t", "mean", "conf", "state", "bearing_deg", "turn", "turn_from_bearing_deg", "turn_raw", "brain_turn", "brain_conf", "source", "runs_used"])
    while True:
        ok, im = cap.read()
        if not ok: break
        im = cv2.resize(im, (640, round(im.shape[0] * 640 / im.shape[1])), interpolation=cv2.INTER_AREA); h = im.shape[0]
        bearing, state, conf = det.process(im); s = 640 / det.width
        with lock:
            shared["bearing"] = bearing; hz, tb, traw = shared["brain_hz"], shared["turn_bearing"], shared["turn_raw"]
            used = [(rb, rt) for rb, rt in runs if np.sign(rb) == np.sign(bearing)]   # runs from before a centre crossing are a different stimulus (lag)
        bt = float(np.mean([rt for _, rt in used])) if used else 0.0; bc = abs(bt) / (RUN_SD / np.sqrt(len(used))) if used else 0.0
        if not np.isfinite(bearing): turn, src = 0.0, "none"
        elif a.no_fallback or (bc >= 2.0 and abs(np.degrees(bearing)) >= a.centre_deg): turn, src = bt, "brain"
        else: turn, src = -float(np.sin(bearing)), "fallback"              # same convention as the decoder target: light left (+) -> turn < 0 (left)
        w.writerow([k, f"{time.time() - t0:.3f}", f"{det.mean:.3f}", f"{conf:.3f}", state, f"{np.degrees(bearing):+.1f}", f"{turn:+.3f}", f"{np.degrees(tb):+.1f}", f"{traw:+.3f}", f"{bt:+.3f}", f"{bc:.2f}", src, ";".join(f"{np.degrees(rb):+.1f}:{rt:+.2f}" for rb, rt in used)]); k += 1
        col = COL[state]
        if det.pos:                                                     # light circle + bearing line from the bottom centre ("the fly")
            p = (int(det.pos[0] * s), int(det.pos[1] * s)); cv2.circle(im, p, 22, col, 3); cv2.line(im, (320, h - 1), p, col, 1)
        panel = np.zeros((h, 260, 3), np.uint8); c = (130, h // 2)              # turn command panel: arrow rotates with the decoder output
        ang = np.deg2rad(90 * np.clip(turn, -1, 1)); tip = (int(c[0] + 90 * np.sin(ang)), int(c[1] - 90 * np.cos(ang)))
        cv2.circle(panel, c, 95, (60, 60, 60), 1); cv2.arrowedLine(panel, c, tip, {"brain": (0, 200, 255), "fallback": (255, 200, 0), "none": (90, 90, 90)}[src], 5, tipLength=0.25)
        side = "no light" if state == "NONE" else ("turn LEFT" if turn < -0.05 else "turn RIGHT" if turn > 0.05 else "straight")
        for i, txt in enumerate(("FLY BRAIN (LIF, 139k neurons)", f"turn {turn:+.2f}  {side}", f"source: {'BRAIN' if src == 'brain' else 'FALLBACK (bearing rule)' if src == 'fallback' else '-'}",
                                 f"brain {bt:+.2f}  ({bc:.1f} SE from 0)", f"light {state}  conf {conf:.2f}",
                                 f"bearing {np.degrees(bearing):+.0f} deg" if np.isfinite(bearing) else "bearing -", f"brain {hz:.0f} Hz")):
            cv2.putText(panel, txt, (8, 22 + 20 * i if i < 4 else h - 70 + 20 * (i - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1)
        out = np.hstack([im, panel])
        if a.record:
            vw = vw or cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), 30, out.shape[1::-1]); vw.write(out)
        cv2.imshow("webcam phototaxis", out)
        if cv2.waitKey(1) & 0xFF == ord("q"): break
shared["stop"] = True; cap.release(); vw and vw.release(); cv2.destroyAllWindows(); print(f"{k} frames -> {a.csv}" + (f", video -> {a.record}" if a.record else ""))
