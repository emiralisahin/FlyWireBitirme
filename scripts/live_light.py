"""Live test of the real-video light detector (flysim/light_detector.py). No brain, detection only.
Red tint = selected region; small dot = raw centroid; large circle = smoothed position (green TRACK, yellow HOLD = light lost, last position kept). q quits.
Run: PYTHONPATH=. python scripts/live_light.py --cam 1        (or --cam <video file> to replay a clip; add --no-show for a headless CSV run)"""
import os; os.environ.setdefault("FLYSIM_DATA", "flywire")   # Demos 1-5 stay on FlyWire (PROJECT_STATE 16.37)
import argparse
import csv
import sys
import time

import cv2
import numpy as np

from flysim.light_detector import LightDetector

ap = argparse.ArgumentParser(); ap.add_argument("--cam", default="1", help="camera index or a video file")
ap.add_argument("--hfov", type=float, default=67.0, help="horizontal field of view, deg (iPhone 67, webcam 60)")
ap.add_argument("--floor", type=float, default=0.9, help="offline: webcam no-light <= 0.50, phone no-light up to 0.82; live iPhone wall ~0.70, flashlight 0.95-0.99")
ap.add_argument("--alpha-min", type=float, default=0.3, help="lowest EMA weight of a new detection (0.3 at 30 fps = ~2 frames lag)")
ap.add_argument("--hold", type=int, default=10, help="frames the last position is kept after the light is lost (occlusion)")
ap.add_argument("--csv", default=f"outputs/live_light_{time.strftime('%Y%m%d_%H%M%S')}.csv"); ap.add_argument("--no-show", action="store_true")
a = ap.parse_args(); cap = cv2.VideoCapture(int(a.cam) if a.cam.isdigit() else a.cam)
if not cap.isOpened(): sys.exit(f"camera/video {a.cam} not available")
det = LightDetector(a.hfov, a.floor, a.alpha_min, a.hold); t0 = time.time(); k = 0
with open(a.csv, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["frame", "t", "mean", "area", "raw_x", "raw_y", "conf", "state", "sm_x", "sm_y", "bearing_deg"])
    while True:
        ok, im = cap.read()
        if not ok: break
        im = cv2.resize(im, (320, round(im.shape[0] * 320 / im.shape[1])), interpolation=cv2.INTER_AREA)
        bearing, state, conf = det.process(im); m, raw = det.mask, det.raw; sm = det.pos or (float("nan"), float("nan"))
        w.writerow([k, f"{time.time() - t0:.3f}", f"{det.mean:.3f}", int(m.sum()), f"{raw[0]:.1f}", f"{raw[1]:.1f}", f"{conf:.3f}", state, f"{sm[0]:.1f}", f"{sm[1]:.1f}", f"{np.degrees(bearing):+.1f}"]); k += 1
        if a.no_show: continue
        im[m] = (0.5 * im[m] + (0, 0, 127)).astype(np.uint8); col = {"TRACK": (0, 255, 0), "HOLD": (0, 220, 255), "NONE": (150, 150, 150)}[state]
        if det.mean >= a.floor: cv2.circle(im, (int(raw[0]), int(raw[1])), 3, (255, 255, 255), -1)
        if det.pos: cv2.circle(im, (int(sm[0]), int(sm[1])), 12, col, 2)
        cv2.putText(im, f"{state}  mean {det.mean:.2f}  conf {conf:.2f}  bearing {np.degrees(bearing):+.0f} deg", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1)
        cv2.imshow("live_light", cv2.resize(im, None, fx=2, fy=2))
        if cv2.waitKey(1) & 0xFF == ord("q"): break
cap.release(); cv2.destroyAllWindows(); print(f"{k} frames -> {a.csv}")
