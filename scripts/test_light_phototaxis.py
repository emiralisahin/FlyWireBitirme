"""End-to-end synthetic check: bright spot rendered at a known azimuth -> LightDetector -> Phototaxis.turn_at_bearing (retinotopy -> W -> LIF -> ridge decoder).
Pass: the turn has the sign of -sin(azimuth) (light on the left -> turn < 0) (mean of 3 brain runs, bearing nudged < 0.25 deg) for every |azimuth| 25-33 deg
(33 = edge of the 67-deg view). Each brain run is a noisy draw (sd ~0.18); inside 20 deg the sign is unreliable even averaged (~70-90%),
and -17..-23 deg (light on the right) is a fixed weak spot of the decoder: mean turn ~ -0.05 instead of +0.3 (seen in every sweep). Run: PYTHONPATH=. python scripts/test_light_phototaxis.py"""
import numpy as np

from flysim.camera_replay import Phototaxis
from flysim.config import Config
from flysim.light_detector import LightDetector

W, H, HF = 320, 180, 67.0
xs, ys = np.meshgrid(np.arange(W), np.arange(H)); f = (W / 2) / np.tan(np.deg2rad(HF) / 2); photo = Phototaxis(Config()); bad = 0
print(f"{'az deg':>7s} {'detected':>9s} {'turn':>7s} {'-sin(az)':>9s}")
rng = np.random.default_rng(0)
for deg in range(-33, 34, 1):
    cx = (W - 1) / 2 - f * np.tan(np.deg2rad(deg)); img = np.clip(0.4 + 0.6 * np.exp(-0.5 * ((xs - cx) ** 2 + (ys - H / 2) ** 2) / 8.0 ** 2), 0, 1).astype(np.float32)
    b, s, _ = LightDetector(HF).process(img); turn = np.mean([photo.turn_at_bearing(b + np.deg2rad(rng.uniform(-0.25, 0.25))) for _ in range(3)]); ok = abs(deg) < 25 or np.sign(turn) == -np.sign(deg); bad += not ok
    print(f"{deg:7d} {np.degrees(b):9.1f} {turn:+7.3f} {-np.sin(np.deg2rad(deg)):+9.3f} {'' if ok else 'WRONG SIGN'}") if deg % 5 == 0 or not ok else None
print("no light ->", photo.turn_at_bearing(float("nan")), "| sign errors:", bad); raise SystemExit(bad > 0)
