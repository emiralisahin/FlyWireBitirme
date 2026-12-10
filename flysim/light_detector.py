"""Real-video light detector for phototaxis: brightest connected region + absolute floor + confidence-weighted smoothing + hold-on-loss.
Replaces the fixed column-contrast gate (a column 0.05 brighter than the background), which fired on wall gradients in 39-100% of light-free frames.
Offline (outputs/camera_real/exp_bright_region.txt): no-light region mean <= 0.50 (webcam) / <= 0.82 (phone), flashlight 0.98; live iPhone wall ~0.70, flashlight 0.95-0.99.
Bearing convention as everywhere in flysim: radians, + = left of the optical axis. Self-check: python -m flysim.light_detector"""
import cv2
import numpy as np

def brightest_region(v, margin=0.1):
    """Largest 8-connected component of pixels within `margin` of the frame maximum. v: brightness in [0, 1]."""
    _, lab, st, _ = cv2.connectedComponentsWithStats((v >= v.max() - margin).astype(np.uint8), connectivity=8)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


class LightDetector:
    """process(frame) -> (bearing rad or nan, state 'TRACK' | 'HOLD' | 'NONE', confidence 0..1). frame: BGR uint8 or brightness float [0, 1].
    confidence = (mean - floor) / (1 - floor); EMA weight max(confidence, alpha_min) (bright = reliable centroid = followed fast);
    when the light is lost the last smoothed position is kept for `hold` frames. Overlay data: .mask, .mean, .raw, .pos (pixels)."""

    def __init__(self, hfov_deg, floor=0.9, alpha_min=0.3, hold=10, width=320):
        self.hfov, self.floor, self.alpha_min, self.hold, self.width = hfov_deg, floor, alpha_min, hold, width
        self.pos, self.lost, self.mask, self.mean, self.raw = None, 0, None, 0.0, (np.nan, np.nan)

    def brightness(self, frame):
        v = frame.max(2) if frame.ndim == 3 else frame
        v = cv2.resize(v, (self.width, round(v.shape[0] * self.width / v.shape[1])), interpolation=cv2.INTER_AREA)
        return v.astype(np.float32) / 255.0 if v.dtype == np.uint8 else v.astype(np.float32)

    def process(self, frame):
        v = self.brightness(frame); m = brightest_region(v); w = v * m; ys, xs = np.indices(v.shape)
        self.mask, self.mean, self.raw = m, float(v[m].mean()), (float((w * xs).sum() / w.sum()), float((w * ys).sum() / w.sum()))
        conf = float(np.clip((self.mean - self.floor) / (1.0 - self.floor), 0, 1))
        if self.mean >= self.floor:
            a = 1.0 if self.pos is None else max(conf, self.alpha_min)
            self.pos = self.raw if self.pos is None else tuple(a * r + (1 - a) * p for r, p in zip(self.raw, self.pos)); self.lost = 0; state = "TRACK"
        else:
            self.lost += 1
            if self.pos is None or self.lost > self.hold: self.pos = None; state = "NONE"
            else: state = "HOLD"
        f = (self.width / 2) / np.tan(np.deg2rad(self.hfov) / 2)                   # same pinhole as camera_replay.Pinhole
        return (float(-np.arctan2(self.pos[0] - (self.width - 1) / 2, f)) if self.pos else float("nan")), state, conf


if __name__ == "__main__":
    W, Hh, HF = 320, 180, 67.0; xs, ys = np.meshgrid(np.arange(W), np.arange(Hh)); f = (W / 2) / np.tan(np.deg2rad(HF) / 2)
    spot = lambda az: np.clip(0.4 + 0.6 * np.exp(-0.5 * ((xs - ((W - 1) / 2 - f * np.tan(az))) ** 2 + (ys - Hh / 2) ** 2) / 8.0 ** 2), 0, 1).astype(np.float32)
    for deg in (-25, 0, 25):
        d = LightDetector(HF); b, s, c = d.process(spot(np.deg2rad(deg))); assert s == "TRACK" and abs(np.degrees(b) - deg) < 1.0, (deg, b, s)
    d = LightDetector(HF, hold=2); d.process(spot(0.2)); wall = np.full((Hh, W), 0.7, np.float32)
    assert [d.process(wall)[1] for _ in range(3)] == ["HOLD", "HOLD", "NONE"]                  # occlusion: hold 2 frames, then no light
    assert LightDetector(HF).process(wall)[1] == "NONE"                                         # a 0.7 wall is not a light
    print("light_detector self-check OK")
