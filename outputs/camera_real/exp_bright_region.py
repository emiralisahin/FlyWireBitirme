"""Adaptive "brightest region" light detector, offline test (replaces the fixed 0.05 column-contrast gate, see exp_light_gate.txt).
A: top 1% brightest pixels.  B: largest connected component above (max - 0.1).  C: B, but "no light" unless the region mean >= 0.6.
Frames: HSV V channel (max of R,G,B) in [0,1], downscaled to 320 px wide. Run: PYTHONPATH=. python outputs/camera_real/exp_bright_region.py"""
import cv2
import numpy as np

R = "outputs/camera_real/"
CLIPS = {"raw/H": 0, "raw/C": 0, "raw_paper/H_clean": 0, "raw_paper/B_med": 0, "raw_paper_phone/H_clean_v2": 0, "raw_paper_phone/C": 0,
         "raw_paper_phone/B_med_1": 0, "raw/A": 1, "raw/B_old_flashlight": 1}          # 1 = a light source is in the clip
FLOOR, MARGIN, TOPK = 0.6, 0.1, 0.01


def frames_v(path, width=320):
    cap = cv2.VideoCapture(path); out = []
    while True:
        ok, im = cap.read()
        if not ok: break
        v = im.max(2); out.append(cv2.resize(v, (width, round(v.shape[0] * width / v.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
    cap.release(); return out


def mask_a(f): return f >= np.quantile(f, 1 - TOPK)


def mask_b(f):
    n, lab, st, _ = cv2.connectedComponentsWithStats((f >= f.max() - MARGIN).astype(np.uint8), connectivity=8)
    return lab == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))


def centroid(f, m):
    w = f * m; ys, xs = np.indices(f.shape); s = w.sum(); return (float((w * xs).sum() / s), float((w * ys).sum() / s))


def stats(fr, mf):
    mean, cx, cy, area = [], [], [], []
    for f in fr:
        m = mf(f); mean.append(float(f[m].mean())); x, y = centroid(f, m); cx.append(x); cy.append(y); area.append(int(m.sum()))
    return np.array(mean), np.array(cx), np.array(cy), np.array(area)


if __name__ == "__main__":
    tracks = {}
    print(f"{'clip':28s} {'light':5s} {'var':3s} {'region mean (med / min / max)':30s} {'>=0.6':>6s} {'cx std':>7s} {'cy std':>7s} {'|dcx| med':>9s} {'area med':>8s}")
    for k, lit in CLIPS.items():
        fr = frames_v(R + k + ".mp4"); w = fr[0].shape[1]
        for name, mf in (("A", mask_a), ("B", mask_b)):
            mean, cx, cy, area = stats(fr, mf)
            print(f"{k:28s} {lit:5d} {name:3s} {np.median(mean):.3f} / {mean.min():.3f} / {mean.max():.3f}{'':12s} {np.mean(mean >= FLOOR):6.0%} {cx.std():7.1f} {cy.std():7.1f} {np.median(np.abs(np.diff(cx))):9.1f} {np.median(area):8.0f}")
            if name == "B": tracks[k] = (fr, cx, cy, mean)
    print(f"C = B gated by region mean >= {FLOOR}: the '>=0.6' column of the B rows is C's detection rate (light clips) / false-positive rate (no-light clips).")
    for k in ("raw/A", "raw/B_old_flashlight"):                         # contact sheet: 8 frames with the B centroid (green = passes C, red = rejected)
        fr, cx, cy, mean = tracks[k]; idx = np.linspace(0, len(fr) - 1, 8).astype(int); tiles = []
        for i in idx:
            t = cv2.cvtColor((fr[i] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR); col = (0, 255, 0) if mean[i] >= FLOOR else (0, 0, 255)
            cv2.circle(t, (int(cx[i]), int(cy[i])), 8, col, 2); cv2.putText(t, f"{i} {mean[i]:.2f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1); tiles.append(t)
        cv2.imwrite(R + f"exp_bright_region_{k.split('/')[1]}.png", np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
