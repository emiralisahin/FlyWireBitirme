import numpy as np, cv2
from flysim.calibration import read_real
R = "outputs/camera_real/raw_paper_phone/"
def widths(name, n=None):
    fr, ts, nm = read_real(R + name + ".mp4", 320); W = fr[0].shape[1]; G = np.array(fr if n is None else fr[:n]); thr = 0.5 * np.median(G[:30]); w = []
    for g in G:
        k, lab, st, cen = cv2.connectedComponentsWithStats((g < thr).astype(np.uint8), connectivity=8)
        if k > 1: j = 1 + int(np.argmax(st[1:, 4])); w.append(st[j, 2])
    return np.array(w), W
res = {}
for name, n in (("C", None), ("B_med_1", 30), ("B_med_2", 30), ("B_med_3", 30), ("H_clean_v2", None)):
    w, W = widths(name, n); res[name] = np.median(w); print(f"{name:11s} paper width in the 320-px frame: median {np.median(w):.0f} px ({np.median(w) / W:.1%} of the frame), range {w.min()}..{w.max()}" + ("  [first 1 s = still lead-in]" if n else ""))
# pinhole geometry: width_frac = tan(theta/2) / tan(hfov/2), theta = 2 atan((paper/2)/d)
def hfov_from(frac, paper, d): return 2 * np.degrees(np.arctan(np.tan(np.arctan((paper / 2) / d)) / frac))
def dist_from(frac, paper, hfov): return (paper / 2) / (frac * np.tan(np.radians(hfov) / 2))
fC, fH = res["C"] / 320, res["H_clean_v2"] / 320
print("\nif C was at 60 cm and the paper is A4 landscape (29.7 cm wide): implied hfov = %.1f deg" % hfov_from(fC, 29.7, 60))
print("   (A4 portrait 21 cm wide would give %.1f deg - not plausible, so landscape fits)" % hfov_from(fC, 21, 60))
for hf in (65, 67, 70): print(f"at hfov {hf} deg: C implied distance {dist_from(fC, 29.7, hf):.0f} cm, H_clean_v2 implied distance {dist_from(fH, 29.7, hf):.0f} cm (ratio {dist_from(fH, 29.7, hf) / dist_from(fC, 29.7, hf):.2f})")
print("if H_clean_v2 had really been at 40 cm, its paper would need hfov = %.0f deg (impossible for the main camera); at 80 cm: %.1f deg; at 90 cm: %.1f deg" % (hfov_from(fH, 29.7, 40), hfov_from(fH, 29.7, 80), hfov_from(fH, 29.7, 90)))
