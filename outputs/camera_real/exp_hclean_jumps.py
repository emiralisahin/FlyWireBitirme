import numpy as np
from flysim.calibration import read_real
fr, ts, nom = read_real("outputs/camera_real/raw_paper/H_clean.mp4"); G = np.array(fr)
d = np.abs(np.diff(G, axis=0)).mean((1, 2)); t = np.arange(1, len(G)) / nom
dup = d < 0.15 * np.median(d)
print("frame-to-frame mean abs diff: median %.4f, p95 %.4f, max %.4f at t=%.2fs (x%.1f the median)" % (np.median(d), np.percentile(d, 95), d.max(), t[d.argmax()], d.max() / np.median(d)))
print("near-duplicate frames (diff < 15%% of median): %d of %d (%.0f%%)" % (dup.sum(), len(d), 100 * dup.mean()))
top = np.argsort(d)[::-1][:5]; print("top-5 jumps (t, x median):", [(round(float(t[i]), 2), round(float(d[i] / np.median(d)), 1)) for i in top])
w = (t > 1.8) & (t < 2.6); print("around the radial peak 1.8-2.6 s: max diff x%.1f median, duplicates %d" % (d[w].max() / np.median(d), dup[w].sum()))
