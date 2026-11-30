from functools import partial
import numpy as np, cv2
from scipy.ndimage import uniform_filter1d
from flysim.calibration import read_real
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming_radial import RadialLoomingFrontEnd
i16, t16 = neuron_azimuth(["R1-6"]); i78, t78 = neuron_azimuth(["R7", "R8"]); maps = (i16, t16, i78, t78)
fr, ts, nom = read_real("outputs/camera_real/raw_paper/H_clean.mp4"); G = np.array(fr); dark = G < 0.10; H, W = G.shape[1:]
area = []; cx = []; wid = []; hei = []
for d in dark:
    n, lab, st, cen = cv2.connectedComponentsWithStats(d.astype(np.uint8), connectivity=8)
    j = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA])); area.append(st[j, cv2.CC_STAT_AREA]); cx.append(cen[j][0]); wid.append(st[j, cv2.CC_STAT_WIDTH]); hei.append(st[j, cv2.CC_STAT_HEIGHT])
area, cx, hei = map(np.array, (area, cx, hei)); s = lambda x: uniform_filter1d(x.astype(float), 7)
g = np.gradient(np.log(np.maximum(s(area), 1))) * nom; gh = np.gradient(np.log(np.maximum(s(hei), 1))) * nom; vx = np.gradient(s(cx)) * nom   # px/s
print("H_clean: paper HEIGHT (immune to yaw) range %d..%d px => max/min %.2fx ; centre-x speed: p50 %.0f, p95 %.0f px/s" % (hei.min(), hei.max(), hei.max() / hei.min(), np.percentile(np.abs(vx), 50), np.percentile(np.abs(vx), 95)))
for name, F in (("radial", RadialLoomingFrontEnd), ("radial+norm", partial(RadialLoomingFrontEnd, contrast_normalize=True))):
    a = replay(fr, None, maps, 60.0, fps=nom, frontend=F).M_avg.values
    def best(x):  # best correlation over lags -6..+6 frames (the 50 ms average lags the motion)
        return max((np.corrcoef(np.roll(x, L)[20:-20], a[20:-20])[0, 1], L) for L in range(-6, 7))
    print(f"{name:12s} corr with: area growth (signed) {best(g)[0]:+.2f} (lag {best(g)[1]}), expansion only (max(rate,0)) {best(np.maximum(g, 0))[0]:+.2f}, height growth {best(np.maximum(gh, 0))[0]:+.2f}, |lateral speed| {best(np.abs(vx))[0]:+.2f} (lag {best(np.abs(vx))[1]})")
