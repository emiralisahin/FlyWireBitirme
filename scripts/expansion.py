"""Optical-flow expansion score (Farneback) for the looming gate. Pure functions, no camera.

flow_of(prev, cur)            dense flow (H, W, 2), pixels/frame
expansion_score(flow, ...)    radial component of the flow about the image centre, normalised by the total flow magnitude.
  signed=False  spec formula  sum(max(radial,0)) / sum|flow|        in [0, 1]  (a retreat scores ~0, cannot go negative)
  signed=True                 sum(radial)         / sum|flow|        in [-1, 1] (retreat < 0)
  min_mag       ignore vectors shorter than this (px/frame)
  centre_w      weight by (1 - r/rmax)^centre_w (0 = off) so the middle of the frame counts more
  sectors       if > 0: split the frame into this many angular sectors, score each, return the mean over sectors and the number with score > sector_thr
"""
import cv2
import numpy as np

_GRID = {}


def _grid(h, w):
    if (h, w) not in _GRID:
        y, x = np.mgrid[0:h, 0:w].astype(np.float32); dx, dy = x - (w - 1) / 2, y - (h - 1) / 2; r = np.hypot(dx, dy) + 1e-6
        _GRID[(h, w)] = (dx / r, dy / r, r / r.max(), np.arctan2(dy, dx))
    return _GRID[(h, w)]


def flow_of(prev, cur):
    return cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def expansion_score(flow, signed=True, min_mag=0.0, centre_w=0.0, sectors=0, sector_thr=0.3):
    h, w = flow.shape[:2]; ux, uy, rn, ang = _grid(h, w); mag = np.hypot(flow[..., 0], flow[..., 1]); rad = flow[..., 0] * ux + flow[..., 1] * uy
    keep = mag > min_mag; wt = keep * ((1 - rn) ** centre_w if centre_w else 1.0)
    def score(m):
        den = float((mag * m).sum())
        if den < 1e-6: return 0.0
        return float(((rad if signed else np.maximum(rad, 0)) * m).sum() / den)
    if sectors <= 0: return score(wt), 0
    edges = np.linspace(-np.pi, np.pi, sectors + 1); sc = [score(wt * ((ang >= edges[i]) & (ang < edges[i + 1]))) for i in range(sectors)]
    return float(np.mean(sc)), int(sum(s > sector_thr for s in sc))


def divergence_score(flow, min_mag=0.3, blur=5):
    """Fixed-centre-free alternative: divergence of the (smoothed) flow field over its total gradient magnitude, on pixels that move. Pure local expansion about ANY centre -> +1,
    pure translation -> ~0 (uniform flow has no gradient), contraction -> -1. Range [-1, 1], comparable with expansion_score."""
    fx, fy = (cv2.GaussianBlur(flow[..., i], (0, 0), blur / 2) for i in (0, 1)); mag = np.hypot(flow[..., 0], flow[..., 1]); m = mag > min_mag
    dxx, dxy = np.gradient(fx, axis=1), np.gradient(fx, axis=0); dyx, dyy = np.gradient(fy, axis=1), np.gradient(fy, axis=0)
    den = float(((np.abs(dxx) + np.abs(dxy) + np.abs(dyx) + np.abs(dyy)) * m).sum())
    return float(((dxx + dyy) * m).sum() / den) if den > 1e-6 else 0.0


def centroid_sector_score(flow, min_mag=0.5, min_pix=50, sectors=8):
    """Signed expansion about the MOTION CENTROID (flow-magnitude-weighted mean position of the pixels that move), not the image centre.
    Per angular sector around the centroid: sum(radial flow) / sum(|flow|); the score is the mean over the sectors that contain motion, so it is +1 for an expansion about any
    centre, ~0 for translation (leading half +, trailing half -), -1 for a contraction. Fewer than `min_pix` moving pixels -> static (0). Returns (score, (cx, cy) or None, number of sectors with motion)."""
    mag = np.hypot(flow[..., 0], flow[..., 1]); m = mag > min_mag
    if int(m.sum()) < min_pix: return 0.0, None, 0
    ys, xs = np.nonzero(m); wgt = mag[ys, xs]; cx, cy = float((xs * wgt).sum() / wgt.sum()), float((ys * wgt).sum() / wgt.sum())
    dx, dy = xs - cx, ys - cy; r = np.hypot(dx, dy) + 1e-6; rad = (flow[ys, xs, 0] * dx + flow[ys, xs, 1] * dy) / r
    b = np.minimum(((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * sectors).astype(int), sectors - 1); sc = []
    for i in range(sectors):
        s = b == i
        if s.any(): sc.append(float(rad[s].sum() / wgt[s].sum()))
    return (float(np.mean(sc)) if sc else 0.0), (cx, cy), len(sc)


def fit_foe(xs, ys, vx, vy, wgt, c0=None, iters=6, a_min=0.003, bound=(320, 240)):
    """Focus of expansion from a radial flow model v = a * (p - f): fits a (expansion rate per frame) and f jointly by IRLS (Cauchy loss) on the moving pixels. The magnitude is part of
    the model, so it also locates the FOE of an ELONGATED object (arm: all flow vectors nearly parallel to the arm axis), where a direction-only fit is degenerate along the axis.
    Returns (fx, fy) or None when |a| < a_min (translation / noise: no expansion to locate) or the FOE lies more than one frame size outside the image."""
    w0 = np.minimum(wgt, np.percentile(wgt, 95)); w = w0.copy(); n = len(xs); Z = np.zeros(n); O = np.ones(n)
    A = np.concatenate([np.stack([xs, O, Z], 1), np.stack([ys, Z, O], 1)]); y = np.concatenate([vx, vy])           # unknowns (a, -a*fx, -a*fy)
    for it in range(iters):
        W2 = np.concatenate([w, w]); th = np.linalg.lstsq(A * np.sqrt(W2)[:, None], y * np.sqrt(W2), rcond=None)[0]
        r = np.hypot(vx - (th[0] * xs + th[1]), vy - (th[0] * ys + th[2])); sc = 1.4826 * np.median(r) + 0.1; w = w0 / (1.0 + (r / (2.5 * sc)) ** 2)
    if abs(th[0]) < a_min: return None
    fx, fy = -th[1] / th[0], -th[2] / th[0]
    if not (-bound[0] <= fx <= 2 * bound[0] and -bound[1] <= fy <= 2 * bound[1]): return None
    return float(fx), float(fy)


def foe_sector_score(flow, min_mag=0.5, min_pix=50, sectors=8, a_min=0.003):
    """centroid_sector_score with the sector centre = the focus of expansion (fit_foe); falls back to the motion centroid when the fit fails. Returns (score, centre, active sectors, 'foe'|'centroid'|'static')."""
    h, w = flow.shape[:2]; mag = np.hypot(flow[..., 0], flow[..., 1]); m = mag > min_mag
    if int(m.sum()) < min_pix: return 0.0, None, 0, "static"
    ys, xs = np.nonzero(m); wgt = mag[ys, xs]; vx, vy = flow[ys, xs, 0], flow[ys, xs, 1]; cx, cy = float((xs * wgt).sum() / wgt.sum()), float((ys * wgt).sum() / wgt.sum())
    foe = fit_foe(xs.astype(float), ys.astype(float), vx, vy, wgt, a_min=a_min, bound=(w, h)); method = "foe" if foe else "centroid"; fx, fy = foe or (cx, cy)
    dx, dy = xs - fx, ys - fy; r = np.hypot(dx, dy) + 1e-6; rad = (vx * dx + vy * dy) / r
    b = np.minimum(((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * sectors).astype(int), sectors - 1); sc = [float(rad[b == i].sum() / wgt[b == i].sum()) for i in range(sectors) if (b == i).any()]
    return (float(np.mean(sc)) if sc else 0.0), (fx, fy), len(sc), method
