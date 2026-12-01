"""Offline validation of the optical-flow expansion score: synthetic ground-truth motions + the recorded clips.
    venv_flygym/Scripts/python.exe scripts/test_expansion.py [--synth] [--clips]
"""
import argparse, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expansion import centroid_sector_score, divergence_score, expansion_score, flow_of

W, H, N = 320, 240, 30
VARIANTS = {"spec (positive only)": dict(signed=False), "signed": dict(signed=True), "signed min_mag>1": dict(signed=True, min_mag=1.0),
            "signed centre-weighted": dict(signed=True, centre_w=1.0), "signed 8 sectors": dict(signed=True, sectors=8), "divergence": dict(div=True), "centroid 8 sectors": dict(cen=True)}


def synth(kind, seed=0):
    """N grey frames of a textured disc on a textured background. Returns uint8 frames."""
    rng = np.random.default_rng(seed); blur = lambda a, k: cv2.GaussianBlur(a, (0, 0), k)
    bg = (0.5 + 0.12 * blur(rng.standard_normal((H, W)).astype(np.float32), 2.0) / 0.1).clip(0, 1)
    tex = (0.5 + 0.5 * blur(rng.standard_normal((200, 200)).astype(np.float32), 2.0) / 0.1).clip(0.05, 0.95)
    out = []
    for i in range(N):
        u = i / (N - 1); cx, cy, r = W / 2, H / 2, 50.0
        if kind == "approach": r = 20 + 60 * u
        elif kind == "approach off-centre": r = 20 + 60 * u; cx, cy = 0.75 * W, 0.3 * H
        elif kind == "approach off-centre 2": r = 20 + 60 * u; cx, cy = 0.25 * W, 0.7 * H
        elif kind == "retreat off-centre": r = 80 - 60 * u; cx, cy = 0.75 * W, 0.3 * H
        elif kind == "retreat": r = 80 - 60 * u
        elif kind.startswith("lateral"): cx = 50 + (W - 100) * u; cy = H * float(kind.split("@")[1]) if "@" in kind else cy
        elif kind == "lateral R-to-L": cx = W - 50 - (W - 100) * u
        elif kind == "diagonal": cx, cy = 50 + (W - 100) * u, 50 + (H - 100) * u
        elif kind != "static": raise ValueError(kind)
        f = bg.copy(); d = max(int(round(2 * r)), 4); patch = cv2.resize(tex, (d, d), interpolation=cv2.INTER_LINEAR)
        yy, xx = np.mgrid[0:d, 0:d]; m = (xx - d / 2 + 0.5) ** 2 + (yy - d / 2 + 0.5) ** 2 <= (d / 2) ** 2
        x0, y0 = int(round(cx - d / 2)), int(round(cy - d / 2)); xs, ys = slice(max(x0, 0), min(x0 + d, W)), slice(max(y0, 0), min(y0 + d, H))
        pm = m[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]; pp = patch[ys.start - y0:ys.stop - y0, xs.start - x0:xs.stop - x0]; f[ys, xs][pm] = pp[pm]
        out.append((f * 255).astype(np.uint8))
    return out


def SC(f, kw):
    return (divergence_score(f), 0) if kw.get("div") else (centroid_sector_score(f)[0], 0) if kw.get("cen") else expansion_score(f, **kw)


def stats(v):
    v = np.array(v); return f"mean {v.mean():+.2f} sd {v.std():.2f}  >0.5: {100 * (v > 0.5).mean():3.0f}%  <0.3: {100 * (v < 0.3).mean():3.0f}%"


def run_synth():
    kinds = ["approach", "approach off-centre", "approach off-centre 2", "retreat", "retreat off-centre", "lateral@0.25", "lateral@0.5", "lateral@0.75", "diagonal", "static"]
    flows = {k: [flow_of(a, b) for a, b in zip(fr[:-1], fr[1:])] for k, fr in ((k, synth(k)) for k in kinds)}
    for name, kw in VARIANTS.items():
        print(f"\n== {name}")
        for k in kinds:
            sc = [SC(f, kw) for f in flows[k]]
            if kw.get("sectors"): print(f"  {k:22s} {stats([s[0] for s in sc])}   sectors>0.3 (mean of {kw['sectors']}): {np.mean([s[1] for s in sc]):.1f}")
            else: print(f"  {k:22s} {stats([s[0] for s in sc])}")


def read_gray(path, width=320):
    cap = cv2.VideoCapture(str(path)); fr = []
    while True:
        ok, im = cap.read()
        if not ok: break
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); fr.append(cv2.resize(g, (width, round(g.shape[0] * width / g.shape[1])), interpolation=cv2.INTER_AREA))
    return fr


def run_clips():
    R, P = "outputs/camera_real/raw/", "outputs/camera_real/raw_paper_phone/"
    sets = [("approach (webcam hand)", [R + "B_slow.mp4", R + "B_med.mp4", R + "B_fast.mp4"]), ("approach (phone paper)", [P + f"B_med_{i}.mp4" for i in (1, 2, 3)]),
            ("lateral (webcam hand)", [R + "H.mp4"]), ("lateral (phone)", [P + "H_clean_v2.mp4"]), ("static (webcam / phone)", [R + "C.mp4", P + "C.mp4"])]
    print("scores over MOVING frames (mean |flow| > 0.5 px/frame); in brackets: share of frames that are moving")
    for name, kw in VARIANTS.items():
        print(f"\n== {name}")
        for label, paths in sets:
            per = []
            for p in paths:
                fr = read_gray(p); fl = [flow_of(a, b) for a, b in zip(fr[:-1], fr[1:])]; mv = np.array([np.hypot(f[..., 0], f[..., 1]).mean() > 0.5 for f in fl])
                sc = np.array([SC(f, kw)[0] for f in fl])
                per.append((sc[mv].mean() if mv.any() else float("nan"), mv.mean(), (sc[mv] > 0.5).mean() if mv.any() else float("nan")))
            print(f"  {label:25s} " + " | ".join(f"{Path(p).stem}: {s:+.2f} [{m:.0%}] >0.5:{a:.0%}" for p, (s, m, a) in zip(paths, per)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--synth", action="store_true"); ap.add_argument("--clips", action="store_true"); a = ap.parse_args()
    if a.synth or not a.clips: run_synth()
    if a.clips or not a.synth: run_clips()
