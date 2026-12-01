"""Synthetic comparison centroid vs FOE sector centre, incl. elongated (capsule / arm-like) objects.
    venv_flygym/Scripts/python.exe scripts/test_foe.py"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from expansion import centroid_sector_score, flow_of, foe_sector_score
from test_expansion import synth

W, H, N = 320, 240, 30


def capsule(kind, seed=0):
    """Textured capsule (long, thin; length 220 x width 44 px) that scales about a pivot (the 'FOE') or translates. kinds: foe_centre / foe_tip / foe_base (scale about the capsule centre / tip / far end),
    retreat_tip, lateral, lateral_vertical, diagonal. Axis horizontal or tilted 30 deg ('tilt')."""
    rng = np.random.default_rng(seed); blur = lambda a, k: cv2.GaussianBlur(a, (0, 0), k)
    bg = (0.5 + 0.12 * blur(rng.standard_normal((H, W)).astype(np.float32), 2.0) / 0.1).clip(0, 1); tex = (0.5 + 0.5 * blur(rng.standard_normal((H, W)).astype(np.float32), 2.0) / 0.1).clip(0.05, 0.95)
    ang = np.deg2rad(30 if "tilt" in kind else 0); c0 = np.array([W * 0.5, H * 0.5]); L, Wd = 110.0, 22.0
    yy, xx = np.mgrid[0:H, 0:W]; ax = (xx - c0[0]) * np.cos(ang) + (yy - c0[1]) * np.sin(ang); ay = -(xx - c0[0]) * np.sin(ang) + (yy - c0[1]) * np.cos(ang)
    d = np.clip(np.abs(ax) - (L - Wd), 0, None); mask = ((d ** 2 + ay ** 2) <= Wd ** 2).astype(np.float32); lay = tex * mask
    tip = c0 + L * np.array([np.cos(ang), np.sin(ang)]); base = c0 - L * np.array([np.cos(ang), np.sin(ang)]); out = []
    for i in range(N):
        u = i / (N - 1); s, tx, ty, piv = 1.0, 0.0, 0.0, c0
        if kind.startswith("foe_centre"): s, piv = 1 + 0.5 * u, c0
        elif kind.startswith("foe_tip"): s, piv = 1 + 0.5 * u, tip
        elif kind.startswith("foe_base"): s, piv = 1 + 0.5 * u, base
        elif kind.startswith("retreat_tip"): s, piv = 1.5 - 0.5 * u, tip
        elif kind.startswith("lateral_vertical"): ty = -60 + 120 * u
        elif kind.startswith("lateral"): tx = -60 + 120 * u
        elif kind.startswith("diagonal"): tx, ty = -50 + 100 * u, -40 + 80 * u
        M = np.array([[s, 0, piv[0] * (1 - s) + tx], [0, s, piv[1] * (1 - s) + ty]], np.float32)
        l2 = cv2.warpAffine(lay, M, (W, H)); m2 = cv2.warpAffine(mask, M, (W, H)); out.append(((bg * (1 - m2) + l2) * 255).clip(0, 255).astype(np.uint8))
    return out


def stat(v):
    v = np.array(v); return f"mean {v.mean():+.2f} sd {v.std():.2f} >0.35 {100 * (v > 0.35).mean():3.0f}%"


if __name__ == "__main__":
    cases = [("disc approach centred", lambda: synth("approach")), ("disc approach off-centre", lambda: synth("approach off-centre")), ("disc approach off-centre 2", lambda: synth("approach off-centre 2")),
             ("disc retreat off-centre", lambda: synth("retreat off-centre")), ("disc lateral y=.25", lambda: synth("lateral@0.25")), ("disc lateral y=.5", lambda: synth("lateral@0.5")),
             ("disc diagonal", lambda: synth("diagonal")), ("disc static", lambda: synth("static"))]
    for tilt in ("", "_tilt"):
        cases += [(f"capsule approach, FOE centre{tilt}", lambda t=tilt: capsule("foe_centre" + t)), (f"capsule approach, FOE at tip{tilt}", lambda t=tilt: capsule("foe_tip" + t)),
                  (f"capsule approach, FOE at base{tilt}", lambda t=tilt: capsule("foe_base" + t)), (f"capsule retreat, FOE at tip{tilt}", lambda t=tilt: capsule("retreat_tip" + t)),
                  (f"capsule lateral{tilt}", lambda t=tilt: capsule("lateral" + t)), (f"capsule lateral vertical{tilt}", lambda t=tilt: capsule("lateral_vertical" + t)), (f"capsule diagonal{tilt}", lambda t=tilt: capsule("diagonal" + t))]
    print(f"{'case':36s} | centroid (cut 0.5)                    | FOE (cut 0.5)                         | FOE used")
    for name, mk in cases:
        fr = mk(); fl = [flow_of(a, b) for a, b in zip(fr[:-1], fr[1:])]; c = [centroid_sector_score(f, 0.5)[0] for f in fl]; r = [foe_sector_score(f, 0.5) for f in fl]
        print(f"{name:36s} | {stat(c):37s} | {stat([x[0] for x in r]):37s} | {np.mean([x[3] == 'foe' for x in r]):4.0%}")
