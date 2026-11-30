"""Looming reflex front-end (hybrid architecture: the brain does phototaxis, this module does looming).

Pipeline: edge-drive columns (72 azimuth bins) -> bank of outward-oriented opponent Reichardt
detectors (7 centres) -> M_L + M_R of the best centre -> leaky average -> threshold -> freeze.

Notes (see README, "Limitations and scientific finding"):
  * The detector is NOT told where the object is; the bank takes the best-matching centre.
  * Timing constants are in milliseconds and tuned for a 5 ms update period; `dt_ms` rescales the delay
    (>= 1 step) and the leaky average, but detector tuning (column offset vs. edge speed) is timing dependent.
  * The threshold depends on the noise floor and must be calibrated per condition (calibrate_threshold).
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

NC = 72                                                   # azimuth columns (5 deg each)
TH = -np.pi + (np.arange(NC) + 0.5) * 2 * np.pi / NC      # column centres, rad; + = left
CENTERS = np.deg2rad(np.arange(-90, 91, 30))              # expansion-detector bank
FOV = {"L": (np.deg2rad(-15), np.deg2rad(141)), "R": (np.deg2rad(-141), np.deg2rad(15))}
MASK = {k: (TH >= a) & (TH <= b) for k, (a, b) in FOV.items()}
RING_W = 0.25                                             # width (rad) of the analytic edge ring


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


def ring_columns(rho, ang):
    """Analytic edge drive of a disc with angular half-width `rho` centred on azimuth `ang` (rad)."""
    s = wrap(TH - ang)
    return np.exp(-0.5 * ((np.abs(s) - rho) / RING_W) ** 2)


def observe(rho, ang, t, rng, sigma=0.0, flicker=0.0, flicker_hz=5.0):
    """One (optionally noisy, flickering) column sample; rho=None -> no object."""
    e = ring_columns(rho, ang) if rho is not None else np.zeros(NC)
    if flicker:
        e = e + flicker * np.sin(2 * np.pi * flicker_hz * t)
    if sigma:
        e = e + sigma * rng.standard_normal(NC)
    return e


def _oriented(e_now, e_del, center):
    """Canonical opponent Reichardt, oriented outward from `center`; exactly 0 for any static pattern."""
    k = np.arange(NC)
    o = np.sign(wrap(TH - center)).astype(int)
    i = (k - o) % NC                                       # neighbour one column towards the centre
    return (e_del[i] * e_now - e_del * e_now[i]) * (o != 0)


# normalisation: full-field response to slow expansion (0.0055 rad/ms) at mid size = 1
MREF = float(np.sum(_oriented(ring_columns(0.65, 0.0), ring_columns(0.65 - 0.0055 * 10, 0.0), 0.0)))


def bank_motion(e_now, e_del):
    """Best (over the bank) outward-expansion response; returns (M_L, M_R) of the winning centre."""
    best = (-1.0, 0.0, 0.0)
    for c in CENTERS:
        v = _oriented(e_now, e_del, c)
        mL = max(float(np.sum(v * MASK["L"])), 0.0) / MREF
        mR = max(float(np.sum(v * MASK["R"])), 0.0) / MREF
        if mL + mR > best[0]:
            best = (mL + mR, mL, mR)
    return best[1], best[2]


class LoomingFrontEnd:
    def __init__(self, dt_ms=5.0, delay_ms=10.0, tau_ms=50.0):
        self.delay_steps = max(1, int(round(delay_ms / dt_ms)))
        self.alpha = 1.0 - float(np.exp(-dt_ms / tau_ms))
        self.reset()

    def reset(self):
        self.hist = deque(maxlen=self.delay_steps + 1)
        self.avg = 0.0

    def update(self, e):
        """e: NC-vector edge drive. Returns dict(mL, mR, m, avg)."""
        self.hist.append(np.asarray(e, dtype=float))
        d = self.hist[0] if len(self.hist) > self.delay_steps else None
        mL, mR = bank_motion(self.hist[-1], d) if d is not None else (0.0, 0.0)
        m = mL + mR
        self.avg += self.alpha * (m - self.avg)
        return dict(mL=mL, mR=mR, m=m, avg=self.avg)


class FreezeTrigger:
    """Freeze while the averaged signal exceeds `theta`; release below release*theta for `quiet` s (after >= `min_hold` s)."""
    def __init__(self, theta, release=0.7, min_hold=0.100, quiet=0.050):
        self.theta, self.rel, self.min_hold, self.quiet = theta, release * theta, min_hold, quiet
        self.frozen, self.t_on, self.quiet_since = False, None, None

    def update(self, t, avg):
        if not self.frozen:
            if avg > self.theta:
                self.frozen, self.t_on, self.quiet_since = True, t, None
        elif avg < self.rel:
            self.quiet_since = t if self.quiet_since is None else self.quiet_since
            if t - self.t_on >= self.min_hold and t - self.quiet_since >= self.quiet:
                self.frozen = False
        else:
            self.quiet_since = None
        return self.frozen


def calibrate_threshold(baseline_avg, margin=1.3):
    """Threshold from a baseline (no-looming) trace of the averaged signal: margin x its maximum."""
    return margin * float(np.max(baseline_avg))


@dataclass(frozen=True)
class ThreatDisc:
    """Virtual expanding disc in the arena (not a physical body): centre (x, y) mm, radius r0 -> r1 over t_grow s, gone after t_end s."""
    center: tuple = (5.5, 1.5)
    r0: float = 0.3
    r1: float = 3.6
    t_grow: float = 0.5
    t_end: float = 0.55

    def geometry(self, t, pos, heading):
        """-> ((rho, bearing), clearance) or (None, None) once gone. clearance = distance to centre - radius (mm)."""
        if t > self.t_end:
            return None, None
        R = self.r0 + (self.r1 - self.r0) * min(t / self.t_grow, 1.0)
        v = np.asarray(self.center, dtype=float) - np.asarray(pos[:2], dtype=float)
        dc = float(np.hypot(*v))
        return (float(np.arcsin(min(R / dc, 0.999))), float(wrap(np.arctan2(v[1], v[0]) - heading))), dc - R
