"""HC-SR04 ultrasonic distance -> looming score (hybrid looming input; no camera).

read_hcsr04() returns one distance in cm: from a simulated sequence when given one, otherwise from a real
sensor through gpiozero (Raspberry Pi; trigger/echo pins as arguments). The HC-SR04 range is 2-400 cm and
it can be read at about 20 Hz (one ping per 50 ms), so simulated sequences are sampled at RATE_HZ.
loom_score(t) = max(0, (d(t-1) - d(t)) / d(t-1)), smoothed with an EMA (alpha 0.2).
The score is the relative approach per sample (about dt / time-to-contact), so it carries no
information about the object's direction: one beam, one number.
"""
import numpy as np

RATE_HZ = 20.0
D_MIN, D_MAX = 2.0, 400.0
_sensor = None


def read_hcsr04(seq=None, i=None, trigger=23, echo=24):
    """Distance in cm. Simulation: seq[i] (clipped to the sensor range). Real: gpiozero DistanceSensor."""
    global _sensor
    if seq is not None:
        return float(np.clip(seq[i], D_MIN, D_MAX))
    if _sensor is None:
        from gpiozero import DistanceSensor          # only on the robot
        _sensor = DistanceSensor(echo=echo, trigger=trigger, max_distance=D_MAX / 100)
    return float(_sensor.distance * 100)


def simulate(kind, duration_s=1.0, d0=200.0, d1=20.0, hold_s=0.5, noise_cm=0.0, seed=0, rate=RATE_HZ):
    """Distance sequence (cm) at `rate` Hz: `hold_s` still at the start distance, then `duration_s` of
    constant-speed motion. kind: 'loom' d0 -> d1, 'recede' d1 -> d0, 'constant' (d0 + d1) / 2 throughout,
    'empty' max range (no object). Optional Gaussian noise (HC-SR04 is accurate to about 0.3-1 cm)."""
    n0, n1 = int(hold_s * rate), int(duration_s * rate)
    move = np.linspace(0, 1, n1)
    if kind == "loom":
        d = np.r_[np.full(n0, d0), d0 + (d1 - d0) * move]
    elif kind == "recede":
        d = np.r_[np.full(n0, d1), d1 + (d0 - d1) * move]
    elif kind == "constant":
        d = np.full(n0 + n1, (d0 + d1) / 2)
    elif kind == "empty":
        d = np.full(n0 + n1, D_MAX)
    else:
        raise ValueError(kind)
    d = d + np.random.default_rng(seed).normal(0, noise_cm, len(d)) if noise_cm else d
    return np.clip(d, D_MIN, D_MAX)


class LoomScore:
    """Streaming loom_score with EMA smoothing."""

    def __init__(self, alpha=0.2):
        self.alpha, self.prev, self.ema = alpha, None, 0.0

    def update(self, d):
        raw = 0.0 if self.prev is None else max(0.0, (self.prev - d) / self.prev)
        self.prev = d
        self.ema += self.alpha * (raw - self.ema)
        return raw, self.ema


def scores(seq, alpha=0.2):
    s = LoomScore(alpha)
    return np.array([s.update(d) for d in seq])     # (n, 2): raw, smoothed


if __name__ == "__main__":   # self-check: loom gives positive scores, recede and constant give 0
    for k in ("loom", "recede", "constant", "empty"):
        sc = scores(simulate(k))
        print(f"{k:9s} max raw {sc[:, 0].max():.3f}, max smoothed {sc[:, 1].max():.3f}")
        assert (sc[:, 1].max() > 0.05) == (k == "loom")
