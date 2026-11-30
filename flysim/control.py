"""Turn smoothing and leg-amplitude mapping for the HybridTurningController."""
import numpy as np

from .config import ControlParams


class Steering:
    def __init__(self, p: ControlParams = ControlParams()):
        self.p = p
        self.turn_ema = 0.0
        self.left_amp = self.right_amp = p.base_fwd
        self.stopped = False
        self.prev_bearing = None
        self.dbearing = 0.0
        self.escaping = False

    def update(self, turn: float, dist: float, bearing: float = 0.0):
        """Returns (left_amp, right_amp). Lower left_amp => fly turns left."""
        p = self.p
        # D term: if the bearing is already closing (changing toward 0), back off the P turn.
        if self.prev_bearing is not None:
            d = (bearing - self.prev_bearing + np.pi) % (2 * np.pi) - np.pi
            self.dbearing = p.kd_smooth * d + (1 - p.kd_smooth) * self.dbearing
        self.prev_bearing = bearing
        turn = turn - float(np.clip(p.kd * self.dbearing, -p.kd_max, p.kd_max))
        self.turn_ema = float(np.clip((1 - p.ema_turn) * self.turn_ema + p.ema_turn * turn,
                                      -p.turn_max, p.turn_max))
        # The walker cannot pivot (min turning radius R). If the target lies inside the turning
        # circle on its side, no arc reaches it: drive straight until it is outside, then turn in.
        x, y = dist * np.cos(bearing), dist * np.sin(bearing)
        reach = np.hypot(x, y - np.sign(y) * p.turn_radius) - (p.turn_radius - p.stop_dist)
        if self.escaping:
            self.escaping = reach < p.escape_exit
        else:
            self.escaping = reach < p.escape_enter
        if self.escaping and dist >= p.stop_dist:
            self.turn_ema *= 0.5
            self.left_amp = self.right_amp = p.base_fwd
            return self.left_amp, self.right_amp
        if dist < p.stop_dist:
            self.stopped = True
            self.left_amp = self.right_amp = 0.0
        else:
            # Slow down when the target is off to the side so the fly pivots instead of orbiting.
            side = np.clip(1 - p.side_slowdown * abs(bearing) / (np.pi / 2), p.min_speed_frac, 1.0)
            speed = max(min(p.base_fwd, dist * p.speed_per_meter), p.speed_floor) * side
            # Braking curve: linear taper from 1 at brake_start down to brake_min at stop_dist,
            # applied to the whole speed (incl. the floor) so the walker is slow when it stops.
            f = np.clip((dist - p.stop_dist) / max(p.brake_start - p.stop_dist, 1e-6), 0.0, 1.0)
            speed *= p.brake_min + (1.0 - p.brake_min) * f
            t = self.turn_ema * p.turn_gain
            self.left_amp = float(np.clip(speed + t, 0.0, 1.0))
            self.right_amp = float(np.clip(speed - t, 0.0, 1.0))
        return self.left_amp, self.right_amp
