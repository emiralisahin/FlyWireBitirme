"""Perception -> brain -> turn command. Two interchangeable policies.

Sign convention everywhere: turn < 0  => fly should turn LEFT (light on the left, bearing > 0);
                            turn > 0  => fly should turn RIGHT.
`control.Steering` maps that to leg amplitudes (left_amp lower => turns left).
"""
from dataclasses import dataclass

import numpy as np

from .brain import LIFBrain
from .config import Config, WARMUP_STEPS
from .decoder import TurnDecoder
from .retinotopy import Retinotopy
from .vision import Eyes
from .world import World


@dataclass
class Decision:
    turn: float                 # raw turn in [-1, 1]
    bearing: float = 0.0        # (estimated) light bearing, rad; used to slow down when off-axis
    info: str = ""
    dist: float | None = None   # distance estimate; None => caller uses the simulator's


class GeometricPolicy:
    """Oracle bearing -> retinotopic bump on R7/R8 -> LIF -> ridge decoder. No rendering needed."""
    needs_vision = False

    def __init__(self, brain: LIFBrain, retino: Retinotopy, decoder: TurnDecoder):
        self.brain, self.retino, self.decoder = brain, retino, decoder

    def decide(self, world: World) -> Decision:
        rel = world.bearing_to_light()
        rates = self.brain.snapshot(self.retino.current(rel), warmup=WARMUP_STEPS).cpu().numpy()
        turn = float(np.clip(self.decoder.predict(rates), -1.0, 1.0))
        return Decision(turn, rel, f"bearing={np.rad2deg(rel):+.0f}deg")


class VisionPolicy:
    """Eyes -> estimated bearing -> retinotopic bump on R7/R8 -> LIF -> ridge decoder -> turn.

    Identical to GeometricPolicy except the bearing comes from rendered eye images instead of
    the simulator's ground truth. If the target is out of sight the last seen bearing is carried forward by
    integrating the fly's own heading change; before the first
    sighting the fly searches toward `search_bearing_deg`.
    """
    needs_vision = True

    def __init__(self, brain: LIFBrain, retino: Retinotopy, eyes: Eyes,
                 decoder: TurnDecoder, cfg: Config):
        self.brain, self.retino, self.eyes, self.decoder = brain, retino, eyes, decoder
        self.last = np.deg2rad(cfg.vision.search_bearing_deg)
        self._heading = None
        self.last_dist = 10.0

    def decide(self, world: World) -> Decision:
        b, n_lit = self.eyes.bearing()
        seen = b is not None
        h = world.heading()
        if seen:
            self.last = b
        elif self._heading is not None:
            # Path integration: out of sight, the remembered bearing rotates opposite to the
            # fly's own turning (uses the fly's heading, not the light position).
            dh = (h - self._heading + np.pi) % (2 * np.pi) - np.pi
            self.last = float((self.last - dh + np.pi) % (2 * np.pi) - np.pi)
        self._heading = h
        dv = self.eyes.distance(b)
        if dv is not None:
            self.last_dist = dv
        rates = self.brain.snapshot(self.retino.current(self.last), warmup=WARMUP_STEPS).cpu().numpy()
        turn = self.decoder.predict(rates)
        return Decision(turn, self.last, dist=self.last_dist, info=f"seen={seen} lit={n_lit} est={np.rad2deg(self.last):+.0f}deg d_est={self.last_dist:.2f} "
                        f"true={np.rad2deg(world.bearing_to_light()):+.0f}deg")
