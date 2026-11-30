"""Perception -> brain -> turn command. Two interchangeable policies.

Sign convention everywhere: turn < 0  => fly should turn LEFT (light on the left, bearing > 0);
                            turn > 0  => fly should turn RIGHT.
`control.Steering` maps that to leg amplitudes (left_amp lower => turns left).
"""
from dataclasses import dataclass

import numpy as np

from .brain import LIFBrain
from .config import Config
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
        rates = self.brain.snapshot(self.retino.current(rel)).cpu().numpy()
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
        self.hp = cfg.head
        self.last = np.deg2rad(cfg.vision.search_bearing_deg)
        self._heading = None
        self.last_dist = 10.0
        # Head search state. Before the first sighting the head sweeps left/right while the body
        # spins (as before): the head extends the visible range from ~141 to ~170 deg, so the body
        # only has to turn the last ~10 deg instead of ~40. (A light exactly behind, 180 deg, is
        # hidden by the fly's own body from any head yaw, so some body turn is always needed.)
        self.sighted = False
        self._scan_dir, self._scan_tgt = 1.0, 0.0

    def _scan_head(self, world: World):
        hp = self.hp
        lim = np.deg2rad(hp.max_yaw_deg)
        self._scan_tgt += self._scan_dir * np.deg2rad(hp.scan_step_deg)
        if abs(self._scan_tgt) >= lim:
            self._scan_tgt = float(np.clip(self._scan_tgt, -lim, lim))
            self._scan_dir *= -1
        world.set_head_yaw(self._scan_tgt)

    def _gaze_head(self, world: World):
        """Keep the remembered light ~gaze_ref off the eye axis while it is still behind us."""
        lim = np.deg2rad(self.hp.max_yaw_deg)
        ref = np.deg2rad(self.hp.gaze_ref_deg)
        world.set_head_yaw(float(np.sign(self.last) * np.clip(abs(self.last) - ref, 0.0, lim)))

    def decide(self, world: World) -> Decision:
        b_head, n_lit = self.eyes.bearing()                 # bearing in the HEAD frame
        seen = b_head is not None
        psi = world.head_yaw() if self.hp.enabled else 0.0
        b = None if not seen else float((b_head + psi + np.pi) % (2 * np.pi) - np.pi)   # body frame
        h = world.heading()
        if seen:
            self.sighted = True
            self.last = b
        elif self._heading is not None:
            # Path integration: out of sight, the remembered bearing rotates opposite to the
            # fly's own turning (uses the fly's heading, not the light position).
            dh = (h - self._heading + np.pi) % (2 * np.pi) - np.pi
            self.last = float((self.last - dh + np.pi) % (2 * np.pi) - np.pi)
        self._heading = h
        dv = self.eyes.distance(b_head)       # apparent-size table is indexed by head-frame bearing
        if dv is not None:
            self.last_dist = dv
        mode = "head-off"
        if self.hp.enabled:
            if seen or self.sighted:
                self._gaze_head(world)
                mode = "gaze"
            else:
                self._scan_head(world)      # body spin continues below (last = search bearing)
                mode = "scan"
        rates = self.brain.snapshot(self.retino.current(self.last)).cpu().numpy()
        turn = self.decoder.predict(rates)
        return Decision(turn, self.last, dist=self.last_dist, info=f"{mode} head={np.rad2deg(psi):+.0f} seen={seen} lit={n_lit} est={np.rad2deg(self.last):+.0f}deg d_est={self.last_dist:.2f} "
                        f"true={np.rad2deg(world.bearing_to_light()):+.0f}deg")
