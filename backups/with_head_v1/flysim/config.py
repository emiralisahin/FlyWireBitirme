"""Central configuration: paths and every tunable constant in one place."""
from pathlib import Path
from dataclasses import dataclass, field

import numpy as np

# Target colors the vision can find: name -> (sphere RGBA, indices of the "on" channels).
# Red/orange are deliberately absent: the fly's own body and legs are red/amber, so they would
# be mistaken for the target.
COLORS = {
    "yellow":  ((1.0, 1.0, 0.2, 1.0), (0, 1)),
    "green":   ((0.2, 1.0, 0.2, 1.0), (1,)),
    "blue":    ((0.2, 0.2, 1.0, 1.0), (2,)),
    "cyan":    ((0.2, 1.0, 1.0, 1.0), (1, 2)),
    "magenta": ((1.0, 0.2, 1.0, 1.0), (0, 2)),
}

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"


@dataclass(frozen=True)
class LIFParams:
    v_rest: float = -52.0
    v_reset: float = -52.0
    thr: float = -45.0
    tau: float = 20.0
    dt: float = 1.0
    w_syn: float = 0.10
    snapshot_steps: int = 200     # LIF steps used to estimate firing rates (sweep: +0.1 R2 vs 50)
    base_current: float = 2.0     # tonic input to all visual input neurons


@dataclass(frozen=True)
class RetinotopyParams:
    sigma: float = np.pi / 4      # angular width of the Gaussian bump
    gain: float = 12.0            # bump amplitude; sweep: R2 plateau at 12-30, ~0 below 3
    left_eye_center: tuple = (224232, 289964, 175560)
    right_eye_center: tuple = (819630, 287316, 134520)


@dataclass(frozen=True)
class ControlParams:
    update_every: int = 50        # physics steps between brain updates
    base_fwd: float = 0.75
    stop_dist: float = 0.7
    speed_per_meter: float = 0.15
    ema_turn: float = 0.15
    turn_max: float = 0.6
    turn_gain: float = 1.5        # multiplies the smoothed turn command
    side_slowdown: float = 0.85   # fraction of speed removed when the target is 90 deg to the side
    min_speed_frac: float = 0.15
    speed_floor: float = 0.30     # forward speed never drops below this (scaled by side factor)
    brake_start: float = 1.5      # distance (m) where the final-approach speed taper begins
    brake_min: float = 0.15       # taper factor at the stop distance (creep so it still crosses it)
    kd: float = 8.0               # PD: turn -= kd * smoothed bearing change per brain update (rad)
    kd_smooth: float = 0.5        # EMA on the bearing change
    kd_max: float = 0.3           # clip on the derivative term
    turn_radius: float = 3.4      # measured minimum turning radius (scripts/turn_radius.py)
    escape_enter: float = 0.0     # start driving straight when the target is inside the turning circle
    escape_exit: float = 0.3      # resume turning once this far outside it (hysteresis)


@dataclass(frozen=True)
class VisionParams:
    yellow_threshold: float = 60.0  # per-ommatidium mean yellowness that counts as "target"
    min_lit: int = 1                # ommatidia needed before an eye reports the target
    calib_dist: float = 3.0         # target distance used when building the bearing table
    dist_min: float = 1.0           # closest distance the apparent size can resolve (view saturates)
    min_area: int = 40              # yellow pixels (both eyes) needed for a distance estimate
    stop_dist: float = 1.1           # visual stop; apparent size saturates ~1.2, so true stop lands at 1.16-1.26 (see README)
    search_bearing_deg: float = 90.0  # before first sighting: spin left (slow forward, full turn)


@dataclass(frozen=True)
class HeadParams:
    """Neck yaw used to widen the seeking area. Each eye sees about -15..141 deg from the head's
    forward axis, so with the head turned by >~40 deg the two eyes together cover a full circle
    (the rear blind spot is gone) without spinning the whole body."""
    enabled: bool = True
    max_yaw_deg: float = 45.0     # head yaw limit (either side)
    gaze_ref_deg: float = 130.0   # after a sighting hold the head so the light stays this far off the
                                  # eye axis (head target = sign(b) * clip(|b| - ref, 0, max)). The
                                  # wide-angle eye sees a light best ~130-140 deg off-axis (~3000 px at
                                  # d=5) and barely head-on (~100 px); the tables are head-forward, so
                                  # the head returns to 0 once the light is within ref of the front.
    scan_step_deg: float = 15.0   # head target moves this far per brain update while searching
                                  # (the head lags ~2 updates, so faster sweeps never reach the limit)
    stiffness: float = 2000.0     # neck spring (default 10 is too soft to hold a commanded yaw)
    damping: float = 10.0


@dataclass(frozen=True)
class SimParams:
    cpg_freq: float = 24.0        # walking CPG frequency (Hz); controller default 12 (2.2x faster walking, stable)
    n_steps: int = 60000
    light_pos: tuple = (4.0, 3.0, 0.8)
    light_radius: float = 0.6
    light_color: str = "yellow"      # key of COLORS
    frame_every: int = 200


@dataclass(frozen=True)
class Config:
    lif: LIFParams = field(default_factory=LIFParams)
    retino: RetinotopyParams = field(default_factory=RetinotopyParams)
    control: ControlParams = field(default_factory=ControlParams)
    vision: VisionParams = field(default_factory=VisionParams)
    head: HeadParams = field(default_factory=HeadParams)
    sim: SimParams = field(default_factory=SimParams)
