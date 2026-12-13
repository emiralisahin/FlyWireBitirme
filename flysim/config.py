"""Central configuration: paths and every tunable constant in one place."""
import os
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
# Connectome: MaleCNS is the default since 13 Dec (PROJECT_STATE 16.37): data_malecns/ (MaleCNS v1.0, built by
# scripts/malecns_build_data.py from the 2.7 GB release), decoder_malecns.pkl (gain 30), outputs/malecns/.
# FLYSIM_DATA=flywire selects FlyWire (data/, research preset). Demos 1-5 pin FlyWire (16.13, 16.37).
MALECNS = os.environ.get("FLYSIM_DATA", "malecns") == "malecns"
DATA_DIR = ROOT / ("data_malecns" if MALECNS else "data")
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs" / "malecns" if MALECNS else ROOT / "outputs"
if MALECNS:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Research preset (ON by default since 11 Dec; FLYSIM_RESEARCH=0 restores the current-based model with
# its 30-step warm-up and R2 0.852 decoder; off by default under FLYSIM_DATA=malecns, whose decoder was
# trained current-based). The preset makes every LIFBrain() fully
# conductance-based (single tau, E_exc 0, E_inh -70 mV) with two-compartment DNp01 / DNa01 /
# DNa02 (soma_frac 0.3, g_c 1.0), and uses its own decoder file. Reichardt T4/T5 input is
# already on by default in flysim/looming_brain.py. PROJECT_STATE section 16.
RESEARCH = os.environ.get("FLYSIM_RESEARCH", "0" if MALECNS else "1") == "1"
RESEARCH_GAIN = 20.0   # best retinotopic gain for the preset (outputs/research_gain_scores.txt; R2 0.741 with warm-up 0)
MALECNS_GAIN = float(os.environ.get("FLYSIM_MALECNS_GAIN", "30"))    # env override is opt-in; MaleCNS gain sweep: R2 -0.19 / 0.36 / 0.73 / 0.75 / 0.64 / 0.79 at 6 / 12 / 20 / 30 / 50 / 80

# LIF steps discarded before rates are measured. Training and inference MUST use the same value.
# Research preset: 0 = onset-transient readout. A readout timing choice, not a tuned parameter:
# under conductance the bearing signal is in the first ~30 ms after each reset (the onset burst),
# which a 30-step warm-up discards (outputs/research_gain_scores.txt: R2 0.741 vs 0.400 at gain 20).
WARMUP_STEPS = 0 if RESEARCH else 30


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
    gain: float = MALECNS_GAIN if MALECNS else RESEARCH_GAIN if RESEARCH else 12.0   # bump amplitude; sweep: R2 plateau at 12-30, ~0 below 3
    left_eye_center: tuple = (224232, 289964, 175560)
    right_eye_center: tuple = (819630, 287316, 134520)
    # R7/R8 angle from column_assignment (hex p, q) instead of cell positions; MaleCNS photoreceptors
    # have no positions, only connectome-derived columns.
    use_columns: bool = MALECNS
    column_file: str = "column_assignment.csv.gz"   # MaleCNS opt-in: "column_assignment_r78.csv.gz" (R7/R8 from Janelia's table)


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
    sim: SimParams = field(default_factory=SimParams)
