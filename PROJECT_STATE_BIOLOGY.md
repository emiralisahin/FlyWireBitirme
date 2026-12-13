# Project State: Biology of the Simulation

*As of 13 Dec 2026. A one-page summary of the simulation (FlyGym / MuJoCo). Every number here is in `PROJECT_STATE.md` §16 (items 1–44), with its script and output file.*

## 1. Executive Summary

The fly runs on two brains built from the same real wiring diagram, MaleCNS (male brain, optic lobes and VNC: 164,789 neurons). Phototaxis uses a spiking LIF model of that wiring, but the turn is read out by a trained ridge decoder, not by a known steering circuit (item 37). Looming uses a graded rate model with fitted optic-lobe parameters, where the giant fibre DNp01 becomes selective for side looms on its own (item 25), with hand-tuned scales on its inputs (item 39). Looms straight ahead are left to a hand-crafted radial front-end, so the working simulation is a hybrid.

## 2. Biological vs. Hand-crafted Components

### 2.1 Biological

| component | source | what it does in the simulation |
|---|---|---|
| W matrix | MaleCNS (default since item 37) or FlyWire (`FLYSIM_DATA=flywire`, 139,255 neurons) | wiring of every model; never changed on disk |
| T4 / T5, LPLC2, LC4 | W + fruit-fly-brain's fitted parameters (graded model) | graded model: direction-selective (T4/T5) and loom-selective (LPLC2/LC4). Spiking LIF: neither (item 25) |
| **Graded DNp01** (giant fibre) | MaleCNS W + graded model; its own inputs are not fitted | fires for a loom on its own side; 0 for recede, translation, grating, grey and light. Side looms only: a centred loom stays below threshold until about 360 ms |
| VNC (in W) | MaleCNS W | no decision role. It keeps DNp01 quiet at rest through indirect paths and does not carry loom information (items 41–44) |
| AOTU019, DNa01, DNa02 (steering route) | W | do not track the light's side in any model |
| Descending neurons | W | their joint firing is what the phototaxis decoder reads |

### 2.2 Hand-crafted

| component | what it does |
|---|---|
| Light bearing | simulation: FlyGym's rendered eyes → bearing via a calibration table; live camera: brightest-region detector. The network gets a bearing, not raw images |
| Retinotopy (`flysim/retinotopy.py`) | turns the bearing into input current on R7/R8 cells at that angle |
| Ridge decoder (`flysim/decoder.py`) | linear map from the descending-neuron rates to a turn command |
| Radial front-end (`flysim/looming_radial.py`) | outward opponent motion detectors on 72 azimuth columns → threshold → escape trigger. No neuron of W is involved |
| Graded DNp01 tuning | DNp01's inhibitory inputs × 0.15 and its LPLC2/LC4 inputs × 8, hand-tuned (item 39), in memory |
| Graded model topology | 1.13 M weak optic edges added and central-brain feedback onto the optic lobe removed, in memory (item 25) |
| Freeze + Jump escape (`flysim/sim_hybrid.py`) | 100 ms freeze, then the body is pushed away at 150 mm/s, 15° up, for 100 ms. A physics shortcut, not a motor circuit (item 40) |

### 2.3 Hybrid

- **Looming trigger** (`graded_hybrid`): inside ±15° of the heading the radial front-end decides, outside it the graded DNp01 decides. The threat's azimuth comes from the simulation's geometry, and the graded model sees simulated luminance, not camera frames.
- **Phototaxis:** real photoreceptors and real wiring, read out by the trained decoder.

## 3. Final Defaults

| part | default | numbers |
|---|---|---|
| Connectome | MaleCNS (`FLYSIM_DATA=flywire` for FlyWire; Demos 1–5 stay on FlyWire) | item 37 |
| Phototaxis | MaleCNS spiking LIF + ridge decoder (gain 30) | R² 0.751, sign correct 0.90, 8/8 start headings reach the light (item 37) |
| Looming | `graded_hybrid`, LPLC2/LC4 × 8, band ±15° | 3 runs: min side clearance 0.50 / 0.33 / 0.20, DNp01 decides 11 / 11 / 9 of 16 side looms, 0/72 collisions; 0/8 false triggers while walking, none on the receding / static / sideways disc set (item 39) |
| Escape | Freeze + Jump | item 40 |

The 0.35 clearance bar set for lc × 8 was not met. It was kept because the previous lc × 2 setting was worse on every measure: 3/72 collisions and negative clearance (item 39). The pure radial front-end alone gives more clearance (0.94 on side looms, item 39) but uses no connectome neuron.

## 4. What the Connectome Decides vs. What Python Decides

- **Connectome:** whether a side loom triggers an escape, and when. The graded DNp01 crosses its threshold on its own, from luminance passed through the fitted optic lobe.
- **Python:**
  - Whether the threat is inside ±15°, and so who decides (geometry, not vision).
  - Centred looms (radial front-end).
  - The turn toward the light (ridge decoder on DN rates).
  - The light's bearing (calibration table or camera detector).
  - The escape movement itself (Freeze + Jump).
- **Neither:** steering through AOTU019 / DNa01 / DNa02, and any role for the VNC.

## 5. Open Issues

- **Jump tilt (item 40):** the jump tilts the fly 41–46° in 2–3 of 24 trials and flipped it once (178°). This also happens with the pure radial trigger, so it comes from the jump, not from DNp01. The untested fixes are a lower speed, a steeper angle or a shorter dash.
- **Real camera not integrated:** the graded looming model is fed simulated luminance. Turning camera frames into its column input has not been built. Live-camera phototaxis exists (Demo 5) but runs on FlyWire and is open loop.

## 6. File Map

- `flysim/`: models and simulation: `graded_brain.py` and `dual_brain.py` (graded looming), `brain.py`, `retinotopy.py` and `decoder.py` (phototaxis), `looming_radial.py` (radial front-end), `sim_hybrid.py` (closed loop, triggers, escape), `config.py` (defaults and switches).
- `scripts/`: tests and sweeps, for example `clearance_sweep.py`, `test_graded_fp.py`, `vnc_readout*.py` and `vnc_gate.py`.
- `outputs/`: every result file, for example `clearance/`, `vnc_readout/`, `vnc_readout_rep/`, `vnc_gate/` and `malecns/`.
- `PROJECT_STATE.md` (English) / `PROJECT_STATE_tr.md` (Turkish): the full record, items 1–44 in §16.
