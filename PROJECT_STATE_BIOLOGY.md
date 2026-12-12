# Project State: Biology of the Simulation

*As of 12 Dec 2026. Covers only the simulation (FlyGym / MuJoCo). Numbers, scripts and output files are in `PROJECT_STATE.md` §16 (items 1–36).*

## 1. Executive Summary

The connectome is real. The weight matrix W comes from FlyWire (adult female brain: 139,255 neurons, 3.73 million edges, at least 5 synapses each) or, opt-in, from MaleCNS (male brain + optic lobes + VNC). Each edge holds a signed synapse count; the sign comes from the predicted neurotransmitter.

**The point-neuron LIF model cannot carry the decision.** With every neuron as a leaky integrate-and-fire point neuron, visual signals reach the early visual neurons but never reach the descending neurons (DNs) as a usable decision signal. This held for both connectomes, for current-based and conductance-based synapses, for two-compartment decision neurons, and for more than twenty targeted fixes (section 5).

**Biological looming was achieved only with a graded rate model** that uses fruit-fly-brain's fitted parameters on MaleCNS. There, DNp01 (the giant fibre) becomes selective for looms on its own side without any injected current. That result has three conditions: it needs extra optic edges and removed feedback (a changed topology, in memory), it fails for looms straight ahead, and it is only fast enough after two hand-tuned scale factors on DNp01's inputs.

Biological phototaxis was not achieved in any model. The working simulation is a hybrid.

## 2. Biological vs. Hand-crafted Components

### 2.1 Biological

| component | source | what it does in the simulation |
|---|---|---|
| W matrix | FlyWire (default) or MaleCNS (`FLYSIM_DATA=malecns`) | wiring of every model; never changed on disk |
| Photoreceptors, lamina, medulla | W | in the spiking LIF: fire, but carry almost no motion signal |
| T4 / T5 (direction-selective cells) | W; graded model adds fruit-fly-brain's fitted parameters | spiking LIF: **not** direction selective without injected current (index 0.00). Graded model: direction selective (mean index +0.46 in the layered network, +0.67 on fruit-fly-brain's own graph) |
| LPLC2, LC4 (looming projection neurons) | W; graded model adds fitted parameters | spiking LIF: not loom-selective (loom/recede 0.7–1.1). Graded model: loom-selective (+0.84 to +0.99) |
| **Graded DNp01** (giant fibre) | MaleCNS W + graded model; its own inputs are not fitted | fires only for a loom on its own side (12/12 variants), 0 for recede, translation, grating, grey and light. **Side looms only**: a loom straight ahead stays below threshold until about 360 ms |
| AOTU019, DNa01, DNa02 (steering route) | W | do not track the light's side in any model (section 3) |
| All 1,305 DNs | W | their joint firing is what the phototaxis decoder reads |

### 2.2 Hand-crafted

| component | what it does |
|---|---|
| Camera / light bearing | simulation: FlyGym's rendered eyes → bearing via a calibration table. Live camera: brightest-region detector. The network gets a bearing, not raw images |
| Retinotopy (`flysim/retinotopy.py`) | turns the bearing into input current on R7/R8 cells at that angle (gain 20) |
| 72-column mapping | azimuth columns used by the radial front-end's edge drive |
| Ridge decoder (`flysim/decoder.py`) | linear map trained on 1,305 DN rates → turn command |
| Radial front-end (`flysim/looming.py`) | edge drive in 72 columns → 7 outward opponent Reichardt detectors → leaky average → calibrated threshold → escape trigger. No neuron of W is involved. (There is no Sobel filter: the edge drive is analytic in simulation and comes from per-ommatidium luminance in camera replay) |
| Python Reichardt correlator (`flysim/looming_brain.py`) | diagnostic only: injects a motion signal into T4/T5 as current |
| HC-SR04 sensor (`flysim/hcsr04.py`, hardware option) | distance → loom score → current into LPLC2/LC4 → DNp01 relays it. The sensor score makes the decision. Tested only on simulated sensor data |
| Graded DNp01 tuning | DNp01's inhibitory inputs × 0.15 and its LPLC2/LC4 inputs × 2, hand-tuned for latency (not fitted) |
| Freeze + Jump escape (`flysim/sim_hybrid.py`) | 100 ms freeze, then the body is given a 0.15 m/s velocity away from the threat for 100 ms. A physics shortcut, not a motor circuit |

### 2.3 Hybrid

**The hybrid trigger** (`trigger="graded_hybrid"`, opt-in): when the threat is within ±15° of the heading, the radial front-end decides; otherwise the graded DNp01 decides. In closed loop it gave 0/24 collisions and 0/8 false triggers, with DNp01 deciding 10 of 16 side looms and 4 of 8 centred looms. The threat's azimuth comes from the simulation's geometry, and the graded model is fed simulated luminance, not camera frames.

**Phototaxis** is hybrid as well: real photoreceptors and real wiring, read out by a trained decoder (section 3).

## 3. Phototaxis Flow (Final State)

**Biological path:** camera → bearing → retinotopy (R7/R8) → medulla → AOTU019 → DNa01/DNa02.

**The break:**
- **AOTU019 is inhibited and does not track the light's side**, in FlyWire or in MaleCNS.
  - FlyWire, old current-based model: its left − right difference follows the bearing only weakly (wrong sign at +20°), and steering with it reached the light from 3 of 8 headings.
  - FlyWire, default research preset: it fires more on the left at every bearing.
  - MaleCNS: 0 Hz, held down by LT52, LT51, LAL046 and others. Scaling those inhibitors down makes it fire, but its left − right is negative at every bearing, including with no light.
  - Graded MaleCNS model: 0 in all 30 conditions.
- **DNa01/DNa02 don't steer.** DNa01 is silent. DNa02 either fires on one side only, whatever the bearing, or shows a fixed bias.

**The hybrid bridge:** the ridge decoder reads all 1,305 DNs and gives the turn command: R² 0.741, sign correct 0.95, 8/8 start headings reach the light (default research preset). A decoder limited to the turning DNs reaches only R² 0.244 and fails in closed loop. The decoder is a statistical readout, not a model of a known circuit.

**Verdict:** phototaxis remains a hybrid. The biological input path fails to carry the light's side to a decision neuron, and the hand-crafted decoder makes the decision.

## 4. Looming Flow (Final State)

**Biological path:** scene → lamina columns → T4/T5 → LPLC2/LC4 → graded DNp01. In the graded model the scene is simulated luminance (grey background, dark disc), not camera frames; converting camera frames into its column input has not been built.

**The success:** in the graded model with fruit-fly-brain's fitted optic-lobe parameters, DNp01 is loom-selective for side looms with no injected current. Conditions:
- **Topology changed in memory:** 1.13 M weak (2–4 synapse) optic edges added and 423,406 central-brain feedback edges onto the optic lobe removed. On our W unchanged it fails.
- **Too slow as fitted:** first trigger at 500–525 ms in open loop, and 11/16 collisions in closed loop. Hand-tuned scales on DNp01's inputs (inhibition × 0.15, LPLC2/LC4 × 2) bring side looms to 190–250 ms and closed loop to 3/16 collisions with 0/8 false triggers.
- **Onset response:** a large dark disc (60° or more) appearing suddenly makes DNp01 fire briefly. With 600 ms of adaptation to the first frame, recede triggers nothing.
- **Narrow stimulus set:** tested only on dark discs on grey.

**The limit:** looms straight ahead fail. Each eye sees half the disc, so neither DNp01 is driven far enough. Before about 300 ms their summed membrane stays inside the range grey alone produces (−79 to −65, against −96 to −65 for grey), so no threshold separates a centred loom from the background in time. Cross-excitation between the two DNp01 and a sum readout were both tested; neither helped. This holds for this model with these scales; it was not shown to hold for every model.

**The hybrid bridge:** the radial front-end handles centred looms, the graded DNp01 handles side looms.

| trigger (closed loop, standard escape) | collisions | false triggers | first trigger (mean) | closest pass |
|---|---|---|---|---|
| graded DNp01, as fitted | 11/16 | — | 423 ms | — |
| graded DNp01, tuned | 3/16 | 0/8 | 273 ms | — |
| **hybrid trigger** | **0/24** | **0/8** | 212 ms (sides 220) | 0.16 |
| radial front-end (default) | 0/16 | — | 183 ms | 0.85 |

**Verdict:** looming is a hybrid: biological side looms plus hand-crafted centred looms. The radial front-end alone is still faster and passes the threat with a wider margin.

## 5. Final Verdict

"The project successfully proved that biological looming is possible with a graded rate model and real connectome weights. However, due to the split-eye limitation, the radial front-end remains the most robust engineering solution. Biological phototaxis is closed. The hybrid architecture is the final, honest state."

**Scope of that claim:**
- "Real connectome weights" means MaleCNS wiring with fruit-fly-brain's task-fitted parameters, plus their weak optic edges and with central-brain feedback removed. It does not mean raw synapse counts.
- The usable latency needs two hand-tuned scales on DNp01's inputs.
- It was shown in simulation, on simulated dark discs, in one deterministic model.

**What failed without injected current (spiking LIF, both connectomes):**

| what was tried | result |
|---|---|
| slow synapses Mi9 → T4, Tm9 → T5; transient or inverted retina drive | T4/T5 direction index ≤ 0.15; LPC1 silent |
| medulla inhibition (L1 → Mi1, CT1 → T5) scaled to 0.01–0.0001 | T5 fires but untuned; DNp01 not selective |
| flyvis trained weights on the spiking optic lobe | T4 untuned, T5 silent; LPLC2/LC4/LPC1 silent |
| flyvis as a graded optic lobe, bridged by spikes into the LIF | spiking LPLC2 and DNp01 prefer recede over loom |
| fruit-fly-brain fitted parameters on the spiking LIF | direction index ≤ 0.22; LPLC2 prefers recede |
| conductance synapses, two-compartment DNs, DNp01 threshold / resistance / resting potential | DNp01 and DNa not selective |
| MaleCNS VNC attached (Option A), whole pipeline on MaleCNS (Option B) | DNp01 and DNa not selective |
| AOTU019 disinhibition (MaleCNS) | fires, but doesn't track the light's side |
| whole-network sweep of 139,255 neurons; l-LNv, C3, LPC1 | no replicable looming cell type |

Every looming result in the spiking LIF involved injected current, into T4/T5 or into LC4/LPLC2. Those results show that the network can relay a signal it is given, not that it computes one.

**What this does not show:** that the real fly's circuit is wrong. Uniform weights per synapse, point neurons, no synaptic delays, no neuromodulation and no VNC dynamics are known simplifications. A multicompartment model from EM morphology, or a central-brain model trained on the task, was not attempted.

**Final architecture:**
- **Phototaxis:** spiking FlyWire LIF + ridge decoder (R² 0.741, 8/8 headings).
- **Looming:** the radial front-end is the default. The hybrid trigger (graded DNp01 for side looms, radial front-end for centred looms) is opt-in, for scientific demonstration. HC-SR04 is the hardware option.
