# flysim: a fly connectome brain (MaleCNS default, FlyWire opt-in) for a FlyGym fly

**Status as of 13 Dec 2026**
- Default connectome: MaleCNS.
- Phototaxis: MaleCNS spiking LIF + ridge decoder, R² 0.751, 8/8.
- Looming: graded_hybrid default (lc ×8, band 15), radial front-end for centre looms.
- VNC: present in W, keeps DNp01 quiet at rest, does not carry looming (§41-§44).
- FlyWire: opt-in (`FLYSIM_DATA=flywire`).

## Project overview (current, 13 Dec)

flysim connects a model of a real fly wiring diagram to a FlyGym/MuJoCo walking fly that steers toward a light (**phototaxis**) and escapes looming objects.
- **Connectome:** MaleCNS (male brain, optic lobes and VNC) is the default since 13 Dec; FlyWire is opt-in with `FLYSIM_DATA=flywire` (`PROJECT_STATE.md` §16.37).
- **Phototaxis:** a spiking LIF model of MaleCNS, read out by a ridge decoder trained on the descending-neuron rates (gain 30). R² 0.751, sign correct 0.90, 8/8 start headings reach the light (§16.37). The decoder, not a known steering circuit, makes the turn.
- **Looming:** `graded_hybrid` (`flysim/sim_hybrid.py`). A graded rate model of MaleCNS with fitted optic-lobe parameters drives the giant fibre DNp01, whose LPLC2/LC4 inputs are scaled ×8 and inhibitory inputs ×0.15 in memory. Outside ±15° of the heading DNp01 decides; inside ±15° the hand-crafted radial front-end decides, because DNp01 misses centred looms (§16.39).
- **Escape:** Freeze (100 ms) + Jump (100 ms dash), a physics shortcut.
- **What is biological and what is hand-crafted:** `PROJECT_STATE_BIOLOGY.md` (one page). The full record is `PROJECT_STATE.md` §16, items 1-44.
- Demos 1-5 stay on FlyWire, as recorded; sections 2-8 below describe that FlyWire-era system.

- Status summary and session-resume notes: `PROJECT_STATE.md` (English) and `PROJECT_STATE_tr.md` (Turkish).
- Advisor demo package (five demos and a short guide): `outputs/demo_for_advisor/`.
- Every number below is in `outputs/` (the file is named under each table) or in `PROJECT_STATE.md`; numbers that were first only console output were saved as `.txt` files next to their scripts.
- `docs/README_latest_experiments_before_restore.md` is an older, longer experiment log (631 lines, with a duplicated body); it is kept for the detail it holds.

### Earlier overview (historical, up to 11 Dec; FlyWire default)

flysim connects a leaky-integrate-and-fire (LIF) model of the FlyWire connectome (139,255 neurons) to a FlyGym/MuJoCo walking fly.
The brain steers the fly toward a light (**phototaxis**).
Looming (an object expanding toward the fly) is handled by an explicit front-end, because the connectome itself only passes the looming signal through with a delay and cannot separate it from noise (section 4.1).
The front-end uses **radial opponency**, so that sideways motion is not mistaken for approach, and a **hybrid trigger** that detects on a cumulative channel and releases on a rate channel.
In the simulator the fly avoids every collision of a verified looming test (0/10, against 9/10 without the reflex), at the cost of a 217 ms detection latency.
On real phone footage the front-end separates an approach from sideways motion by about 5.8x; this is preliminary support (one phone, one session, three takes), not a full validation.
There is no real robot yet.
Phototaxis also runs on a live camera (10 Dec): a brightest-region light detector gives the bearing, the connectome gives the turn when its output is decided, and a bearing rule takes over otherwise; in the Demo 5 recording the turn has the right sign on every frame and the connectome decides 62.6% of them.

**Default looming response: Freeze (100 ms startle) followed by Jump (100 ms dash away), then normal arbitration.** `run_hybrid` uses `escape="jump"` unless told otherwise (`flysim/sim_hybrid.py`); the freeze-only behaviour is available via `escape="freeze"` (or `None`) for comparison, but is not the default. The freeze-only numbers quoted below (hybrid B 0/10, +0.61, 217 ms) are the comparison group; the default Freeze + Jump gives 0/10 with mean clearance +1.63 (the jump is a physics shortcut in FlyGym, see the escape-reflex section).

## 1. Status

| part | status | evidence |
|---|---|---|
| Phototaxis (MaleCNS LIF + ridge decoder) | done, MaleCNS default | R² 0.751, sign correct 0.90, 8/8 headings (`PROJECT_STATE.md` §16.37); FlyWire R² 0.741, 8/8, opt-in |
| Looming (`graded_hybrid`) | graded_hybrid default, lc ×8 band 15, §39 | 3 runs: 0/72 collisions, min side clearance 0.50 / 0.33 / 0.20, DNp01 decides 9-11 of 16 side looms (§16.39) |
| VNC | in W, no decision role, §41-§44 | no loom information beyond DNp01; removing it makes DNp01 fire at rest (§16.41-16.44) |
| Jump tilt | open, §40 | 41-46° in 2-3 of 24 trials, one flip to 178° (§16.40) |
| Real camera into the graded looming model | not started | the graded model sees simulated luminance only |
| Radial opponency | done | synthetic: expansion/translation 4.88 (legacy 1.66); real phone clips: supported, preliminary |
| Live webcam looming reflex (`scripts/realtime_webcam.py`, synthetic disc overlay on the real iPhone feed, `--synthetic --cam 1`) | done (1 Dec), chapter closed | Stage 1 on iPhone: approach 5/5, lateral 0/5, static 0; demo: 1 fire (section 8 demo 4, section 9 item 9) |
| Simulator collision test (FlyWire era, radial hybrid B) | done | hybrid B 0/10 collisions, control 9/10, first freeze 217 ms (section 6.5) |
| Brain visualizer and advisor demos (FlyWire, pinned) | done | sections 7 and 8 |
| Phototaxis on a live camera (`scripts/webcam_phototaxis.py`, brightest-region detector + brain / bearing-rule arbitration) | done (10 Dec), chapter closed | detector 4/4 live tests; Demo 5: turn sign correct on all 302 frames, brain in control 62.6% (section 6.6) |
| Real robot (mecanum car) | not started | next step |

Connectome-driven decisions were attempted through six fixes; the point-neuron LIF model does not carry the stimulus to DNa or DNp01. The hybrid design is the honest architecture. See PROJECT_STATE.md section 16.

The rows from "Radial opponency" down are the FlyWire-era results (up to 11 Dec); they still hold for Demos 1-5.

## 2. Architecture

```
camera / synthetic image
   |-- R1-6 luminance -> edge drive (72 azimuth columns of 5 deg)
   |       -> radial-opponency front-end (flysim/looming_radial.py)
   |            rate channel (LC4-like, 120 ms leaky average) + cumulative channel (LPLC2-like, leaky integral, 500 ms)
   |       -> hybrid-B trigger: detect on cumulative, release on rate, re-trigger when the rate confirms
   |
   '-- R7/R8 brightness -> retinotopic bump -> LIF connectome (W matrix) -> ridge decoder -> turn command
                                                                                      |
arbitration (flysim/sim_hybrid.py): freeze -> speed 0 and phototaxis off; otherwise Steering (flysim/control.py) -> leg amplitudes
```

LIF and decoder settings (`flysim/config.py`):
- v_rest = v_reset = -52, threshold -45, tau 20, dt 1 ms, synaptic gain 0.10.
- A snapshot is 30 warm-up steps plus 200 measured steps; tonic input 2.0 to the visual input neurons.
- Retinotopic bump: Gaussian of width pi/4, gain 12.
- Decoder: ridge regression from the 1,305 descending-neuron rates to a signed turn (target -sin(bearing)); an MLP memorised noise (held-out R2 about -1 on 60-degree blocks), ridge did not.
- Controller: `Steering` with forward amplitude 0.75, a stop distance of 0.7 (geometric mode) or 1.1 (vision mode), and a slow-down when the target is to the side.
- A brain snapshot takes about 64 ms on the GPU (p95 69 ms; `outputs/brain_viz/fps_test.txt`).

The brain does phototaxis because that is where the connectome works as a computer; looming is explicit because the same connectome only passes it through (section 4.1).

## 3. Related work

"Fly Rig Anatomy" (boat.horse/fly, created 2026-09-12, revised 2026-09-23) is a hobbyist project (unnamed author, text largely AI-written, not peer reviewed).
It drives a Strandbeest robot with the MaleCNS connectome (166,700 neurons, 25.6 M edges) and the Shiu et al. LIF model.
Treat it as weak corroboration, not as a citation; only the first 100k of its 164k characters were read, and the claims below were checked against the page, not against the primary papers it cites (Ache et al.; not verified by us).

| topic | their report | relation to ours |
|---|---|---|
| visual input | "visual projection neurons stayed at 0.9 Hz whatever the image" under photoreceptor drive; they inject at T4/T5, LC4, LPLC2 | agrees with section 4.1 and uses the same strategy |
| channels | angular size to LPLC2 (0.2 mV/deg), expansion rate to LC4 (0.35 mV/deg/s), each capped at 30 mV | we adopted the idea of separate size-like and rate-like channels (section 5.3) |
| motion estimate | Farnebäck flow, median instead of mean, coherence across most of the eye, 120 ms persistence; their mean version "fired on a third of all frames" | the 120 ms average helped, the median and the coherence gate did not transfer to our 1-D columns (section 5.4) |
| MDN | "a two-tick MDN burst at a loom had driven a third of a second of full reverse", fixed with a readout rule | an incident that prompted a rule, not a designed pathway; our anatomical result is in section 4.4 |
| speed | GPU about 14 ms per tick against 85 ms on CPU | our brain already runs on the GPU (64 ms per snapshot) |

## 4. Scientific findings

### 4.1 The connectome is a delayed pass-through for looming (pass-through ablation)
Source: the original ablation (`outputs/ablation`, `outputs/freeze`, `outputs/hybrid`; the text is preserved in `docs/README_latest_experiments_before_restore.md`).

In every condition tested the LIF connectome acted as a delayed pass-through for the looming reflex, not as a computing stage:
- With the explicit Reichardt front-end, DNp01 reproduced the front-end's selectivity but fired about 50 ms later than a direct trigger (about 61 ms against 10 ms) and bought about 1 mm less clearance.
- A blind timer set to DNp01's median onset did equally well in the clean scenario (0/10 collisions each).
- Under noise (sigma = 0.2 of peak) plus 5 Hz flicker the connectome amplified the noise (about 270 Hz with no disc, saturating at 650-700 Hz) and its false-positive rate was 24/24 at every threshold, no better than the direct trigger.
- The 50 ms averaging that does work was first reported as FP 0.00 / detection 0.92, but that was in-sample; on held-out seeds it is FP 0.17 / detection 1.00, so the benchmark is noisier than it first looked.
- Closed loop with the legacy front-end: 0/10 collisions and 0/10 false positives in the clean scenario, 1/10 collisions and 0/10 false positives under the dirty stress, with the threshold calibrated separately for each noise level (a single threshold tuned on the dirty noise floor missed the clean disc entirely).

Comparisons with the literature (Lappalainen, Shiu) were made in earlier sessions and were not verified; they are not cited.

### 4.2 NMDA integration does not rescue it
NMDA integration on DNp01 was tried with 16 settings (tau_NMDA = 30-100 ms, g/g_leak = 1-30).
No setting gave an operating point with a false-positive rate below 0.10 (AUC 0.52-0.62).

### 4.3 Strategy B: a connectome-only motion pathway is feasible on paper, not attempted
The matrix contains 6,243 T4 and 6,002 T5 neurons about three synapses from R1-6, projecting strongly to LPLC2 (about 14k and 22k synapses).
The uniform LIF model lacks the unequal input delays that give T4/T5 direction selectivity, so a more detailed neuron model would be needed.
This is future work.

### 4.4 Loom -> MDN: the path exists anatomically and is silent in the LIF model
Source: `outputs/related_work/exp_mdn.py`, `exp_mdn_why.py`, `exp_mdn_lif.py` and their `.txt` files.

- W is a signed integer synapse matrix. MDN is 4 neurons (2 per side), all descending.
- DNp01, DNp02, DNp04 and DNp11 have **no direct synapse onto MDN** (DNp09: 5).
- The descending neurons that do project to MDN are DNpe023 (617), DNpe022 (214), DNge124 (129), DNa03 (49) and MDN itself (57).
- Two-hop paths exist from DNp02 (via DNge124, 3,163) and DNp04 (via PVLP141, 723); none from DNp01; DNp11 is net inhibitory (-25,431).
- **The looming pathway reaches MDN at two hops through a non-descending interneuron, PVLP141:** LC4 -> PVLP141 -> MDN (summed path weight 60,633) and LPLC2 -> PVLP141 -> MDN (6,273), all excitatory.
  The total, about 66.9k, is a **summed path weight** (the sum over paths of the product of two synapse counts), not a synapse count.
  101 of the 314 LC4/LPLC2 neurons connect to the two PVLP141 neurons, which give each MDN neuron 10-24 synapses.

In the LIF model this path is functionally silent:
- PVLP141 supplies only 1.6% of MDN's excitatory input (7,447 from 183 neurons) against -4,777 of inhibition from 105 neurons.
- MDN's baseline rate is 0 Hz.
- Driving LC4 + LPLC2 hard (PVLP141 at 605-985 Hz, DNp01/02/04/11 saturating) leaves MDN at 0-38 Hz.
- Driving PVLP141 directly to 510-1000 Hz recruits MDN only to 1-85 Hz, non-monotonically.
- DNp01 -> MDN is absent, so neither path is functional in the model.

Whether the silence comes from the point-neuron LIF simplification (uniform synaptic weights, no dendritic computation, no neuromodulation) or from the real connectivity (a minor excitatory input against strong inhibition) is not settled by our data.
**The anatomical path is not evidence of a biological absence.**
Dendritic computation as a way to recruit the path is a hypothesis for future work, not a result.
An earlier remark that the missing DNp01 -> MDN link was "biologically correct" is withdrawn.

### 4.5 DNa01 / DNa02: blocked by net inhibition (10 Dec)
Source: `scripts/dna_diagnostic.py`, `outputs/dna_diagnostic.txt`; full write-up in `PROJECT_STATE.md` section 15.
- With a light at +-20 deg, the excitation that reaches DNa is +20 to +67 mV/step but inhibition is -33 to -92 (1.5-3x), net -10 to -36 mV/step against the +0.35 needed to fire; voltages sink to -240 to -760 mV and all four DNa stay at 0 Hz.
- Main inhibitors: LT51, CB0283, PS059 (about 990 Hz) and AOTU019, which is tuned to the light's side (440 vs 295 Hz) but inhibits the contralateral DNa02. Upstream (AOTU019, TuBu, PFN, R7/R8) is active.
- Widening the input bump (already sigma 45 deg) or driving DNp09 (at most 4.2 mV/step onto DNa02) cannot close the gap; current injection and W rescaling were tried on 29 Nov without a working turning-DN readout. Phase 2 and the T4/T5 phase were not attempted.
- Most likely cause: current-based synapses give inhibition no reversal potential. As in 4.4, real connectivity favouring inhibition is not ruled out. Conductance-based synapses were tried afterwards and did not make DNa selective (`PROJECT_STATE.md` section 16).

## 5. The looming front-end

### 5.1 The legacy front-end and its flaw
`flysim/looming.py` (kept unchanged as the reference): edge drive on 72 azimuth columns, a bank of 7 outward-oriented opponent Reichardt detectors (centres -90..90 in 30-degree steps), M_L + M_R of the best centre, a 50 ms leaky average, a threshold.

Its flaw: a translating object moves outward relative to any centre placed upstream of it, and the best-of-bank choice picks that centre, so translation looks like expansion.
At matched edge speed and equal contrast the expansion/translation ratio is 0.82-2.53 (mean 1.66); for a translating disc as large as the expanding one it is below 1.
On real footage this appeared as false freezes on a moving light and as lateral motion as strong as an approach (section 6.3).

### 5.2 Radial opponency (`flysim/looming_radial.py`) and its synthetic results
Design: for each bank centre (every 10 degrees) the net outward flow is summed separately over the columns left and right of the centre.
The centre scores only if **both** sides move outward (a "surrounded" centre, LPLC2-style):
`score = 2 * min(max(S_left, 0), max(S_right, 0)) / MREF`.
Translation drives only one side.

Test: a disc composited onto a real static clip, through the real camera path, equal contrast, matched angular edge speed v, 12 conditions.
Source: `outputs/camera_real/exp_radial_1b.csv`.

| contrast | v (deg/s) | translating disc radius | legacy ratio | radial ratio |
|---|---|---|---|---|
| dark -0.27 | 10 | 10 / 20 deg | 2.00 / 0.96 | 5.04 / 3.68 |
| dark -0.27 | 20 | 10 / 20 deg | 1.83 / 0.91 | 4.88 / 4.18 |
| dark -0.27 | 40 | 10 / 20 deg | 1.62 / 0.82 | 4.85 / 4.80 |
| faint +0.05 | 10 | 10 / 20 deg | 2.20 / 1.55 | 6.83 / 2.95 |
| faint +0.05 | 20 | 10 / 20 deg | 2.53 / 1.57 | 7.91 / 3.11 |
| faint +0.05 | 40 | 10 / 20 deg | 2.45 / 1.46 | 7.26 / 3.07 |
| **mean (min-max)** | | | **1.66 (0.82-2.53)** | **4.88 (2.95-7.91)** |

The expansion signal is unchanged (radial/legacy 0.89-1.07x); the translation signal falls 1.8-6.6x (median 2.9x); the static control stays at the noise floor (0.7-1.3e-4).
Self-check: `python -m flysim.looming_radial`.

### 5.3 Rate and cumulative channels
The radial front-end returns two channels: **rate** (LC4-like leaky average) and **cumulative** (LPLC2-like leaky integral of the raw expansion, tau 500 ms).
Phone B_med / lateral baseline `H_clean_v2` and webcam paper-approach B / moving light A.
Sources: `outputs/camera_real/final_phone_ratios.csv`, `outputs/related_work/combine_phone.csv`, `combine_webcam.csv`.

| signal | B/H phone | worst take | B/A webcam |
|---|---|---|---|
| legacy front-end (50 ms) | 0.77x | 0.57x | 1.78x |
| radial rate, 50 ms | 3.18x | 2.15x | 4.55x |
| radial rate, 120 ms | 4.38x | 2.98x | 3.86x |
| **radial cumulative** | **5.84x** | **3.12x** | **4.88x** |
| cumulative fed by the 120 ms average | 6.16x | 3.01x | 4.45x |
| combined 0.2 size + 0.35 velocity (50 ms / 120 ms) | 4.02x / 5.21x | 2.44x / 3.04x | 4.53x / 4.43x |

- The cumulative channel is best or tied on both sets.
- The 120 ms average only affects the rate channel; feeding it to the integrator gains 5% on the phone and loses 9% on the webcam, within the noise of three takes.
- Oracle channels from the segmented paper (true angular size and edge velocity) do worse than the front-end: size 2.19x, velocity 2.4x (`outputs/related_work/exp_related_front.txt`).
- The mV gains of the other project were used only as the relative weights 0.2 : 0.35 of channels normalised to their own thresholds.

### 5.4 What was tried and dropped (historical)

| idea | what happened (numbers) | decision |
|---|---|---|
| median pooling | phone B/H 3.61x (baseline 3.18x) but webcam B/A falls from 4.55x to 2.72x | dropped |
| coherence gate (> 70% of active columns outward) | phone B/H 1.48x, 2 of 3 takes detected; with median and 120 ms together 0.99x, 1 of 3 detected | dropped |
| why the gate fails | a side has about 3 active columns, so the outward fraction is quantised (0.33, 0.5, 0.67, 1.0); a static scene gives the same fraction as a real approach (0.63 against 0.67); gates of 0.5-0.6 give phone 3.69x but webcam B/A 3.9-3.4x | their 2-D flow does not carry over to 1-D columns |
| saturation mask (zero the edge drive where pixels exceed 0.95) | made real moving-light signals larger: A 7.2e-3 -> 1.59e-2, M 1.23e-2 -> 1.85e-2 (probably the moving mask boundary reads as motion) | dropped, off by default |
| adaptive threshold (1.3 x p99 of a 10 s buffer, updated every second) | cold start: 2 false freezes on the moving light (5 if frozen samples are skipped); after warm-up it converges to about 8.3e-4 but never decreases and sits at 2.9e-2 after a real event | dropped |
| contrast normalisation (Weber, luminance floor 0.03) | black-paper clips: B x3.1-5.3, lateral x2.5, A and C unchanged; faint hand clips: B x0.76-0.84, lateral x1.19 (worse) | optional flag, not in the final trigger |
| normalisation floor | floors 0.01 and 0.03 differ by at most 7%; 0.05 and above lose the fastest take (B_fast/H 1.75 -> 0.88-0.91); every take peaks before the lens is covered | floor 0.03 kept |
| rate-crossing detection | not added; would cut latency at some cost in separation | deferred (section 9) |

Sources: `outputs/related_work/task3_phone.csv`, `task3_webcam.csv`, `exp_coherence.txt`; `outputs/camera_real/threshold_table.csv`, `exp_contrast_preview.csv`, `exp_paper_signal.csv`, `exp_floor_ratios.csv`; `outputs/calibration/threshold_table.csv`, `adaptive_warm_stream.txt`.

### 5.5 The hybrid-B trigger (`HybridFreezeTrigger`, the default of `sim_hybrid.run_hybrid`)
- **Detect** when the cumulative channel crosses its threshold (best approach/lateral separation).
- **Release** when the rate channel falls below 0.7 x its threshold for 50 ms (after at least 100 ms).
- **Re-trigger** after a release, while the integral is still high, if the rate channel is above its threshold again (the expansion continues).

Why not the literal "cumulative detects, rate releases" (variant A, re-arm only after the integral has decayed)? It leaves expansion unprotected: on phone B_med_3 it froze for 0.5 s in total while the rate channel was above its threshold for 1.8 s more with the trigger released.
A plain cumulative trigger freezes too long (phone: longest 3.8 s against 2.0 s for the rate trigger; synthetic disc 2.7 s against 1.6 s).

Phone takes B_med_1 / 2 / 3, thresholds 1.3 x max over C and H_clean_v2.
Source: `outputs/related_work/hybrid_phone.csv`, `hybrid_webcam.csv`, `exp_hybrid.txt`.

| trigger | longest freeze (s) | total frozen (s) | first freeze after the approach starts |
|---|---|---|---|
| rate (120 ms) | 2.0 / 0.4 / 2.0 | 3.2 / 0.7 / 2.5 | +0.7 / +3.9 / +0.2 s |
| cumulative | 3.8 / 1.0 / 3.8 | 4.5 / 2.4 / 3.8 | +0.7 / +2.8 / +0.2 s |
| hybrid A (literal) | 2.0 / 0.4 / 0.5 | 2.2 / 0.8 / 0.5 | +0.7 / +2.8 / +0.2 s |
| **hybrid B** | **2.0 / 0.4 / 2.0** | **3.2 / 0.8 / 2.5** | **+0.7 / +2.8 / +0.2 s** |

Hybrid B has the separation and the earlier first detection of the cumulative channel (B_med_2: first freeze at 4.8 s against 6.0 s for the rate trigger) with the freeze durations of the rate trigger, and almost no unprotected expansion (at most 0.03 s per take).
Webcam paper takes B_slow / B_med / B_fast, longest freeze: rate 0.4 / 1.3 / 0.6 s, cumulative 2.1 / 2.0 / 1.2 s, hybrid B 0.4 / 1.2 / 0.6 s.
`trigger='freeze'` keeps the legacy behaviour; `'rate'` and `'cumulative'` are plain triggers.

### 5.6 Calibration protocol and the field-of-view caveat
- **Threshold = 1.3 x the maximum of the smoothed signal over baseline clips**, per channel, calibrated with a **motion baseline** (a static scene plus the kind of motion to ignore, such as a moving light or a lateral sweep), not with a static scene alone; otherwise phototaxis motion triggers false freezes.
- It is per camera and per lighting condition and does not transfer between cameras or from synthetic to real footage (the real moving light drives the legacy front-end about 18 times harder than the synthetic one: 1.2e-2 against 6.8e-4).
- Synthetic numbers: the static baseline threshold 9.54e-5 gives three false freezes on the moving light (220 of 240 frames); the motion-inclusive threshold 8.78e-4 gives none and detects the approach at 2.3 s (`outputs/camera/summary.json`, `outputs/calibration/summary.json`).
- **Field of view:** the pinhole `--hfov` is an estimate. The webcam's 60 degrees was assumed; the iPhone's 67 degrees is specification-based (pinhole geometry from the static clip C at 60 cm with an A4 sheet gives 68.2 degrees).
- Cross-check between the phone clips (`exp_fov_crosscheck.txt`): the paper is 36.6% of the frame width in C, 29.7-34.4% at the start of the B_med takes and 27.8% in H_clean_v2. With the same FOV, H_clean_v2 would have been about 81 cm from the wall (1.31x the distance of C); at 40 cm its paper would need an impossible 106 degrees. The recording distance of H_clean_v2 is unconfirmed.
- Sensitivity: changing hfov from 65 to 70 degrees moves one clip's signal by up to +33% (radial) and +42% (radial + normalisation) and the phone B/H by up to 28% (radial 3.57x to 2.57x), because the 5-degree column quantisation makes the dependence uneven. A ratio resting on a margin below about 2x should not be read as decisive. (`outputs/camera_real/hfov_sensitivity.csv`, `exp_batch1_ratios.csv`, `exp_fov_crosscheck.txt`, `exp_fov_bound.txt`.)
- **Phone clips:** iPhone 17, 1080p 60 fps HEVC 10-bit HLG HDR with a rotation flag. `scripts/convert_phone.py` writes 30 fps, 640x360, 8-bit BT.709 (HLG tone-mapped) mp4 files in the stored orientation (`-display_rotation 0`; a plain `-noautorotate` keeps the tag and OpenCV then rotates the output). One conversion command for every clip keeps the contrast mapping identical.

## 6. Evidence

### 6.1 Phototaxis, closed loop (vision mode)
Rendered eye images give an estimated bearing, then the retinotopic bump, the LIF brain, the ridge decoder and `Steering`.
From a start distance of 5.0 the fly reached the visual stop from all eight start headings tested.
Source: `outputs/eval_v_head_*.txt`.

| start heading (deg) | -135 | -90 | -45 | 0 | 45 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|---|
| final distance to the light | 1.25 | 1.21 | 1.19 | 1.20 | 1.16 | 1.25 | 1.25 | 1.12 |
| steps to stop | 23,900 | 23,600 | 7,900 | 3,850 | 8,600 | 25,250 | 25,400 | 28,200 |
| bearing error near the target (deg) | 1.4 | 2.9 | 7.8 | 2.5 | 4.4 | 0.9 | 0.8 | 1.2 |
| distance estimate error | 8.8% | 8.4% | 12.0% | 10.0% | 14.1% | 7.1% | 8.0% | 7.5% |

Decoder: gain and snapshot length were swept with block-held-out R2 (`outputs/decoder_sweep.csv`, `scripts/sweep_decoder.py`); gain 12 with 200 steps gives R2 0.84 and the right sign on 94% of held-out bearings, and gains below 3 fail.
On a synthetic moving light the decoded turn correlates 0.88 with -sin(true bearing) and has the right sign on 94% of frames (`outputs/brain_viz/stats.txt`); on the synthetic camera replay it is 0.62 and 81% (`outputs/camera/summary.json`).

### 6.2 Synthetic camera replay
A video goes through pinhole, per-neuron luminance, edge drive, front-end and freeze, and through R7/R8, the brain and the turn (`scripts/camera_replay.py --synth`, `python -m flysim.calibration`).
- Static scenes: 0 false freezes. Approach: detected; its signal is 47x the moving-light signal (2.68e-2 against 5.7e-4).
- The moving light false-freezes under the static threshold and not under the motion-inclusive one (section 5.6).

### 6.3 Webcam experiments (640x480, 60 degrees assumed)
Sources: `outputs/camera_real/` (CSVs and `exp_*.txt`).

**The legacy front-end on hand and flashlight clips.**
- The real motion baseline (a flashlight swept around) gave a threshold of 1.6e-2, above the flashlight approach (1.14e-2), so the approach was missed (`threshold_table.csv`, `outputs/camera_real/prev_run/B_log.csv`).
- A clean hand approach in a dark room (1.3e-3 to 2.3e-3) was weaker than the lateral hand (4.0e-3); no threshold separates them.
- Part of the cause is contrast (table below): a faint disc gives 8x less signal than a dark one, and a disc entering from below loses another 4-17x.
- Contrast and geometry test (a hand-sized disc, 0.60 m to 0.08 m, composited onto the real static clip; legacy front-end, signal maximum; `exp1_geometry.csv`):

| approach | disc centred, dark (-0.27) | centred, faint (+0.05) | from below (-25 deg), dark | from below, faint |
|---|---|---|---|---|
| fast (1.5 s) | 8.0e-3 | 1.0e-3 | 4.6e-4 | 2.4e-4 |
| slow (5 s) | 3.2e-3 | 3.8e-4 | 2.9e-4 | 8.7e-5 |

  The real hand approach (1.3e-3 to 2.3e-3) sits at the faint-disc level, so contrast alone reproduces its weak response.
- Radial opponency on the same clips: the moving light falls from 7.2e-3 to 1.07e-3 and the lateral hand from 4.0e-3 to 1.47e-3, but the approach (5.8e-4 to 7.6e-4) stays below both, so radial opponency alone does not rescue faint hand approaches (`exp_radial_real_signal.csv`).

**Black paper on a plain wall (webcam).** Approach signals are 6-10x stronger than the hand's. Source: `exp_paper_signal.csv`, `exp_paper_ratios.csv`.

| signal max | legacy | radial | radial + contrast normalisation |
|---|---|---|---|
| B_slow / B_med / B_fast | 8.7e-3 / 1.6e-2 / 1.4e-2 | 3.3e-3 / 7.4e-3 / 3.9e-3 | 1.0e-2 / 3.9e-2 / 1.4e-2 |
| lateral paper H (arm in view) | 1.5e-2 | 3.4e-3 | 8.5e-3 |
| moving light A | 7.2e-3 | 1.07e-3 | 1.12e-3 |
| B_avg / H | 0.87x | 1.44x | 2.47x |
| B_avg / A | 1.78x | 4.55x | 18.8x |

The webcam lateral clips were not clean: an arm was in view, and in the retake the arm swung the paper on an arc (paper height varying 1.56x and dark-area fraction varying 129%; `exp_hclean.txt`).
This motivated the phone setup.
**Contrast-normalisation floor sweep** on the black-paper clips (radial + normalisation; `exp_floor_ratios.csv`, `exp_floor_signal.csv`, `exp_floor_covered.txt`):

| floor | B_avg / H | worst B / H | B_avg / A | A / C |
|---|---|---|---|---|
| plain radial (reference) | 1.44 | 0.98 | 4.55 | 21.1 |
| 0.01 | 2.51 | 1.22 | 19.1 | 27.9 |
| **0.03 (kept)** | 2.47 | 1.21 | 18.8 | 27.9 |
| 0.05 | 2.31 | 0.88 | 17.6 | 27.9 |
| 0.10 | 2.62 | 0.91 | 19.9 | 27.9 |

Floors 0.01 and 0.03 differ by at most 7%; from 0.05 up the fastest take is lost (it needs gain where the local luminance is 0.03-0.05, just before the lens is covered).
H, A, C and M are identical at every floor. Every take peaks before the lens is covered, so the gain is not driven by covered-lens noise.
The saturation-mask and adaptive-threshold results are in section 5.4.

### 6.4 Phone evidence: supported, preliminary
Setup: a fixed black A4 sheet on a plain wall, the phone moving (a lateral sweep for the baseline, an approach for the B takes), so the whole scene flows.
Sources: `outputs/camera_real/final_phone_signal.csv`, `final_phone_ratios.csv`, `exp_hclean_v2.txt`, `exp_batch1.txt`, `exp_final.txt`.

**`H_clean_v2` is a valid lateral baseline:** dark-area fraction varies 14%, paper height 1.13x, no frame-edge contact, no arm in view, camera shake 0.10 degrees RMS and uncorrelated with the signal (r = -0.02).
All five phone clips were stored the same way (1920x1080 landscape; the +90 degree tag on `H_clean_v2` is spurious), and the paper looks the same in all of them.

Smoothed signal maximum, hfov 67:

| clip | legacy | radial rate | radial + normalisation |
|---|---|---|---|
| C (static) | 7.2e-4 | 2.4e-4 | 1.5e-4 |
| H_clean_v2 (lateral) | 4.2e-3 | 8.7e-4 | 7.6e-4 |
| B_med_1 / 2 / 3 | 3.4e-3 / 2.4e-3 / 3.8e-3 | 3.1e-3 / 1.9e-3 / 3.3e-3 | 2.7e-3 / 1.7e-3 / 3.1e-3 |
| B_med mean +- std (spread) | 3.2e-3 +- 7.2e-4 (23%) | 2.8e-3 +- 7.9e-4 (28%) | 2.5e-3 +- 7.1e-4 (29%) |
| **B_med mean / H_clean_v2** | **0.77x** | **3.18x** | **3.25x** |
| worst take / H_clean_v2 | 0.57x | 2.15x | 2.21x |

- With the cumulative channel B_med / H_clean_v2 is **5.84x** (worst take 3.12x); webcam B / A is 4.88x (section 5.3).
- With theta = 1.3 x max(C, H_clean_v2) there are no false freezes on C or the baseline, and all three B takes freeze (hybrid B: first freeze 0.7 / 2.8 / 0.2 s after the approach starts); the legacy front-end detects nothing.
- Under the FOV uncertainty the mean ratio stays above 2.5x (hfov 65 / 70: radial 3.57x / 2.57x, radial + normalisation 3.27x / 2.89x); the worst radial take falls below 2x (1.69x) at hfov 70. Only if the baseline's FOV alone were 75-83 degrees (which would need an implausible recording distance) would the mean fall to 1.6-2.0x.

**What this supports:** on real footage with a high-contrast object, the radial front-end separates an approach from clean lateral motion by about 3x (5.8x with the cumulative channel) while the legacy front-end cannot (0.77x), and a static scene stays at the noise floor.
This is preliminary support, not a full validation.

**What is not recorded or verified on the phone:**
- The moving-light stimulus A (the A separation rests on the webcam, a different camera and scene), B_slow and B_fast (no speed dependence; the baseline's sweep, median 4 and 95th percentile 10 deg/s, does not cover fast approaches).
- The B_med takes were slower and shorter than planned: paper width 20-23 -> 40-47 degrees, one-edge speed median 1-2 and 95th percentile 2-5 deg/s, never closer than about 41 cm, so they are slow-to-medium.
- Three takes, one session, one phone, one paper size and scene; take-to-take spread 23-29%; the baseline was recorded in a different session (wall luminance 0.39 against 0.49).

### 6.5 Simulator collision test (`scripts/collision_test.py`, `outputs/hybrid_b/`)
Scenario (reconstructed from the earlier logs in `outputs/hybrid` and `outputs/freeze`; the original script was not saved):
- Fly at (0.5, 0) facing +x, phototaxis in geometric mode.
- A virtual disc grows from radius 0.3 to 3.6 over 0.5 s and vanishes at 0.55 s, centred at (5.5, +1.5) (L) or (5.5, -1.5) (R).
- 12,000 physics steps = 1.2 s; collision = minimum clearance below 0, measured from the thorax centre (the body extends beyond it and is not modelled). 5 trials per side.
- The legacy path reproduces the old logs (first freeze 25-30 ms, 0.64 s frozen, clearance +1.46 to +1.54 against +1.44 to +1.57 before).

Source: `outputs/hybrid_b/summary.csv`, `run.log`.

| trigger (10 trials) | collisions | mean min clearance (worst) | first freeze | frozen time | released at |
|---|---|---|---|---|---|
| control (no freeze) | 9 / 10 (L 5/5, R 4/5) | -0.43 (-0.91) | none | none | none |
| freeze (legacy, 50 ms front-end) | 0 / 10 | **+1.52** (+1.46) | 27 ms | 0.64 s | 0.67 s |
| rate (radial, 120 ms) | 0 / 10 | +1.15 (+1.02) | 114 ms | 0.77 s | 0.89 s |
| cumulative | 0 / 10 | +0.58 (+0.32) | 221 ms | 0.98 s, still frozen at the end of the run | not within the run |
| **hybrid B (default)** | **0 / 10** | **+0.61** (+0.37) | **217 ms** | **0.68 s** | **0.90 s** |

Hybrid B avoids every collision, has one freeze per trial and releases 0.35 s after the threat has vanished.

**Known limitation, accepted: detection is about 190 ms later than the legacy trigger (217 ms against 27 ms), so the clearance is smaller (+0.61 against +1.52).**
Cause (`outputs/hybrid_b/latency_analysis.txt`, averaged over the 10 control trajectories): the radial channels respond much more weakly than the legacy front-end to a small, distant disc, because both flanks must expand and the signals are smoothed.
At t = 0.1 s the legacy signal is 13x the rate channel (0.355 against 0.028); at the peak it is 2.7x (1.38 against 0.51); the first threshold crossings are at 28 ms (legacy), 104 ms (rate) and 206 ms (cumulative).
The trade-off: hybrid B separates an approach from lateral motion (5.84x on real footage) but detects later; the legacy trigger detects fast but cannot separate them (0.77x).
Latency will be revisited if the robot shows it matters.

Caveats of this test:
- The R-side control only grazes the disc (mean clearance -0.05, one trial +0.09), so the mean clearance is a better measure than the collision count.
- The radial thresholds were set at equal false-positive margin (rate 0.028, cumulative 0.0113; 1.3 x the maximum over a no-threat run at the noise level where the legacy trigger's calibrated threshold equals its theta = 0.05); other settings would move the latency/clearance trade-off (untested).
- Clean scene only; the noisy stress scenario was not rerun.

### 6.6 Phototaxis on a live camera (Demo 5, 10 Dec)
`flysim/light_detector.py` finds the light as the largest region within 0.1 of the frame's brightest pixel and accepts it only if its mean brightness is >= 0.9; the position is smoothed by confidence and held for 10 frames when the light is lost. The bearing then drives the brain (`Phototaxis.turn_at_bearing`: retinotopy -> W -> LIF -> ridge decoder). Full method, rationale and numbers: `PROJECT_STATE.md` section 14.
- Detector: offline, light-free regions reach at most 0.48 (webcam) / 0.82 (phone) and the flashlight 0.98, so the 0.9 floor accepts no light-free frame (0.6 accepted every frame of two phone clips; `outputs/camera_real/exp_bright_region.txt`). Live on the iPhone: static, slow, fast and hand-occlusion tests pass, and it stays on the flashlight in a lit room (`outputs/live_light_20261210_104513.csv`).
- Brain alone: each run is a noisy draw (sd about 0.18 at a fixed bearing, from GPU rounding in the spiking network). Single-run sign correct 76% / 56% / 75% / 96% at 1-10 / 10-15 / 15-20 / 20-33 deg; mean of 8 runs 89 / 70 / 90 / 100%. A light 17-23 deg to the right gives a turn of about -0.05 instead of +0.3.
- Arbitration shown in Demo 5: the mean of the last 5 brain runs from the light's current side is used when it is at least 2 standard errors from 0 and the light is at least 5 deg off-centre; otherwise the turn is -sin(bearing) from the detector (a rule, not the connectome). Arrow colour and the CSV `source` column say which.
- Demo 5 (`outputs/demo_for_advisor/05_webcam_phototaxis/`, 15 s, 302 frames with a light): turn sign correct on 100% of frames, 5 sign flips at 5 centre crossings, brain in control on 62.6% of frames (0% within 5 deg by design, 32% at 5-10, 68% at 10-15, 81% at 15-20, 83% beyond 20 deg).

Phototaxis on the live camera works via a hybrid: the ridge decoder (62.6% of Demo 5 frames) and a bearing rule (37%). The connectome's DNa neurons do not fire in this LIF model because inhibition overwhelms excitation (diagnostic, 10 Dec, section 4.5). The steering signal is spread across other descending neurons, which is why the ridge decoder still works (removing the 10 turning DNs leaves its R2 at 0.853). Conductance-based synapses were tried afterwards (`PROJECT_STATE.md` section 16): they give inhibition a floor but DNa still do not follow the light. Demo 5's turn is ridge-decoder-driven when the brain is in control.

## 7. Brain visualizer (`scripts/brain_viz.py`, no physics)
`python scripts/brain_viz.py` opens a live four-panel window (keys L light, B looming disc, S static, Space pause, Q quit); `--record` saves a GIF and an MP4 per mode plus a still. Recordings of all three modes (with title cards) are in `outputs/demo_for_advisor/01_synthetic/` (section 8).
Options: `--frontend radial|old`, `--trigger hybrid_b|cum|rate`, `--tau-ms 120`, `--hfov 120`, `--photo-every 3`, `--seconds 8`, `--modes LBS`, `--names`, `--card-seconds`.
A synthetic 320x180 scene goes through the same retinotopic maps as the camera replay.
Panels:
1. the camera view;
2. per-eye R1-6 and R7/R8 activity (the eyes are not cleanly lateralised in this retinotopic map, so the per-eye readout is nearly symmetric);
3. the last two seconds of the phototaxis turn, the cumulative (solid) and rate (dashed) looming channels, the freeze bar and the DNp01 rate;
4. the decision (turn arrows, speed bar, FREEZE/GO, and an amber "rate high - waiting to re-trigger" note).

- The freeze is driven by hybrid B. DNp01 is a readout: the two DNp01 neurons in a second connectome run in which the looming signal drives LC4 + LPLC2 (gain chosen so that DNp01 starts firing at the freeze threshold; it saturates at 1000 Hz, one spike per 1 ms step).
- The phototaxis run is kept separate from that drive, because sharing one run shifted the decoder output by about -0.5.
- Checks (`outputs/brain_viz/stats.txt`): looming mode freezes on 39% of frames at up to 14.9x the threshold; moving light: turn correlation 0.88 with -sin(true bearing), right sign on 94% of frames, no freeze; static scene: no freeze and no turn.
- Speed: a brain snapshot is 64 ms, and the live loop ran at 12 fps in the saved run and 15-18 fps in earlier runs on a less loaded machine (`outputs/brain_viz/fps_test.txt`).

## 8. Demo package (`outputs/demo_for_advisor/`)
A guide in English and Turkish is in `outputs/demo_for_advisor/README_DEMO.md`; verbatim run output is in `demo_results.txt`.

| demo | files | what it shows |
|---|---|---|
| 1. synthetic visualizer | `01_synthetic/` (3 GIFs, 3 MP4s) | 01a looming (freeze at 14.9x threshold), 01b phototaxis (turn follows the light), 01c static (nothing) |
| 2. real video replay | `02_real_video/` (3 MP4s) | iPhone clips through the same front-end: B_med_1 freezes first at 2.0 s (4 episodes, 3.2 s in total); H_clean_v2 and C do not freeze |
| 3. FlyGym physics | `03_flygym/` (3 MP4s) | the simulated fly with a virtual disc: it freezes at 250 ms and does not collide (min clearance +0.96, current render); phototaxis stops 0.68 from the light with no freeze; the control collides (-0.97). These numbers vary slightly between renders (physics is not bit-reproducible: earlier renders +2.21, +1.93, +1.71; first freeze 205-250 ms) |

Demo 2 thresholds are calibrated on C and H_clean_v2, so those two are clean by construction and B_med_1 is the actual test.
Demo 2 shows the turn as 0: its clips contain no light, and demo 2 is frozen with the old column-contrast detector, which fires on wall gradients (section 9, item 3).
Demo 3 reproduces the 10-trial test of section 6.5 (the first 1.5 s are shown in x0.33 slow motion).
| 4. live webcam looming | `04_webcam_looming/` (`wave_slowmo_191352_trimmed.mp4`, 15 s, 1280x720, 10 fps playback of ~37 fps capture) | `--synthetic --cam 1 --refractory 1.5`: a synthetic textured black disc composited on the live iPhone wall feed before the pipeline; one approach gives one freeze, jump, normal, safe sequence (1 fire, sector +0.89, cum/th 1.01). Synthetic overlay, not a real object. The folder also holds two earlier real-object clips (`wave_slowmo_185213.mp4`: 3 fires per approach, `wave_slowmo_185640.mp4`: 59 s with failed re-triggers) kept as history, not for presentation |
| 5. live camera phototaxis | `05_webcam_phototaxis/` (`demo.mp4`, 15 s; log `demo_log.csv`) | iPhone feed, a flashlight swept left and right: green circle = detected light, line from the bottom centre = bearing; right panel: the turn command arrow (orange = connectome, blue = bearing-rule fallback), the brain's own average and its confidence. 0 wrong-sign frames, the arrow flips only when the light crosses the centre, the connectome decides 62.6% of frames (section 6.6). Open loop: the arrow is a command |
Scripts: `scripts/brain_viz.py`, `scripts/make_demo_video.py`, `scripts/make_flygym_demo.py`, `scripts/realtime_webcam.py`, `scripts/webcam_phototaxis.py`.

## 9. Known limitations

1. **Latency.** Hybrid-B detection is about 190 ms later than the legacy trigger in the collision test (217 ms against 27 ms; section 6.5), so the clearance is smaller (+0.61 against +1.52). Accepted; rate-crossing detection (lower latency, some loss of separation) was deliberately not added and will be revisited on the robot if latency matters.
2. **Thin real-world evidence.** One phone, one session, three approach takes of slow-to-medium speed, no moving-light clip on the phone, no slow or fast approaches, a baseline from a different session; the webcam evidence is indirect. Thresholds are per camera and lighting; the FOV is an estimate; ratios resting on a margin below about 2x are not decisive.
3. **The old phototaxis light detector fails on real footage (replaced 10 Dec, see item 10 and section 6.6).** It accepted a column at least 0.05 brighter than the held background and fired on the wall's own brightness gradient: on the five light-free phone clips it is above the gate on 39-100% of frames (100% on C and B_med_2, 96% on H_clean_v2, contrast 0.07-0.08; `outputs/camera_real/exp_light_gate.txt`). The frozen demos 1 and 2 still use it; demo 2 shows the turn as 0.
4. **1-D representation.** Elevation is collapsed before the detector, and the camera covers only 12 to 24 of the 72 azimuth columns; an object partly outside the field of view loses one flank.
5. **LIF model.** A point-neuron model with uniform weights: looming is not computed by the connectome (4.1), the loom -> MDN path is silent (4.4), and Strategy B was not attempted (4.3). Connectome-driven DNa / DNp01 decisions were attempted on 10 Dec through six fixes and did not emerge (`PROJECT_STATE.md` section 16).
6. **Collision test.** Clean scene, one scenario, clearance measured from the thorax centre, a weak R-side control (section 6.5); the looming disc is virtual.
7. **Real time.** A brain snapshot takes about 64 ms; the live visualizer ran at 12-18 fps; the webcam delivers frames in bursts (read gaps up to 90 ms), so recorder "dropped frame" counts measure read jitter, not frame loss.
8. **No real robot yet.**
9. **Live webcam looming (1 Dec).** Validated with a synthetic disc overlaid on the real iPhone feed (`--synthetic --cam 1`, `--refractory 1.5`, textured disc): Stage 1 approach 5/5, lateral 0/5, static 0 (fire about 550 ms after motion onset, disc radius about 120 of 200 px, sector +0.97; `outputs/realtime_webcam_20261201_190441.csv`); demo run: 1 fire. This is a controlled stimulus, not evidence for real objects. (a) With REAL objects an extended arm, a thin horizontal rectangle and an approach from the frame edge did not trigger in hand-held tests (a vertical compact object approaching the centre did); the causes (motion-centroid drift, too few moving pixels above `--flow-cutoff 1.0` / `--moving-min-px 50`, sector averaging) are hypotheses, not verified. A focus-of-expansion variant (`--center foe`) solved an elongated synthetic capsule but was unstable live and is not the default. (b) The thresholds need floors: the iPhone still scene calibrates to exactly 0, so `--min-cum 3e-5 --min-rate 1.2e-4` (webcam-derived) are applied; without them the hybrid latch stays held and nothing re-triggers. At the floors the demo fired at only 1.01x the cum threshold. (c) The flat black disc (`--disc-texture 0`) gave 5/5 false fires on lateral motion: one transient frame at disc onset opens the 5-frame `--sector-hold` gate; the textured disc did not. (d) The laptop webcam (`--cam 0`) was inconsistent in the same test (approach signal barely above threshold, 3 of 5 fires after the disc had vanished, 1 lateral false fire); the demo uses `--cam 1` and the webcam case was not investigated further. (e) The escape sequence on screen is simulated (border colours only), nothing moves. (f) **Stage 1 requires a static scene; moving scenes can trigger false positives** (in runs where the real scene moved, 12-28% of the frames WITHOUT a disc had sector > 0.35, against 0-3% in a still scene; the script prints a scene check). (h) The DNp01 bar of the webcam brain map stays low at the jump: the webcam signal only reaches 1.2-1.9x its threshold at the approach fire (the synthetic clips of demos 1-3 reach about 20,000x and saturate DNp01 at the 1000 Hz simulation cap), so the LIF readout is small on a 0-1000 Hz scale; known limitation, not rescaled. (g) Defaults of `scripts/realtime_webcam.py` after a lateral-false-fire regression: `--fps 30` (the start-up frame-rate estimate swung 15-64 fps on a 30 fps camera and cum scales with dt while the floors do not), `--sector-confirm 2` (the sector score must exceed 0.35 on 2 consecutive frames; the old 5-frame hold turned one onset frame into a gate leak), `--disc-fade 0.15` (the synthetic disc fades in and out, a pop is not an expansion).
10. **Phototaxis on a live camera (10 Dec, section 6.6).** Open loop (the arrow is a command; nothing turns). The connectome alone is unreliable within about 20 deg of the light (a noisy draw per run, sd about 0.18; a weak spot 17-23 deg to the right), so Demo 5 uses averaged, gated brain runs and falls back to a bearing rule (-sin(bearing), not the connectome) on 37% of its frames; the averaging adds about 0.5 s of lag. The 0.18 noise level was measured on this GPU; the 0.9 floor comes from one kind of light (a flashlight that saturates the camera), so a dim, distant or coloured light may fall below it; hfov 67 is assumed. Demo 1 (frozen) has the same near-centre noise (no averaging); demo 2 (frozen) still uses the old gate. The 8/8 FlyGym phototaxis result (section 6.1) uses the rendered fly eyes, not this detector, and was not re-run.
11. **Graded looming default (§16.39).** `graded_hybrid` with lc ×8, band 15: min side clearance 0.50 / 0.33 / 0.20 over 3 runs, below the 0.35 bar set beforehand. It was kept because lc ×2 was worse (3/72 collisions, negative clearance). The pure radial front-end alone passes side looms with more clearance (0.94). The threat's azimuth comes from the simulation's geometry.
12. **VNC gate (§16.43-16.44).** In the graded model the VNC keeps DNp01 quiet at rest through indirect paths: without it, DNp01 L fires on a plain grey screen (8.85 at 600 ms). The gate does not open during a loom and costs DNp01 10-15 ms; no VNC population carries loom information beyond DNp01 (§16.41).

## 10. Reproducing

Environment switches (all opt-in; `flysim/config.py`, `flysim/dual_brain.py`):
- `FLYSIM_DATA` defaults to `malecns` (MaleCNS, `data_malecns/`, `models/decoder_malecns.pkl`). `FLYSIM_DATA=flywire` selects the older FlyWire paths (`data/`, research preset); Demos 1-5 use FlyWire.
- `FLYSIM_RESEARCH=1` / `0`: research preset on or off (defaults: on for FlyWire, off for MaleCNS).
- `FLYSIM_NO_VNC=1`: removes the VNC from the graded looming model in memory (diagnostic, §16.43; makes DNp01 fire at rest).
- Graded looming tests: `python scripts/clearance_sweep.py --configs inh015_lc8 --no-nothreat` (24 threat trials, §16.39); `python scripts/test_graded_fp.py --inh 0.15 --lc 8` (false-trigger set).

The commands below are from the FlyWire era (up to 11 Dec):

```
python -m flysim.looming_radial                        # self-checks (radial front-end, hybrid trigger)
python scripts/collision_test.py --trials 5 --cases control,freeze,hybrid_b   # section 6.5 (about 35 s per trial)
python scripts/brain_viz.py                            # live visualizer; add --record for GIF/MP4
python scripts/make_demo_video.py                      # demo 2 (needs outputs/camera_real/raw_paper_phone/*.mp4)
python scripts/make_flygym_demo.py --clips loom,phototaxis,control --seconds 10   # demo 3 (5-11 min per clip)
python scripts/camera_replay.py --synth                # synthetic camera replay
python -m flysim.calibration --synth                   # static, motion-inclusive and adaptive thresholds
python -m flysim.calibration --real <folder> --hfov 60 # real clips (A, B*, C, M; optional H)
python scripts/convert_phone.py                        # iPhone .MOV -> analysis mp4
python scripts/record_clips.py | record_bh.py | record_paper.py   # webcam recorders (interactive)
python scripts/realtime_webcam.py --cam 1 --synthetic --refractory 1.5   # live looming test with a synthetic disc on the camera feed (keys 1-5, v, q; --auto-stage1 runs the 5/5/static script)
python scripts/sweep_decoder.py                        # retinotopy gain x snapshot-length sweep
python -m flysim.light_detector                        # light detector self-check
python scripts/test_light_phototaxis.py                # synthetic light -> detector -> brain sign check
python scripts/live_light.py --cam 1                   # live light detector only (or --cam <video>)
python scripts/webcam_phototaxis.py --cam 1 --record outputs/demo_for_advisor/05_webcam_phototaxis/demo.mp4   # demo 5
```

Layout:
- `flysim/`: `brain`, `retinotopy`, `decoder`, `control`, `policies`, `world`, `vision`, `sim`, `sim_hybrid`, `looming` (legacy front-end), `looming_radial` (radial front-end, hybrid trigger), `camera_replay`, `calibration`, `config`, `brain_map` (2.5D brain map), `light_detector` (real-video light detector).
- `scripts/`: the tools above plus the early probes (`probe_*.py`, `eval_positions.py`, `turn_radius.py`).
- `outputs/`: raw logs and results (`ablation`, `freeze`, `hybrid`, `hybrid_b`, `camera`, `camera_real`, `calibration`, `related_work`, `brain_viz`, `demo_for_advisor`, the vision evaluations `eval_v_head_*.txt`).
- `data/` (FlyWire matrix and annotations), `models/` (decoders), `docs/` (older notes), `PROJECT_STATE.md` / `PROJECT_STATE_tr.md` (status and resume notes, English / Turkish).
- `sim.py`, `flysim/looming.py` and the phototaxis pipeline are unchanged (10 Dec: one additive method, `Phototaxis.turn_at_bearing` in `flysim/camera_replay.py`); the code was frozen for the advisor presentation.

## Two-stage escape reflex, BANC check, physics alternatives (30 Nov)

### Escape reflex: startle -> stable dash (DEFAULT since 30 Nov; `backward` and `freeze` kept for comparison)

`run_hybrid(..., escape="jump")` in `flysim/sim_hybrid.py` is now the default (the "stable dash"). The first hybrid-B trigger starts a fixed sequence: 100 ms freeze (startle), then for 100 ms the fly body is given a 0.15 m/s velocity, 15 deg above horizontal and away from the threat centre, with its angular velocity set to zero (legs idle), then normal arbitration. Options: `escape="backward"` (100 ms freeze + 500 ms backward walking at -0.5), `escape="freeze"` or `None` (the old freeze-only hybrid B), `"jump_fast"` (2.0 m/s), `"swerve"`, `"swerve90"`, `"swerve90_fast"`.

IMPORTANT: the dash is a physics shortcut, not a muscle model, and FlyGym has no flight: the compiled model has 48 actuators, all leg joints, and no wing joints (the wing meshes are cosmetic, contype 0). The body velocity is overwritten on the free joint for 100 ms; there are no take-off or landing dynamics. History: the first version (0.3 m/s, 45 deg) threw the fly about 40 mm away and kept it sliding; a sweep at 15 deg showed that 0.3 m/s still tilts the thorax 36-40 deg (30-41 mm moved), 0.2 m/s 19-26 deg, 0.15 m/s 13-15 deg (8-9 mm), 0.1 m/s 8 deg (2-5 mm), so 0.15 m/s was chosen (single trials; `tilt_deg` is now a column of the hybrid log). Stable-dash test (`outputs/escape4/`, 5+5 trials): thorax tilt mean max 15.5 deg (worst 18.4), final tilt <= 6.5 deg, largest excursion from the start 17 mm over the 1.2 s run, 0 physics errors. The simulator knows where the threat is; a robot would have to estimate the direction. `scripts/make_flygym_demo.py` has its own copy of the loop; its `loom` clip uses the same dash with a tracking camera and is the primary Demo 3 file `outputs/demo_for_advisor/03_flygym/03a_loom_jump.mp4` (current render, 1 Dec: min clearance +0.96, first freeze 250 ms, no collision, the fly ends 0.69 from the light. Demo 3 numbers vary slightly between renders because the physics is not bit-reproducible: earlier renders gave +2.21 (30 Nov), +1.93 / 205 ms, +1.71 / 210 ms and +0.96 / 250 ms (1 Dec)). The earlier freeze-only clip is kept as `03a_loom_freeze_only.mp4`.

### BANC check (`scripts/banc_analysis.py`, `outputs/banc/banc_report.txt`; data/banc attributes + connections, brain + VNC, 158,262 neurons)

Counts are synapse sums over all neuropils (the edge list has a minimum of 3 synapses per edge); DNp01 = 2 neurons (one per side), MDN = 4, motor = 805 (BANC "motor" super class).

| question | BANC |
|---|---|
| DNp01 -> MDN direct | **0 synapses** (0 edges); 2-hop DNp01 -> X -> MDN also **0** |
| DNp01 top targets (cell type, synapses) | GFC3 43, GFC4 40, IN18B034 21, GFC2 21, IN06B008 21, AN18B053 18, PSI 15, TTMn 13; DNp11 is present but weak (7) |
| DNp01 -> motor direct | **28 synapses**: PSI 15, TTMn 13 (the jump/flight muscle pathway) |
| MDN -> motor direct | **0 synapses**; 2-hop via 181 interneurons reaches 427 motor neurons (32.7k path weight, mostly hind 16.1k / middle 7.9k / front 7.4k leg) |
| LC4 / LPLC2 -> DNp01 direct | 71 / 403 synapses; -> MDN direct: 0 / 0 |
| PVLP141 -> MDN | 34 synapses (2 PVLP141 neurons); PVLP141 -> DNp01: 0 |

Conclusion: **BANC v888 (brain + VNC) confirms FAFB.** There are 0 DNp01 -> MDN synapses, direct or two-hop, in both datasets, so the LIF model's silence toward MDN is a connectome-level absence, not a brain-only-dataset limitation. Instead DNp01 drives GFC3/GFC4 and, directly, TTMn (13 synapses; the tergotrochanteral jump-muscle motor neuron) and PSI (15; annotated 'motor' in BANC, though PSI is classically an interneuron of the giant-fibre pathway), i.e. the take-off pathway, not backward walking. MDN does drive leg motor neurons through interneurons, which is what the backward-walk output would use. Caveat: these are connectivity counts, not function; the path weights are not comparable to the FAFB numbers without the same thresholds. Backward walking after DNp01 is therefore a hybrid design choice, not a connectome-derived one.

### Physics alternatives (5 trials per side, same verified scenario; `outputs/escape/`, `outputs/escape2/`, logs `outputs/escape*_log.txt`)

| group | collisions | mean min clearance | worst | note |
|---|---|---|---|---|
| freeze only (hybrid B) | 0/10 | +0.61 | +0.33 | |
| freeze + backward (earlier default) | 0/10 | +0.88 | +0.33 | 38 deg heading change |
| 90 deg swerve + run (1.0) | 9/10 | -0.74 | -1.90 | pivot then run: still runs toward the threat |
| 180 deg swerve + run (1.0) | 9/10 | -1.11 | -2.07 | turns only 75 deg in 0.5 s |
| 90 deg swerve + run at 1.5 | 8/10 | -0.68 | -2.71 | speed 1.5 is stable (26 vs 18 mm/s, no NaN) but does not fix it |
| jump 2.0 m/s, NO freeze stage (now `jump_fast`, earlier name `jump`) | 0/10 | +2.05 | +1.73 | **4/10 runs crashed the physics (mjWARN_BADQACC) at ~0.7 s**, after the 0.55 s clearance window |
| jump 0.3 m/s, NO freeze stage (earlier name `jump_slow`) | 0/10 | +2.32 | +1.37 | historical; this is the number first quoted, but it had no freeze stage |
| freeze 100 ms + jump 0.3 m/s, 45 deg (earlier default) | 0/10 | +1.77 | +1.24 | `outputs/escape3/`; fly thrown ~40 mm and sliding |
| **freeze 100 ms + stable dash 0.15 m/s, 15 deg, no rotation (default `jump`)** | 0/10 | **+1.63** | +0.67 | `outputs/escape4/`; tilt <= 18 deg, 0 physics errors |

How to read this: backward walking is the best result obtained with the walker itself; the jump rows are not comparable to it (see the warning above). The swerves fail because the walker has a minimum turning radius (3.4) and cannot pivot, so it keeps travelling toward the threat that is ahead of it; faster walking changes little. The dash/jump groups beat the baseline, but they are a physics shortcut: the body velocity is overwritten for 100 ms up and away from the threat (no muscles, no legs, no landing control). 2.0 m/s is about 100x the walking speed and displaces the fly by ~200 mm in an arena where the disc has a 3.6 radius, so that group is not a realistic target; 0.3 m/s at 45 deg threw the fly ~40 mm; the default stable dash (0.15 m/s, 15 deg, no rotation) keeps it upright and within ~17 mm, and still gives +1.63 against +0.88 for backward walking (worst case +0.67 against +0.33). That difference is not significance-tested (10 trials, one scenario), and it is only usable on a robot that can really perform such a dash. Caveats: one frontal scenario, the virtual disc vanishes at 0.55 s (clearance is only measured up to then), no significance testing, jump direction = away from the disc centre (the simulator knows it; a robot would have to estimate it).
