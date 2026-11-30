# flysim: a FlyWire connectome brain for a FlyGym fly

A FlyWire connectome leaky-integrate-and-fire (LIF) brain drives a FlyGym walking fly toward a light (**phototaxis**) and, through an explicit front-end, makes it **freeze** when something looms. This file is the project overview. The short Turkish status summary is `PROJECT_STATE.md`; raw logs, CSVs and the scripts behind every number below are under `outputs/`. `docs/README_latest_experiments_before_restore.md` is the previous README (631 lines: the experiment-by-experiment notes with every table, but with its body duplicated and `PROJECT_STATE.md` pasted into it twice); it is kept verbatim as the detailed experiment log.

## 1. Status

| part | status |
|---|---|
| Phototaxis (W matrix + LIF + ridge decoder; `sim.py`) | works in closed loop (section 5.1); untouched since |
| Looming reflex (radial-opponency front-end + hybrid-B freeze trigger) | **done, chapter closed** (section 4) |
| Simulator collision test | hybrid B 0/10 collisions against 9/10 for the control; detection latency 217 ms (section 5.4) |
| Real-world check | preliminary: iPhone 17, three approach takes, B/H = 5.84x on the cumulative channel (section 5.3) |
| Brain visualizer | `scripts/brain_viz.py` (section 6) |
| Real robot | not yet; next step is the mecanum car |

## 2. Architecture

```
camera / synthetic image
   |-- R1-6 luminance -> edge drive (72 azimuth columns, 5 deg)
   |       -> radial-opponency front-end (flysim/looming_radial.py)
   |            rate channel (LC4-like, 120 ms leaky average)  +  cumulative channel (LPLC2-like, leaky integral, 500 ms)
   |       -> hybrid-B freeze trigger: detect on cumulative, release on rate, re-trigger when the rate confirms
   |
   '-- R7/R8 brightness -> retinotopic bump -> LIF connectome (139,255 neurons, W matrix) -> ridge decoder -> turn
                                                                                              |
arbitration (flysim/sim_hybrid.py):  freeze -> speed 0, phototaxis off;  otherwise  Steering (flysim/control.py) -> leg amplitudes
```

The brain handles phototaxis because that is where the connectome works as a computer; looming goes through an explicit front-end because the same connectome only passes the signal through (section 3.1). LIF settings: v_rest = v_reset = -52, threshold -45, tau 20, dt 1 ms, synaptic gain 0.10, 200 measured steps after 30 warm-up steps. The ridge decoder maps the 1,305 descending-neuron rates to a signed turn (target -sin(bearing)); an MLP memorised noise (held-out R2 about -1 on 60-degree blocks), ridge did not.

## 3. Scientific findings

### 3.1 The connectome is a delayed pass-through for looming, not a computing stage
(original ablation; raw logs in `outputs/ablation`, `outputs/freeze`, `outputs/hybrid`)

In every condition tested, the LIF connectome acted as a delayed pass-through for the looming reflex. With the explicit Reichardt front-end, DNp01 reproduced the front-end's selectivity but fired about 50 ms later than a direct trigger (about 61 ms against 10 ms) and bought about 1 mm less clearance, and a blind timer set to DNp01's median onset did equally well in the clean scenario (0/10 collisions each). Under noise (sigma = 0.2 of peak) plus 5 Hz flicker the connectome amplified the noise (about 270 Hz with no disc, saturating at 650-700 Hz) and its false-positive rate was 24/24 at every threshold, no better than the direct trigger. NMDA integration on DNp01 (16 settings of tau_NMDA = 30-100 ms and g/g_leak = 1-30) produced no operating point with false positives below 0.10 (AUC 0.52-0.62). The 50 ms averaging that does work was first reported as FP 0.00 / detection 0.92, but that was in-sample; on held-out seeds it is FP 0.17 / detection 1.00, so the benchmark is noisier than it first looked. In the closed loop the hybrid gave 0/10 collisions and 0/10 false positives in the clean scenario and 1/10 collisions and 0/10 false positives under the dirty stress, with the threshold calibrated separately for each noise level (a single threshold tuned on the dirty noise floor missed the clean disc entirely).

Literature comparisons made in earlier sessions (Lappalainen, Shiu) were not verified and are not cited.

### 3.2 A fully connectome-based motion pathway (Strategy B) is feasible on paper, not attempted
The matrix contains 6,243 T4 and 6,002 T5 neurons about three synapses from R1-6 and projecting strongly to LPLC2 (about 14k and 22k synapses), but the uniform LIF model lacks the unequal input delays that give T4/T5 direction selectivity. Direction-selective delays in a more detailed neuron model are future work.

### 3.3 The loom -> MDN path exists anatomically and is silent in the LIF model
(`outputs/related_work/exp_mdn*.py`, `.txt`)

W is a signed integer synapse matrix. MDN is 4 neurons (2 per side), all descending. DNp01, DNp02, DNp04 and DNp11 have **no direct synapse onto MDN** (DNp09: 5); the descending neurons that do project to MDN are DNpe023 (617), DNpe022 (214), DNge124 (129), DNa03 (49) and MDN itself (57). Two-hop paths exist from DNp02 (via DNge124, 3,163) and DNp04 (via PVLP141, 723); none from DNp01; DNp11 is net inhibitory (-25,431). **The looming pathway reaches MDN at two hops through a non-descending interneuron, PVLP141: LC4 -> PVLP141 -> MDN (summed path weight 60,633) and LPLC2 -> PVLP141 -> MDN (6,273), all excitatory** (summed path weight about 66.9k: the sum over paths of the product of two synapse counts, not a synapse count; 101 of the 314 LC4/LPLC2 neurons connect to the two PVLP141 neurons, which give each MDN neuron 10-24 synapses).

In the LIF model this path is functionally silent. PVLP141 supplies only 1.6% of MDN's excitatory input (7,447 from 183 neurons) against -4,777 of inhibition from 105 neurons; MDN's baseline rate is 0 Hz; driving LC4 + LPLC2 hard (PVLP141 at 605-985 Hz, DNp01/02/04/11 saturating) leaves MDN at 0-38 Hz, and driving PVLP141 directly to 510-1000 Hz recruits it only to 1-85 Hz, non-monotonically. DNp01 -> MDN is absent, so neither path is functional in the model. Whether the silence comes from the point-neuron LIF simplification (uniform synaptic weights, no dendritic computation, no neuromodulation) or from the real connectivity (a minor excitatory input against strong inhibition) is not settled by our data, and the anatomical path is not evidence of a biological absence. Dendritic computation as a way to recruit it is a hypothesis for future work, not a result. An earlier remark that the missing DNp01 -> MDN link was "biologically correct" is withdrawn.

### 3.4 Related work
"Fly Rig Anatomy" (boat.horse/fly; created 2026-09-12, revised 2026-09-23) is a hobbyist project (unnamed author, text largely AI-written, not peer reviewed): a Strandbeest robot driven by the MaleCNS connectome (166,700 neurons, 25.6 M edges) with the Shiu et al. LIF model. Treat it as weak corroboration, not a citation. Only the first 100k of its 164k characters were read.
- **Agrees with our finding:** under photoreceptor drive "visual projection neurons stayed at 0.9 Hz whatever the image"; they therefore inject at T4/T5, LC4 and LPLC2, the same strategy as ours.
- **Their choices that differ:** angular size to LPLC2 (0.2 mV/deg) and expansion rate to LC4 (0.35 mV/deg/s), each capped at 30 mV (citing Ache et al.; no year on the page); Farnebäck optical flow with a median instead of a mean, a coherence requirement across most of the eye and 120 ms persistence (their mean-based version "fired on a third of all frames"); GPU at about 14 ms per tick against 85 ms on CPU; closed-loop sensory feedback.
- **MDN:** they report that "a two-tick MDN burst at a loom had driven a third of a second of full reverse" and added a readout rule. That is an incident that prompted a rule, not a designed pathway.
- **What we took from it, and what did not transfer** (section 4.3): the separate size and rate channels (the cumulative, LPLC2-like channel wins on our data) and the longer averaging window for the rate channel; the median and the coherence gate did not help in our 1-D columns.
- Our own brain already runs on the GPU (CUDA, about 65-70 ms per 230-step snapshot); the live visualizer is limited by drawing, not by the brain.

## 4. The looming front-end

### 4.1 The legacy front-end and why it was replaced
`flysim/looming.py`: edge drive on 72 azimuth columns -> a bank of 7 outward-oriented opponent Reichardt detectors (centres -90..90 in 30-degree steps) -> M_L + M_R of the best centre -> 50 ms leaky average -> threshold. Its flaw: a translating object moves outward relative to any centre placed upstream of it, and the best-of-bank choice picks that centre, so translation looks like expansion. At matched edge speed and equal contrast, expansion/translation = 0.82-2.5 (mean 1.66; for a translating disc as large as the expanding one it is below 1). On real footage this showed up as false freezes on a moving light and as a lateral hand moving as strongly as an approaching one (section 5.2). `looming.py` is kept unchanged as the reference.

### 4.2 Radial opponency (`flysim/looming_radial.py`)
For each bank centre (every 10 degrees) the net outward flow is summed separately over the columns left and right of the centre; the centre scores only if **both** sides move outward (a "surrounded" centre, LPLC2-style): score = 2 min(max(S_left, 0), max(S_right, 0)) / MREF. Translation drives only one side. On the synthetic test (a disc composited onto a real static clip, through the real camera path, equal contrast and matched edge speed, 12 conditions) the expansion/translation ratio rises from a mean of 1.66 to a mean of 4.88 (minimum 2.95, maximum 7.91); the expansion signal is unchanged and the translation signal falls 2-10x. Self-check: `python -m flysim.looming_radial`.

### 4.3 Channels and what was tried
The radial front-end returns two channels: **rate** (LC4-like, leaky average) and **cumulative** (LPLC2-like, leaky integral of the raw expansion, tau 500 ms). Phone B_med / lateral baseline (webcam B / A in brackets; worst of three takes in the second line):

| signal | B/H phone | worst take | B/A webcam |
|---|---|---|---|
| legacy front-end | 0.77x | 0.57x | 1.78x (webcam, black-paper approaches) |
| radial rate, 50 ms | 3.18x | 2.15x | 4.55x |
| radial rate, 120 ms | 4.38x | 2.98x | 3.86x |
| **radial cumulative** | **5.84x** | **3.12x** | **4.88x** |
| cumulative fed by the 120 ms average | 6.16x | 3.01x | 4.45x |
| combined 0.2 size + 0.35 velocity | 4.02-5.21x | 2.44-3.04x | 4.43-4.53x |

The cumulative channel is best or tied on both sets; the 120 ms average only affects the rate channel (feeding it to the integrator gains 5% on the phone and loses 9% on the webcam, within the noise of three takes). Oracle channels from the segmented paper (true angular size and edge velocity) do worse than the front-end (size 2.19x, velocity 2.4x). The mV gains of the other project were used only as the relative weights 0.2 : 0.35 of channels normalised to their own thresholds.

Tried and dropped (all measured, details in `outputs/camera_real` and `outputs/related_work`):
- **Median pooling** (phone B/H 3.61x, webcam B/A falls from 4.55x to 2.72x) and a **coherence gate** (> 70% of active columns flowing outward: B/H falls to 1.48x and only 2 of 3 takes are detected; all three together 0.99x). In a 1-D column representation a side has about 3 active columns, so the outward fraction is quantised (0.33, 0.5, 0.67, 1.0), and a static scene gives the same fraction as a real approach (0.63 against 0.67); gates of 0.5-0.6 help the phone ratio (3.69x) but lower the webcam B/A (3.9-3.4x).
- **Saturation mask** (zero the edge drive in columns with pixels above 0.95): it made the real moving-light signal larger, not smaller (A 7.2e-3 -> 1.6e-2, M 1.2e-2 -> 1.9e-2), probably because the moving mask boundary reads as motion. Off by default (`replay(..., sat_mask=True)`).
- **Adaptive threshold** (1.3 x the 99th percentile of a 10 s buffer, updated every second): false-freezes on a moving light for the first ~10 s, never decreases, and after a real event stays near its peak. After warm-up it converges to about the motion-inclusive value. Not adopted.
- **Contrast normalisation** (`contrast_normalize=True`, Weber contrast with a luminance floor of 0.03): helps the high-contrast black-paper clips (B x3.1-5.3, lateral x2.5, floors 0.01-0.03 equivalent, floors of 0.05 and above lose the fastest take) but lowers the faint hand-approach signal (B x0.76-0.84, lateral x1.19). Optional, not part of the final trigger.

### 4.4 Hybrid-B freeze trigger (`HybridFreezeTrigger`, default of `sim_hybrid.run_hybrid`)
- **Detect** on the cumulative channel crossing its threshold (best approach/lateral separation).
- **Release** when the rate channel falls below 0.7 x its threshold for 50 ms (after at least 100 ms).
- **Re-trigger** after a release, while the integral is still high, if the rate channel is above its threshold again (the expansion continues).

Why not the literal "cumulative detects, rate releases" (variant A, re-arm only after the integral has decayed)? It shortens freezes but leaves expansion unprotected: on phone B_med_3 it froze for 0.5 s in total while the rate channel was above its threshold for 1.8 s more with the trigger released. A plain cumulative trigger freezes too long (phone: longest 3.8 s against 2.0 s for the rate trigger; synthetic disc 2.7 s against 1.6 s).

| phone B_med_1 / 2 / 3 | longest freeze (s) | total frozen (s) | first freeze after the approach starts |
|---|---|---|---|
| rate (120 ms) | 2.0 / 0.4 / 2.0 | 3.2 / 0.7 / 2.5 | +0.7 / +3.9 / +0.2 s |
| cumulative | 3.8 / 1.0 / 3.8 | 4.5 / 2.4 / 3.8 | +0.7 / +2.8 / +0.2 s |
| hybrid A (literal) | 2.0 / 0.4 / 0.5 | 2.2 / 0.8 / 0.5 | +0.7 / +2.8 / +0.2 s |
| **hybrid B** | **2.0 / 0.4 / 2.0** | **3.2 / 0.8 / 2.5** | **+0.7 / +2.8 / +0.2 s** |

Hybrid B has the separation and the earlier first detection of the cumulative channel (phone B_med_2: first freeze at 4.8 s against 6.0 s for the rate trigger) with the freeze durations of the rate trigger, and no unprotected expansion. `trigger='freeze'` keeps the legacy behaviour for comparison.

### 4.5 Calibration protocol
- **Threshold = 1.3 x the maximum of the smoothed signal over baseline clips**, and it must be calibrated with a **motion baseline** (a static scene plus the kind of motion to ignore, such as a moving light or a lateral sweep), not a static scene alone; otherwise phototaxis motion triggers false freezes. Each channel gets its own threshold. It is per camera and per lighting condition and does not transfer between cameras or between synthetic and real footage (the real moving light drives the legacy front-end about 20x harder than the synthetic one).
- **Synthetic numbers:** static baseline threshold 9.54e-5 -> three false freezes on the moving light (220 of 240 frames); motion-inclusive threshold 8.78e-4 -> none, approach detected at 2.3 s.
- **Field of view:** the pinhole `--hfov` is an estimate. The webcam's 60 degrees was assumed; the iPhone's 67 degrees is specification-based (pinhole geometry from the static clip at 60 cm with an A4 sheet gives 68.2 degrees). Changing it from 65 to 70 degrees moves a single clip's signal by up to +33-42% and the B/H ratio by about 20% (the 5-degree column quantisation makes the dependence uneven), so a ratio resting on a margin below about 2x should not be read as decisive.
- **Phone clips:** iPhone 17, 1080p 60 fps HEVC 10-bit HLG HDR with a rotation flag; `scripts/convert_phone.py` converts to 30 fps, 640x360, 8-bit BT.709 (HLG tone-mapped), using the stored orientation (`-display_rotation 0`; a plain `-noautorotate` keeps the tag and OpenCV then rotates the output). One conversion command for every clip keeps the contrast mapping identical.

## 5. Evidence

### 5.1 Phototaxis (closed loop, vision mode)
Vision mode (rendered eye images -> estimated bearing -> retinotopic bump -> LIF -> ridge decoder -> `Steering`) from a start distance of 5.0 reached the visual stop for all eight start headings tested (`outputs/eval_v_head_*.txt`):

| start heading (deg) | -135 | -90 | -45 | 0 | 45 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|---|
| final distance to the light | 1.25 | 1.21 | 1.19 | 1.20 | 1.16 | 1.25 | 1.25 | 1.12 |
| steps to stop (x1000) | 23.9 | 23.6 | 7.9 | 3.9 | 8.6 | 25.3 | 25.4 | 28.2 |
| bearing error near the target (deg) | 1.4 | 2.9 | 7.8 | 2.5 | 4.4 | 0.9 | 0.8 | 1.2 |
| distance estimate error | 8.8% | 8.4% | 12.0% | 10.0% | 14.1% | 7.1% | 8.0% | 7.5% |

Decoder: the retinotopic gain and snapshot length were swept with block-held-out R2 (`outputs/decoder_sweep.csv`, `scripts/sweep_decoder.py`); gain 12 with 200 steps gives R2 0.84 and the right sign on 94% of held-out bearings (gain below 3 fails). The turn tracks a synthetic moving light with correlation 0.90 and the right sign on 91% of frames (visualizer scene), and 81% / 0.62 on the webcam-style replay.

### 5.2 Synthetic and webcam experiments (`outputs/camera`, `outputs/camera_real`, `outputs/calibration`)
Open-loop replay: a video goes through pinhole -> per-neuron luminance -> edge drive -> front-end -> freeze, and through R7/R8 -> brain -> turn (`python scripts/camera_replay.py --synth`, `python -m flysim.calibration`).
- **Synthetic clips:** static scenes 0 false freezes; approaching object detected (47x the moving-light signal); the moving light false-freezes under the static threshold and not under the motion-inclusive one.
- **Webcam (640x480, 60 degrees assumed), legacy front-end:** the real motion baseline (a flashlight swept around) gave a threshold of 1.6e-2, above the flashlight approach (1.1e-2), so the approach was missed. A clean hand approach in a dark room (1.3e-3 to 2.3e-3) was **weaker than the lateral hand** (4.0e-3), so no threshold separates them. The cause was partly contrast: a synthetic disc composited onto the real wall gives 8.0e-3 when dark (contrast -0.27) and 1.0e-3 when faint (+0.05), which matches the real hand, and a disc entering from below loses another 4-17x.
- **Radial opponency on the same webcam clips:** the moving light falls from 7.2e-3 to 1.07e-3, the lateral hand from 4.0e-3 to 1.47e-3, but the hand approach (6e-4 to 8e-4) stays below both, so radial opponency alone did not rescue low-contrast hand approaches.
- **Black paper on a plain wall (webcam):** approach signals are 6-10x stronger than the hand's. B/A (legacy / radial / radial + contrast normalisation) 1.78x / 4.55x / 18.9x; B/H against a lateral baseline contaminated by an arm 0.59-1.07x / 0.98-2.18x / 1.21-4.58x (averages 0.87x / 1.44x / 2.47x). The webcam lateral clips were not clean (arm in view; elbow arc with the paper's height varying 1.56x and its dark-area fraction varying 129%), which motivated the phone setup.
- **Other webcam results:** running the phototaxis brain every 3rd frame gives 23 ms per frame on average (43 fps) with 70-150 ms spikes; the webcam delivers frames in bursts (read gaps up to 90 ms), so recorder "dropped frame" counts measure read jitter, not frame loss.

### 5.3 Phone validation (`outputs/camera_real/exp_final.py`, `exp_hclean_v2.py`, `exp_batch1.py`)
Setup: a fixed black A4 sheet on a plain wall, the phone moving (a lateral sweep for the baseline, an approach for the B takes), so the whole scene flows. `H_clean_v2` is a valid lateral baseline (dark-area fraction varies 14%, paper height 1.13x, no frame-edge contact, no arm, camera shake 0.1 degrees RMS and uncorrelated with the signal). Smoothed signal maximum, hfov 67:

| clip | legacy | radial rate | radial + norm |
|---|---|---|---|
| C (static) | 7.2e-4 | 2.4e-4 | 1.5e-4 |
| H_clean_v2 (lateral) | 4.2e-3 | 8.7e-4 | 7.6e-4 |
| B_med_1 / 2 / 3 | 3.4e-3 / 2.4e-3 / 3.8e-3 | 3.1e-3 / 1.9e-3 / 3.3e-3 | 2.7e-3 / 1.7e-3 / 3.1e-3 |
| B_med mean / H_clean_v2 | **0.77x** | **3.18x** (worst take 2.15x) | **3.25x** (2.21x) |

With the cumulative channel B_med / H_clean_v2 is **5.84x** (worst take 3.12x) and webcam B / A is 4.88x. With theta = 1.3 x max(C, H_clean_v2) there are no false freezes on C or the baseline, and all three B takes freeze (first freeze 0.7 / 2.8 / 0.2 s after the approach starts for hybrid B); the legacy front-end detects nothing. The ratio holds under the FOV uncertainty (hfov 65 / 70: radial 3.57x / 2.57x, radial + norm 3.27x / 2.89x); only if the baseline's FOV alone were 75-83 degrees (which would need an implausible recording distance) would it fall to 1.6-2.0x.

What it supports: on real footage with a high-contrast object, the radial front-end separates an approach from clean lateral motion by about 3x (5.8x with the cumulative channel) while the legacy front-end cannot (0.77x), and a static scene stays at the noise floor. **This is preliminary support, not full validation.**

Not recorded or unverified on the phone: the moving-light stimulus A (the A separation rests on the webcam: B_avg / A = 4.55-4.88x radial, 18.9x with contrast normalisation, a different camera and scene), B_slow and B_fast (no speed dependence; the baseline's sweep, median 4 / 95th percentile 10 deg/s, does not cover fast approaches). The B_med takes were slower and shorter than planned (paper width 20-23 -> 40-47 degrees, edge speed 1-5 deg/s, never closer than about 41 cm), so they are slow-to-medium. Further limits: three takes, one session, one phone, one paper size and scene, take-to-take spread 22-29%, the baseline recorded in a different session (wall luminance 0.39 against 0.49).

### 5.4 Simulator collision test (`scripts/collision_test.py`, `outputs/hybrid_b/`)
Scenario (reconstructed from the earlier logs; the original script was not saved): fly at (0.5, 0) facing +x, phototaxis in geometric mode; a virtual disc grows from radius 0.3 to 3.6 over 0.5 s and vanishes at 0.55 s, centred at (5.5, +1.5) (L) or (5.5, -1.5) (R); 12,000 physics steps = 1.2 s; collision = minimum clearance < 0, measured from the thorax centre (the body extends beyond it and is not modelled). 5 trials per side. The legacy path reproduces the old logs.

| trigger (10 trials) | collisions | mean min clearance (worst) | first freeze | frozen time | released at |
|---|---|---|---|---|---|
| control (no freeze) | 9 / 10 (L 5/5, R 4/5) | -0.43 (-0.91) | none | none | none |
| freeze (legacy, 50 ms front-end) | 0 / 10 | **+1.52** (+1.46) | 27 ms | 0.64 s | 0.67 s |
| rate (radial, 120 ms) | 0 / 10 | +1.15 (+1.02) | 114 ms | 0.77 s | 0.89 s |
| cumulative | 0 / 10 | +0.58 (+0.32) | 221 ms | 0.98 s, still frozen at the end of the run | not within the run |
| **hybrid B (default)** | **0 / 10** | **+0.61** (+0.37) | **217 ms** | **0.68 s** | **0.90 s** |

Hybrid B avoids every collision, has one freeze per trial and releases 0.35 s after the threat has vanished. **Known limitation, accepted: detection is about 190 ms later than the legacy trigger (217 ms against 27 ms), so the clearance is smaller (+0.61 against +1.52).** Cause (measured on the logged trajectory): the radial channels respond much more weakly than the legacy front-end to a small, distant disc, because both flanks must expand and the signals are smoothed; at t = 0.1 s the rate channel is 0.019 against 0.36 for the legacy signal (about 19x weaker at that instant; at the peak 0.54 against 1.49, about 2.8x). The trade-off: hybrid B separates an approach from lateral motion (5.84x B/H on real footage) but detects later; the legacy trigger detects fast but cannot separate them (0.77x). Latency will be revisited if robot integration shows it is a problem; rate-crossing detection (which would cut latency at some cost in separation) was deliberately not added.

Caveats of this test: the R-side control only grazes the disc (mean clearance -0.05, one trial +0.09), so the mean clearance is a better measure than the collision count; the radial thresholds were set at equal false-positive margin (rate 0.028, cumulative 0.0113; 1.3 x the maximum over a no-threat run at the noise level where the legacy trigger's calibrated threshold equals its theta = 0.05) and other settings would move the latency/clearance trade-off (untested); clean scene only.

## 6. Brain visualizer (`scripts/brain_viz.py`, no physics)
`python scripts/brain_viz.py` opens a live four-panel window (keys L light, B looming disc, S static, Space pause, Q quit); `python scripts/brain_viz.py --record` saves a GIF and an MP4 of each mode plus a still to `outputs/brain_viz/` (older variants in `old_frontend/` and `cum_trigger/`). Options: `--frontend radial|old`, `--trigger hybrid_b|cum|rate`, `--tau-ms 120`, `--hfov 120`, `--photo-every 3`, `--seconds 8`, `--modes LBS`. A synthetic 320x180 scene goes through the same retinotopic maps as the camera replay. Panels: the camera view; per-eye R1-6 and R7/R8 activity (brightness = neurons x activity; the eyes are not cleanly lateralised in this map, so the per-eye readout is nearly symmetric); the last two seconds of the phototaxis turn, the cumulative (solid) and rate (dashed) looming channels, the freeze bar and the DNp01 rate; and the decision (turn arrows, speed bar, FREEZE/GO, and an amber "rate high - waiting to re-trigger" note). The freeze is driven by hybrid B. DNp01 is a readout: the two DNp01 neurons in a second connectome run in which the looming signal drives LC4 + LPLC2 (gain chosen so that DNp01 starts firing at the freeze threshold). The phototaxis run is kept separate from that drive, because sharing one run shifted the decoder output by about -0.5. Checks: moving-light turn vs -sin(true bearing) correlation 0.90, sign correct on 91% of frames; static scene: no freeze and no turn; looming: freeze on 38% of frames, up to 15x the threshold. The live window runs at about 15-18 fps (blitting; the brain adds a 70 ms step every third frame).

## 7. Known limitations
- **Latency:** hybrid-B detection is about 190 ms later than the legacy trigger in the collision test (section 5.4).
- **Thresholds** are per camera, per lighting and per noise level; the FOV is an estimate; ratios resting on a margin below about 2x are not decisive.
- **Real-world evidence is preliminary:** one phone, one session, three approach takes of slow-to-medium speed, no moving light on the phone, no fast or slow approaches, a baseline from a different session; the webcam evidence is indirect.
- **1-D representation:** elevation is collapsed before the detector and the camera covers only 12 to 24 of the 72 azimuth columns; an object partly outside the field of view loses one flank.
- **The LIF model** is a point-neuron model with uniform weights: looming is not computed by the connectome (3.1), the loom -> MDN path is silent (3.3), and Strategy B is not attempted (3.2).
- **Real time:** a brain snapshot takes 65-70 ms (GPU); the live visualizer runs at 15-18 fps.
- **Collision test:** clean scene, one scenario, clearance measured from the thorax centre, weak R-side control.
- **No real robot yet.**

## 8. Reproducing
```
python -m flysim.looming_radial                                   # self-checks (radial front-end, hybrid trigger)
python scripts/collision_test.py --trials 5 --cases control,freeze,hybrid_b   # simulator collision test (about 35 s per trial)
python scripts/brain_viz.py                                       # live visualizer; add --record for GIF/MP4
python scripts/camera_replay.py --synth                           # synthetic camera replay
python -m flysim.calibration --synth                              # static / motion-inclusive / adaptive thresholds
python -m flysim.calibration --real <folder> --hfov 60            # real clips (A, B*, C, M; optional H)
python scripts/convert_phone.py                                   # iPhone .MOV -> analysis mp4 (outputs/camera_real/raw_paper_phone)
python scripts/record_clips.py | record_bh.py | record_paper.py   # webcam recorders (interactive)
python scripts/sweep_decoder.py                                   # retinotopy gain x snapshot-length sweep
```
Layout: `flysim/` (brain, retinotopy, decoder, control, policies, world, sim, sim_hybrid, looming, looming_radial, camera_replay, calibration), `scripts/` (tools above), `outputs/` (raw logs: `ablation`, `freeze`, `hybrid`, `hybrid_b`, `camera`, `camera_real`, `calibration`, `related_work`, `brain_viz`, the vision evaluations), `data/` (FlyWire matrix and annotations), `models/` (decoders), `PROJECT_STATE.md` (Turkish status), `docs/` (earlier README notes). `sim.py`, `flysim/looming.py` and the phototaxis pipeline are intentionally unchanged. The advisor demo package (three demos with a short English/Turkish guide) is in `outputs/demo_for_advisor/`; scripts: `scripts/brain_viz.py`, `scripts/make_demo_video.py`, `scripts/make_flygym_demo.py`.
