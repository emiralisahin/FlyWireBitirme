# flysim: Final state as of 2026-12-10

This file is the session-resume document: what was done, what was found, what was dropped, how to run it, what comes next.
Details and tables are in `README.md`; raw numbers are under `outputs/` (every number is tied to a file). Older long notes: `docs/README_latest_experiments_before_restore.md`. A Turkish version of this file: `PROJECT_STATE_tr.md`.

## 1. Project overview (same as the README)

flysim connects a leaky-integrate-and-fire (LIF) model of the FlyWire connectome (139,255 neurons) to a FlyGym/MuJoCo walking fly.
The brain steers the fly toward a light (phototaxis).
Looming (an object expanding toward the fly) is handled by an explicit front-end, because the connectome itself only passes the looming signal through with a delay and cannot separate it from noise.
The front-end uses radial opponency, so that sideways motion is not mistaken for approach, and a hybrid trigger that detects on a cumulative channel and releases on a rate channel.
In the simulator the fly avoids every collision of a verified looming test (0/10, against 9/10 without the reflex), at the cost of a 217 ms detection latency.
On real phone footage the front-end separates an approach from sideways motion by about 5.8x; this is preliminary support (one phone, one session, three takes), not a full validation.
There is no real robot yet.
Phototaxis also runs on a live camera (10 Dec): a brightest-region light detector gives the bearing, the connectome gives the turn when its output is decided, and a bearing rule takes over otherwise; in the Demo 5 recording the turn has the right sign on every frame and the connectome decides 62.6% of them.

**Default looming response: Freeze (100 ms startle) followed by Jump (100 ms dash away), then normal arbitration.** `run_hybrid` uses `escape="jump"` unless told otherwise (`flysim/sim_hybrid.py`); the freeze-only behaviour is available via `escape="freeze"` (or `None`) for comparison, but is not the default. The freeze-only numbers quoted in section 11 (hybrid B 0/10, +0.61, 217 ms) are the comparison group; the default Freeze + Jump gives 0/10 with mean clearance +1.63 (the jump is a physics shortcut in FlyGym, see section 11).

## 2. Status table (same as the README)

| part | status | evidence |
|---|---|---|
| Phototaxis (W matrix + LIF + ridge decoder) | done | closed loop, all 8 start headings reached the stop |
| Hybrid looming reflex (radial front-end + hybrid-B trigger) | done, chapter closed | simulator 0/10, real video B/H 5.84x (preliminary support) |
| Radial opponency | done | synthetic ratio mean 4.88 (legacy 1.66); real phone clips: supported, preliminary |
| Simulator collision test | done | hybrid B 0/10, control 9/10, first freeze 217 ms |
| Brain visualizer + demo package | done | `scripts/brain_viz.py`, `outputs/demo_for_advisor/` |
| Phototaxis on a live camera (`scripts/webcam_phototaxis.py`, brightest-region detector + brain / bearing-rule arbitration) | done (10 Dec), chapter closed | detector: 4/4 live tests; Demo 5: 0 wrong-sign frames of 302, brain in control 62.6% (section 14) |
| Escape reflex (freeze 100 ms then stable dash 0.15 m/s, default; backward kept) | done (dash = physics shortcut) | 0/10, clearance +1.63 (backward +0.88); BANC: no DNp01 -> MDN (section 11) |
| Live webcam looming reflex (`scripts/realtime_webcam.py`, synthetic disc overlay on the real iPhone feed, `--synthetic --cam 1`) | done (1 Dec), chapter closed | Stage 1 on iPhone: approach 5/5, lateral 0/5, static 0; demo: 1 fire (section 12) |
| Real robot (mecanum car) | not started | next step |

## 3. What was done (chronological, one line per experiment)

- 22 Nov: the package was made modular (`flysim/`: config, brain, retinotopy, decoder, control, policies, vision, world, sim).
- 22 Nov: ridge decoder + retinotopy gain / snapshot-length sweep, block-held-out R2 (`outputs/decoder_sweep.csv`).
- 22-23 Nov: vision mode (bearing + distance from apparent size), speed law, PD term, escape manoeuvre, evaluation from 8 start headings (`outputs/eval_v_head_*.txt`).
- 29 Nov: descending neurons mapped to cell types; the 10-DN "turning-only" subset failed in closed loop (session note, no file in `outputs/`).
- 29 Nov: looming tested in the connectome (Reichardt front-end -> LC4/LPLC2 -> DNp01), NMDA with 16 settings, noise; result: pass-through (`outputs/ablation`, `freeze`, `hybrid`).
- 29 Nov: hybrid architecture (brain for phototaxis, front-end for looming) and clean/dirty scenario collision tests (`outputs/hybrid`).
- 29 Nov: synthetic camera replay + motion-inclusive threshold (`outputs/camera`, `outputs/calibration`); adaptive threshold tried.
- 29 Nov: webcam tests: hand/flashlight approach, black paper, H_clean (elbow arc), floor sweep, saturation mask, contrast normalization (`outputs/camera_real`).
- 29 Nov: Exp 1 (disc geometry/contrast) and Exp 1b (expansion/translation selectivity): the legacy front-end is not selective.
- 29 Nov: radial opponency designed and tested (`flysim/looming_radial.py`).
- 29 Nov: iPhone 17 setup (fixed paper, moving camera): `H_clean_v2` clean baseline, C, B_med x3 (`outputs/camera_real/raw_paper_phone`).
- 29 Nov: FOV sensitivity and cross-check (`hfov_sensitivity.csv`, `exp_fov_*.txt`).
- 29 Nov: Fly Rig Anatomy comparison: MDN inputs (PVLP141 path), LC4/LPLC2 split, median/coherence/120 ms, combination test (`outputs/related_work`).
- 29 Nov: hybrid-B trigger (`HybridFreezeTrigger`) and `sim_hybrid.run_hybrid(trigger=...)`.
- 29-30 Nov: simulator collision test (50 trials, `outputs/hybrid_b`), latency analysis (`latency_analysis.txt`).
- 29-30 Nov: brain visualizer (`scripts/brain_viz.py`) and the advisor demo package (3 demos, `outputs/demo_for_advisor`).
- 30 Nov: README and this file rewritten; numbers were cross-checked against the CSV/log files.
- 30 Nov: escape reflex (freeze + stable dash, default), BANC check, physics alternatives (`outputs/escape*`, `outputs/banc`; section 11).
- 1 Dec: live webcam looming reflex (`scripts/realtime_webcam.py`, synthetic disc on the iPhone feed; section 12) and the 2.5D brain map in all four demos (`flysim/brain_map.py`; section 13).
- 10 Dec: brightest-region light detector (offline `exp_bright_region`, live `scripts/live_light.py`), wired into phototaxis with a brain / bearing-rule arbitration; Demo 5 (section 14).

## 4. What was found (key results)

- The connectome is a delayed pass-through for looming: DNp01 ~61 ms against 10 ms for a direct trigger; 24/24 false positives under noise; NMDA with 16 settings did not help (AUC 0.52-0.62).
- Strategy B (pure T4/T5): 6,243 T4 + 6,002 T5 are in the matrix, but the uniform LIF has no direction-selective delays; not attempted.
- Loom -> MDN: DNp01/02/04/11 -> MDN is absent; LC4/LPLC2 -> PVLP141 -> MDN exists anatomically (summed path weight ~66.9k, NOT a synapse count) and is silent in the LIF (PVLP141 is 1.6% of MDN's excitatory input, MDN 0-38 Hz). The cause (point-neuron simplification or real connectivity) is unknown. This is NOT evidence of a biological absence; dendritic computation is a future hypothesis, not a result.
- The legacy front-end is not selective: expansion/translation 0.82-2.53 (mean 1.66). Radial: 2.95-7.91 (mean 4.88); the translation signal falls 1.8-6.6x (median 2.9x), the expansion signal is unchanged (0.89-1.07x).
- On real data contrast decides: a faint disc (+0.05) reproduces the real hand's weak response; black paper is 6-10x stronger.
- Phone (preliminary support): B_med / H_clean_v2 = 0.77x legacy, 3.18x radial rate channel, 5.84x cumulative channel (worst take 3.12x); webcam B/A 4.88x.
- Hybrid B: detect on the cumulative channel, release on the rate channel, re-trigger when the rate confirms: unprotected expansion <= 0.03 s, longest freeze 2.0 s.
- Simulator: hybrid B 0/10 collisions (control 9/10), clearance +0.61 (legacy freeze +1.52), first freeze 217 ms (legacy 27 ms).
- Cause of the latency: the radial channels respond weakly to a small, distant disc. Mean over 10 trajectories: at t=0.1 s the legacy signal is 13x the rate channel, at the peak 2.7x; threshold crossings at 28 / 104 / 206 ms (legacy / rate / cumulative).
- The old phototaxis light detector (a column >= 0.05 brighter than the background) fires falsely on real walls: 39-100% of the frames of the 5 light-free phone clips. Replaced on 10 Dec (section 14).
- Brightest-region detector with a 0.9 floor: 0% of light-free frames accepted (webcam and phone clips), the flashlight accepted on every frame where it is in view; live iPhone: 4/4 tests.
- The connectome's turn for a real light is a noisy draw per run (sd about 0.18) and unreliable within about 20 deg (single run 56-76% sign correct there, 96% beyond 20 deg); averaged, gated runs plus a bearing fallback give 0 wrong-sign frames in Demo 5, with the brain in control on 62.6% of frames.
- Phototaxis in closed loop: all 8 start headings stopped (final distance 1.12-1.25); decoder gain 12 / 200 steps: R2 0.84, sign 94%.
- hfov 65-70 degrees: phone B/H radial 3.57x -> 2.57x; worst take 1.69x at 70 degrees (below 2x).

## 5. What was dropped (with reasons)

- median pooling: webcam B/A fell from 4.55x to 2.72x.
- coherence gate (>70%): B/H 1.48x, 2/3 takes; ~3 active columns in 1-D, the outward fraction is quantised, a static scene equals a real approach (0.63 vs 0.67).
- saturation mask: enlarged the real moving-light signal (A 7.2e-3 -> 1.59e-2).
- adaptive threshold: false freezes at cold start, never decreases, stays at 2.9e-2 after an event.
- contrast normalization: helps on black paper, harmful on faint hand clips; optional flag, not in the final trigger; floor 0.03 kept.
- plain cumulative trigger: freeze too long (longest 3.8 s; still frozen at the end of the run in the simulator).
- hybrid A (literal): unprotected expansion (B_med_3: 0.5 s freeze, 1.8 s unprotected).
- detection by rate-crossing: not added (latency/separation trade-off); revisit if latency is a problem on the robot.
- Strategy B and the "10-DN turning" model: not attempted / failed.
- Fixed 0.05 column-contrast light gate: fires on wall gradients (replaced by the brightest-region detector).
- 0.6 absolute light floor: accepted 100% of the frames of two light-free phone clips (the phone's tone mapping puts bright wall spots at 0.67-0.82); 0.9 is used.
- Position smoothing with weight 1 - confidence and a lock-while-confident hold: about 9 frames of lag at a bright light and a frozen circle while the light moves; replaced by weight max(confidence, 0.3) and hold-on-loss.
- Turn confidence from abs(smoothed turn) alone: ignores how many runs are averaged; replaced by a standard-error test.
- Brain-confidence threshold 3.0 (brain share 45% -> 27%) and a 10-deg centre gate (hides the crossing lag instead of removing it): not used; the 5-deg gate plus the same-side filter is.

## 6. Files and folders

- `flysim/`: brain, retinotopy, decoder, control, policies, world, vision, sim, sim_hybrid, looming (legacy front-end, FROZEN), looming_radial (radial front-end + hybrid trigger), camera_replay, calibration, config, brain_map (2.5D brain map), light_detector (real-video light detector).
- `scripts/`: brain_viz, collision_test, make_demo_video, make_flygym_demo, convert_phone, record_clips / record_bh / record_paper, camera_replay, sweep_decoder, realtime_webcam + expansion (+ test_expansion, test_foe, eval_centroid_clips), banc_analysis, live_light, webcam_phototaxis, test_light_phototaxis, probe_* (early).
- `outputs/`: ablation, freeze, hybrid, hybrid_b, camera, camera_real (raw, raw_paper, raw_paper_phone, exp_*.py/.txt/.csv), calibration, related_work, brain_viz, escape / escape2 / escape3 / escape4, banc, realtime_webcam_*.csv, live_light_*.csv, webcam_phototaxis_*.csv, demo_for_advisor (01_synthetic, 02_real_video, 03_flygym, 04_webcam_looming, 05_webcam_phototaxis, README_DEMO.md, demo_results.txt).
- `data/` (W.npz, annotation files), `models/` (decoder pkl), `docs/` (older README versions), `README.md`, this file.
- Frozen code: `sim.py`, `flysim/looming.py` (never modified); `sim_hybrid.py`, `looming_radial.py`, `brain_viz.py` were frozen for the advisor presentation. `flysim/camera_replay.py` got one additive method on 10 Dec (`Phototaxis.turn_at_bearing`); nothing existing was changed.

## 7. How to run

- `python -m flysim.looming_radial`: self-check.
- `python scripts/collision_test.py --trials 5 --cases control,freeze,hybrid_b`: collision test (~35 s per trial).
- `python scripts/brain_viz.py`: live visualizer (`--record` for GIF/MP4).
- `python scripts/make_demo_video.py` / `python scripts/make_flygym_demo.py --clips loom,phototaxis,control`: demo 2 / demo 3.
- `python scripts/convert_phone.py`: iPhone .MOV -> analysis mp4 (HLG tone-map, 30 fps, 640x360).
- `python -m flysim.calibration --synth` / `--real <folder> --hfov 60`: threshold calibration.
- `sim_hybrid.run_hybrid(mode, ..., trigger='hybrid_b'|'cumulative'|'rate'|'freeze')`.
- `python scripts/realtime_webcam.py --cam 1 --synthetic --refractory 1.5`: Demo 4, live looming with a synthetic disc.
- `python -m flysim.light_detector`: detector self-check; `python scripts/test_light_phototaxis.py`: synthetic detector -> brain check.
- `python scripts/live_light.py --cam 1`: live detector only (also `--cam <video>`); `python scripts/webcam_phototaxis.py --cam 1 [--record <mp4>]`: Demo 5.

## 8. Known limitations

- Latency: hybrid B 217 ms, legacy trigger 27 ms; freeze-only clearance +0.61 vs +1.52 for the legacy trigger (accepted); the default freeze + dash gives +1.63 (section 11).
- Real-world evidence is preliminary: one phone, one session, 3 approaches (slow-to-medium speed, edge speed 1-5 deg/s), no moving light on the phone, baseline from a different session.
- Thresholds are per camera/lighting/noise level; the FOV is an estimate (webcam 60 assumed, iPhone 67 specification-based; 68.2 cross-check).
- Phototaxis on real video: see section 14 (open loop; the connectome alone is unreliable within about 20 deg, a bearing fallback decides 37% of the Demo 5 frames; the 0.9 floor comes from one flashlight). Demo 2 (frozen) still uses the old gate and shows the turn as 0.
- 1-D representation: elevation is collapsed, the camera covers 12-24 of the 72 columns; an object partly outside the field of view loses one flank.
- LIF point-neuron model: the connectome does not compute looming, loom -> MDN is silent.
- Collision test: clean scene, one scenario, clearance measured from the thorax centre, weak R-side control (4/5 collisions, mean -0.05); the disc is virtual.
- Real time: snapshot ~64 ms (GPU), visualizer 12-18 fps.
- Live webcam (`scripts/realtime_webcam.py`, 1 Dec): the radial front-end + hybrid-B trigger alone fired on lateral waves and on idle (thresholds from a still scene are ~1.3x the noise floor, and there is no live lateral baseline). It is therefore gated by an optical-flow expansion score (`scripts/expansion.py`: Farneback flow, 8 angular sectors around the motion centroid, gate > 0.35, `--sector-hold 5`). Synthetic test (`scripts/test_expansion.py`): approach +0.98 centred and off-centre, retreat -0.98, lateral/diagonal/static ~0. Offline clips (`scripts/eval_centroid_clips.py`): lateral and moving light stay below 5% of frames above 0.35 at cutoff 1.0; approach scores are weaker (webcam B_slow/B_med +0.44/+0.56, B_fast +0.18, phone approaches +0.23 to +0.31, only 37-72% of the valid frames above 0.35). Live per-phase trigger counts for the locked config were not measured at the time of writing (the later Stage 1 counts are in section 12).
- Live webcam, motion-centroid approach: works with compact looming stimuli (dark objects). An extended arm may not trigger, probable (not verified) reasons: (a) the motion centroid drifts toward the middle of the limb, (b) the hand may fall below the 50-px minimum until close, (c) the expansion signal fragments across sectors. An FOE (focus-of-expansion) variant (`--center foe`) was tested: it solved an elongated synthetic capsule (+1.00 against +0.07) and raised approach scores on the clips, but the fit was accepted on only 8-35% of real webcam frames, lateral frames above 0.35 rose from 0-2% to 9-12% at cutoff 1.0, and in live use it did not trigger on an arm approach and did trigger when still. It is kept as an option, unstable in live testing, not used by default. Compact objects are recommended for demos. Live observations with the locked centroid config (1 Dec, user's hand-held tests, no per-phase counts logged): centred approach triggers; vertical thin rectangle approach triggers; horizontal thin rectangle approach does NOT trigger; approach from the left/right edge does NOT trigger; lateral motion stays silent. So the motion-centroid + 8-sector method works with a roughly centred, compact object, and a vertical orientation works better than a horizontal one in the landscape frame. Suggested explanation (hypothesis, not verified): for a thin horizontal object only 2 of 8 sectors carry flow, and near the frame edge about half the sectors lie outside the frame, so the sector average is noisy / low. Caution: the clean synthetic horizontal capsule scored +1.00 with the centroid method (`scripts/test_foe.py`), so the sector count alone does not explain it; the likely extra factor is that the real flow of the slowly widening edges stays below `--flow-cutoff 1.0` / `--moving-min-px 50` (not measured: the live CSV does not log the moving-pixel count). Demo uses a vertical compact object, centre approach, medium speed. Locked live config: `--center centroid` (default), `--sector-hold 5`, `--flow-cutoff 1.0`, `--moving-min-px 50`, `--sector-threshold 0.35`, `--margin 1.3`, no `--lateral` / `--both`; `--sector-confirm 2`, `--fps 30` and `--disc-fade 0.15` were added later (section 12).

## 9. Next steps

1. Mecanum car integration: live camera -> radial front-end + hybrid-B trigger; latency and threshold calibration to be measured on the robot.
2. Phototaxis light detector: DONE 10 Dec (section 14). Optional follow-ups: test a dim, distant or coloured light against the 0.9 floor; close the loop on the robot (the turn drives the car); retrain the decoder with several noise draws per bearing if the near-centre noise or the 17-23 deg right-side weak spot matters.
3. (Optional) If latency is a problem, detection by rate-crossing or a threshold sweep; it gives up some separation.
4. (Optional) Phone clips: moving light (A) and slow/fast approaches (B_slow, B_fast, fast lateral baseline).

## 10. Open questions

- Does the A (moving light) separation hold on the phone too? (Currently webcam only: B_avg/A 4.55-4.88x.)
- Speed dependence: what does the cumulative channel do on slow and fast approaches? A fast lateral baseline is needed.
- Latency reduction: how much separation must be given up, and where does 217 ms go?
- How much do the thresholds change with camera and lighting on the robot; is automatic calibration possible? (The adaptive threshold alone did not solve it.)
- Is the silence of the PVLP141 path in the LIF due to the model simplification or the connectivity?
- The recording distance of H_clean_v2 is unverified (the FOV cross-check depends on it).
- Is the connectome's near-centre unreliability a decoder property (fixable by retraining on several noise draws) or a limit of the LIF noise itself?

## 11. Escape reflex, BANC check, physics alternatives (30 Nov)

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

## 12. Live webcam looming chapter: CLOSED (1 Dec)

Status: webcam looming reflex DONE. Script: `scripts/realtime_webcam.py` (radial front-end + hybrid-B trigger + optical-flow expansion gate from `scripts/expansion.py`; tests `scripts/test_expansion.py`, `test_foe.py`, `eval_centroid_clips.py`). No phototaxis involved.

- Method (final): synthetic textured black disc composited on the real iPhone camera feed before the pipeline (`--synthetic --cam 1 --refractory 1.5`; keys 1 approach, 2 retreat, 3 lateral, 4 diagonal, 5 static, space repeat, d raw/composited, v slow-mo, q; `--auto-stage1` runs the script unattended). Ground truth per frame is in the CSV (`synthetic_motion`, `disc_radius`, `disc_cx`, `disc_cy`).
- Stage 1 (iPhone, `outputs/realtime_webcam_20261201_190441.csv`): approach 5/5, lateral 0/5, static 0. Sector score approach median +0.98 (96% of frames above 0.35), lateral 0.00 (3%), static 0.00 (0%). Fire about 550 ms after onset (disc radius about 120 of 200 px). Stage 3 demo: 1 fire at t=16.85 s (sector +0.89, cum/th 1.01, rate/th 1.56); clip `outputs/demo_for_advisor/04_webcam_looming/wave_slowmo_191352_trimmed.mp4` (15 s, one green, yellow, red, blue, green sequence).
- Floors required: `--min-cum 3e-5`, `--min-rate 1.2e-4` (defaults). The iPhone still scene calibrates to cum/rate = 0 and, without floors, the hybrid latch stays held (712 of 884 frames in `outputs/realtime_webcam_20261201_185615.csv`) so re-triggers never fire. The demo fired at 1.01x the cum threshold, a thin margin.
- Known limitations: (1) real objects: an extended arm, a thin horizontal rectangle and an edge approach did not trigger in hand-held tests; a vertical compact object approaching the centre did; lateral stayed silent; causes unverified (section 8). The synthetic overlay bypasses this and is a controlled stimulus, not evidence for real objects. (2) Flat disc: `--disc-texture 0` gave 5/5 lateral false fires (one onset-transient frame opens the 5-frame sector hold); texture 30 grey levels (default) did not. (3) The laptop webcam (`--cam 0`) was inconsistent in Stage 1 (5 approach fires but 3 after the disc vanished, cum/th max only 1.2, 1 lateral false fire at sector +0.37); the demo uses `--cam 1` and this was not investigated. (4) FOE variant (`--center foe`): solves an elongated synthetic capsule (+1.00 against +0.07), raises approach scores on clips, but lateral frames above 0.35 rose from 0-2% to 9-12% and it was unstable live; kept as an option, not default. (5) Detection about 550 ms after onset in this stimulus (a 1 s approach); not comparable to the 217 ms simulator figure. (6) The freeze, jump and normal sequence is only an on-screen state machine.
- Demo folder note: `04_webcam_looming/` also holds `wave_slowmo_185213.mp4` (3 fires for one approach) and `wave_slowmo_185640.mp4` (59 s, failed re-triggers), earlier real-object clips kept as history.
- Known calibration sensitivity: the floors (`--min-cum 3e-5`, `--min-rate 1.2e-4`) are absolute numbers, but cum scales with the assumed frame interval, and the approach fires at only 1.1-1.8x the cum threshold (Stage 1, three clean runs on a still scene). A wrong assumed fps (the start-up estimate swung 15-64 fps on a 30 fps camera) moved lateral cum from 2-6x to 56-74x the floor and produced lateral false fires; defaults are now `--fps 30`, `--sector-confirm 2` (sector > 0.35 on 2 consecutive frames; the old 5-frame hold turned the single onset frame of a lateral disc into a gate leak) and `--disc-fade 0.15`. Stage 1 requires a static scene: when the real scene moved, 12-28% of the frames without a disc had sector > 0.35 (0-3% in a still scene) and extra fires appeared; the script prints a scene check.
- Remaining work: (1) real robot / mecanum car (next step, not started); (2) phototaxis light detector on real video (done 10 Dec, section 14); (3) documentation finalization for the advisor.

## 13. 2.5D brain map in all four demos (1 Dec)

`flysim/brain_map.py` replaces the earlier telemetry panels (`flysim/telemetry.py` is deleted). It holds `BrainMap` (the drawing), `EscapeState` (the hybrid arbitration), `BrainReadout` (DNp01 LIF readout) and `glow()` (activity to glow: log10(1 + x / threshold) / log10(21), clipped 0..1).
- Map: a FlyWire cell-body point cloud (`data/coordinates.csv.gz`, one point per neuron, probably the cell-body supervoxel, not arbors; 238,909 rows averaged to 139,255 neurons), frontal view, dorsal up, fly's left on the image left (checked with Kenyon cells against gustatory neurons and the `side` labels), slow yaw wobble and depth shading (2.5D). Silhouette from 40,000 neurons, 5,000 dots, all 104 LC4 (purple rings, large glow), all 210 LPLC2 (magenta filled dots, small glow), both DNp01 (red); an optional zoom inset magnifies the left LC4 / LPLC2 cell-body cluster (they overlap in the main view, the ring / dot split and the inset separate them).
- States: SAFE, FREEZE (100 ms), JUMP (100 ms, escape intent: DNp01 -> TTMn / PSI), RECOVER (1 s after a jump while nothing is frozen). Timings are `ESC_FREEZE_S` and `JUMP_S` read from `flysim/sim_hybrid.py`. `EscapeState` reproduces the `run_hybrid` / `make_flygym_demo` arbitration from the trigger latch (Demos 1, 2, 4) or takes the real `frozen` / `jumping` flags of the loop (Demo 3, so the map is synced with the physics). After the jump the trigger is usually still latched, so the label returns to FREEZE (the simulator also freezes twice); unlike the simulator it re-arms when back to SAFE.
- Wiring: Demo 1 `scripts/brain_viz.py` (third column, DNa01/02 removed completely), Demo 2 `scripts/make_demo_video.py` (4th column), Demo 3 `scripts/make_flygym_demo.py` ([top | side | map], all three clips), Demo 4 `scripts/realtime_webcam.py` (second window "Brain Map", rendered and DNp01-read in background threads; `--no-brain` disables; `--auto-demo` records one approach unattended).
- Honest labelling: LC4 / LPLC2 glow = the Python front-end's rate / cumulative channels (LC4-like, LPLC2-like), not connectome output; the freeze and jump decision comes from the front-end trigger; DNp01 is a LIF readout driven by `lc_i = min(5 * cum / threshold, 12)` into LC4 + LPLC2 and saturates at the 1000 Hz simulation cap; the jump itself is a physics shortcut in FlyGym (the map shows the intent); all neurons of one type glow together (no retinotopic modulation). DNa01 / DNa02 were removed everywhere: they are silent (0.00 Hz) for a light at every bearing -90..+90 deg in this LIF model, and the all-DN left / right mean does not track the bearing either.
- Webcam Stage 1 defaults (`--fps 30`, `--sector-confirm 2`, `--disc-fade 0.15`) and the calibration sensitivity are described at the end of section 12 and in README section 9, item 9.
- Demo 3 numbers (current render, 1 Dec): loom jump min clearance +0.96, first freeze 250 ms, no collision, ends 0.69 from the light; phototaxis ends 0.68 from the light; control collides (-0.97). They vary slightly between renders (the physics is not bit-reproducible): earlier renders +2.21 (30 Nov), +1.93 / 205 ms, +1.71 / 210 ms.
- Known limitation: the DNp01 bar of the webcam brain map (Demo 4) stays low at the jump because the webcam signal only reaches 1.2-1.9x its threshold at the approach fire; the synthetic clips reach about 20,000x and saturate DNp01 at the 1000 Hz simulation cap. Not rescaled.
- Code frozen for the advisor presentation after the commit "Brain map integration + regression fix. All 4 demos complete."

## 14. Phototaxis on a live camera (Demo 5): CLOSED (10 Dec)

Status: done. Code: `flysim/light_detector.py` (detector; self-check `python -m flysim.light_detector`), `scripts/live_light.py` (detector only, live), `scripts/webcam_phototaxis.py` (Demo 5), `scripts/test_light_phototaxis.py` (synthetic end-to-end check), `outputs/camera_real/exp_bright_region.py` / `.txt` (offline detector test). Open loop: the camera is not on a fly, the turn is shown as a command (arrow).

**Detector.** Brightness = max(R, G, B), frame scaled to 320 px wide. The light is the largest 8-connected region within 0.1 of the frame maximum, accepted only if its mean brightness is >= 0.9 (absolute floor). Confidence = (mean - 0.9) / 0.1; the position is smoothed with weight max(confidence, 0.3) (a bright detection is followed fast); when the light is lost the last position is held for 10 frames (HOLD), then NONE. Bearing = pinhole azimuth of the smoothed centroid (+ = left; hfov 67 for the iPhone).
- Why 0.9: offline, the selected region of the light-free clips reaches at most 0.48 on the webcam but up to 0.82 on the phone (a 27-px speck on the wall, a lamp reflection); a 0.6 floor accepted 100% of the frames of phone C and H_clean_v2. The flashlight is 0.98 (webcam clips A and B_old_flashlight: accepted on every frame where it is in view). Live iPhone: wall about 0.70, flashlight 0.95-0.99.
- Live detector test (`outputs/live_light_20261210_104513.csv`, iPhone, 1,628 frames, about 41 fps): static, slow, fast and hand occlusion all pass (occlusion: frames 719-720 HOLD, TRACK again at 721); in a lit room the circle stays on the flashlight. Offline the centroid jitters about 1 px of 320.

**Brain.** The bearing goes through `Phototaxis.turn_at_bearing` (`flysim/camera_replay.py`; `Retinotopy.current`, the decoder's training input) -> LIF -> ridge decoder over all DNs. One brain run is a noisy draw: GPU floating-point rounding changes which neurons spike, so the turn at a fixed bearing has sd about 0.18 (deterministic within one process, different across processes). Brain alone, 8 draws per 1-deg bearing over -33..33 deg:

| abs(bearing) | 1-10 deg | 10-15 | 15-20 | 20-33 |
|---|---|---|---|---|
| single run, sign correct | 76% | 56% | 75% | 96% |
| mean of 8 runs, sign correct | 89% | 70% | 90% | 100% |

Fixed weak spot: a light 17-23 deg to the right gives a mean turn of about -0.05 instead of about +0.3 (seen in every sweep). The old column path (`Phototaxis.turn` on blurred 5-deg columns) performs the same within this noise.

**Turn shown in Demo 5 (arbitration).** Mean of the last 5 brain runs (about 0.5 s at about 11 Hz) whose input bearing is on the light's current side. The brain's turn is used when that mean is at least 2 standard errors from 0 (abs(mean) >= 2 x 0.18 / sqrt(n)) and abs(bearing) >= 5 deg; otherwise the turn is the fallback -sin(bearing) (the decoder's own training target, computed from the detector bearing, NOT from the connectome). Arrow orange = brain, blue = fallback; CSV columns `source`, `brain_conf`, `runs_used` (input_bearing:turn of each run behind the frame).
- Why each rule (live CSVs): `webcam_phototaxis_20261210_111255.csv` (confidence test only): 11 confident wrong-sign brain frames, all at abs(bearing) < 5 deg during centre crossings (inside 5 deg the target, at most 0.087, is below one standard error of the 5-run mean) -> centre gate. `..._111833.csv` (+ centre gate): 2 wrong frames at -7.4 / -9.2 deg, because the window still held runs from before the crossing -> same-side filter. Re-scored on both CSVs: 0 wrong frames, brain share 45% -> 44% (a 10-deg gate also gave 0 there but hides the lag instead of removing it; a confidence threshold of 3.0 cut the brain share to 27%).

**Final Demo 5** (`outputs/demo_for_advisor/05_webcam_phototaxis/demo.mp4`; log `demo_log.csv` = `outputs/webcam_phototaxis_20261210_112204.csv`; iPhone, 15 s, 334 frames, 302 with a bearing, -21.7..+26.5 deg):

| abs(bearing) | 0-5 deg | 5-10 | 10-15 | 15-20 | 20+ | all |
|---|---|---|---|---|---|---|
| frames | 44 | 34 | 44 | 77 | 103 | 302 |
| shown turn, sign correct | 100% | 100% | 100% | 100% | 100% | 100% |
| brain in control | 0% (gated) | 32% | 68% | 81% | 83% | 62.6% |

Sign flips: 5, equal to the 5 centre crossings of the light. Single brain runs in the same recording (brain only, no averaging): sign correct 83% below 10 deg, 78% at 10-20 deg, 97% beyond 20 deg. HOLD and NONE work at the end of the clip (10 HOLD frames, then 32 NONE).

**Synthetic check:** `scripts/test_light_phototaxis.py`: a spot at every 1 deg over -33..33 deg; the detector returns the exact bearing; the mean of 3 brain runs has the right sign for every abs(azimuth) of 25-33 deg.

**Limitations.** (1) Open loop: nothing turns; the closed loop is for the robot. (2) The connectome alone is unreliable within about 20 deg; the fallback is a rule, not the connectome, and decides 37% of the Demo 5 frames; this must be said whenever Demo 5 is shown. (3) The averaging adds about 0.5 s of lag to the turn. (4) The 0.18 noise level was measured on this GPU. (5) The 0.9 floor comes from one kind of light (a flashlight that saturates the camera); a dim, distant or coloured light may fall below it. (6) hfov 67 is assumed for the iPhone. (7) Demo 1 (`brain_viz.py`, frozen) uses the old column path without averaging, so it has the same near-centre noise; Demo 2 (frozen) still uses the old 0.05 gate and shows the turn as 0 (its clips contain no light). (8) The 8/8 FlyGym phototaxis result uses the rendered fly eyes, not this detector, and was not re-run.

## 15. DNa activation diagnostic (10 Dec): STOPPED after Phase 1
Script `scripts/dna_diagnostic.py` (read-only), report `outputs/dna_diagnostic.txt`. Light at +20 and -20 deg, 30 warm-up + 200 LIF steps.

**Result: DNa01 / DNa02 are blocked by net inhibition, not by weak excitation.**
- Model units: a neuron fires 7 mV above rest; each input spike adds 0.1 x synapse count (mV); firing needs a mean input of at least 0.35 mV/step. There is no "threshold 1.0".
- If every excitatory input fired, DNa would get 389-933 mV/step, 55-130x what firing needs. The input that actually arrives is +20 to +67 mV/step excitation against -33 to -92 inhibition (inhibition 1.5-3x excitation), net **-10 to -36 mV/step**.
- With no lower bound on voltage, mean v sinks to -240 to -760 mV. All four DNa: 0 Hz at both bearings.
- Main active inhibitors: LT51, CB0283 (100-600 Hz), PS059 (about 990 Hz, a spike every step), LAL046, and AOTU019.
- AOTU019 fires and is tuned to the light's side (440 vs 295 Hz), but its synapse onto DNa02 is inhibitory and contralateral.
- Most excitatory inputs are silent: DNa03, DNae005, LAL018, AOTU025 (0 Hz). DNp09 is silent; P9 is not in the FlyWire annotations.
- Upstream is alive (AOTU019, TuBu 38-42 Hz, PFN 60-73 Hz, R7/R8 570-620 Hz), so this is not an optic-lobe failure. Rates of 500-1000 Hz show the network runs near saturation, a second limit of the model.

**Why Phase 2 (widen the bump, inject DNp09/P9 current) was not attempted:**
- The input bump is already a Gaussian with sigma 45 deg, about 193 deg wide at 10% of peak (56% of R7/R8 inputs). The planned 10-20 of 72 columns would be narrower. (`bearing_profile` was a camera-path helper and never reached the brain.)
- P9 is not annotated. DNp09 -> DNa02 is 31 and 42 synapses: at most 4.2 mV/step against a 10-36 mV/step shortfall.
- Already tested on 29 Nov: Test B injected current straight into the turning DNs up to 10; DNa01-R stayed at 0, the others reached at most 0.09 spikes/step. Test C (v_floor -70 mV plus W rescaling, ruled out as a cheat) made DNa fire, but a decoder on the 10 turning DNs still failed (R2 < 0), and in closed loop the turning DNs alone steered from 2 of 5 start angles.
- Phase 3 (T4/T5 Reichardt) depended on Phase 2 and was not attempted. No demo was changed.

**Why the ridge decoder still works:** removing the 10 turning DNs (DNa01, DNa02, DNb01, DNb02) leaves the 1,305-DN decoder's R2 unchanged (0.853 vs 0.852). The bearing signal in this model is spread across other descending neurons.

**Interpretation.** The circuit is partly behaving as wired: AOTU019 responds to the light's side and inhibits the opposite DNa02. In the current-based LIF, inhibition has no reversal potential, so it can drive voltage without limit and overwhelms excitation. The most likely cause is this synapse model. As in section 4.4 (MDN), our data cannot rule out that the real connectivity also favours inhibition here, and we did not check how AOTU019 -> DNa02 behaves in real flies.

**Future work.** Conductance-based synapses with an inhibitory reversal potential (for example E_Cl about -70 mV): inhibition then weakens as voltage approaches E_Cl, so excitation can win. A plain voltage floor is not enough (net input stays negative). This means rewriting the LIF integration and re-running the decoder, phototaxis and looming pipelines, so it is not a quick fix.

**One line for the presentation:** "In our model DNa01/02 get plenty of excitation, but the inhibition is 1.5-3 times stronger, and because the synapses are current-based it has no floor and pushes them hundreds of mV below threshold. The bearing signal is spread across other descending neurons, which the decoder reads. Conductance-based synapses are the next step."
