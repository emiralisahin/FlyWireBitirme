# flysim: Final state as of 2026-11-30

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

## 2. Status table (same as the README)

| part | status | evidence |
|---|---|---|
| Phototaxis (W matrix + LIF + ridge decoder) | done | closed loop, all 8 start headings reached the stop |
| Hybrid looming reflex (radial front-end + hybrid-B trigger) | done, chapter closed | simulator 0/10, real video B/H 5.84x (preliminary support) |
| Radial opponency | done | synthetic ratio mean 4.88 (legacy 1.66); real phone clips: supported, preliminary |
| Simulator collision test | done | hybrid B 0/10, control 9/10, first freeze 217 ms |
| Brain visualizer + demo package | done | `scripts/brain_viz.py`, `outputs/demo_for_advisor/` |
| Phototaxis on real video | BLOCKED (light detector) | the light detector fires on wall brightness gradients (39-100% of frames) |
| Escape reflex (freeze 100 ms then stable dash 0.15 m/s, default; backward kept) | done (dash = physics shortcut) | 0/10, clearance +1.63 (backward +0.88); BANC: no DNp01 -> MDN (section 11) |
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
- 30 Nov: README and this file were written for the last time; numbers were cross-checked against the CSV/log files.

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
- The phototaxis light detector (a column >= 0.05 brighter than the background) fires falsely on real walls: 39-100% of the frames of the 5 light-free phone clips.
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

## 6. Files and folders

- `flysim/`: brain, retinotopy, decoder, control, policies, world, vision, sim, sim_hybrid, looming (legacy front-end, FROZEN), looming_radial (radial front-end + hybrid trigger), camera_replay, calibration, config.
- `scripts/`: brain_viz, collision_test, make_demo_video, make_flygym_demo, convert_phone, record_clips / record_bh / record_paper, camera_replay, sweep_decoder, probe_* (early).
- `outputs/`: ablation, freeze, hybrid, hybrid_b, camera, camera_real (raw, raw_paper, raw_paper_phone, exp_*.py/.txt/.csv), calibration, related_work, brain_viz, demo_for_advisor (01_synthetic, 02_real_video, 03_flygym, README_DEMO.md, demo_results.txt).
- `data/` (W.npz, annotation files), `models/` (decoder pkl), `docs/` (older README versions), `README.md`, this file.
- Frozen code: `sim.py`, `flysim/looming.py` (never modified); `sim_hybrid.py`, `looming_radial.py`, `brain_viz.py` were frozen for the advisor presentation.

## 7. How to run

- `python -m flysim.looming_radial`: self-check.
- `python scripts/collision_test.py --trials 5 --cases control,freeze,hybrid_b`: collision test (~35 s per trial).
- `python scripts/brain_viz.py`: live visualizer (`--record` for GIF/MP4).
- `python scripts/make_demo_video.py` / `python scripts/make_flygym_demo.py --clips loom,phototaxis,control`: demo 2 / demo 3.
- `python scripts/convert_phone.py`: iPhone .MOV -> analysis mp4 (HLG tone-map, 30 fps, 640x360).
- `python -m flysim.calibration --synth` / `--real <folder> --hfov 60`: threshold calibration.
- `sim_hybrid.run_hybrid(mode, ..., trigger='hybrid_b'|'cumulative'|'rate'|'freeze')`.

## 8. Known limitations

- Latency: hybrid B 217 ms, legacy trigger 27 ms; clearance +0.61 vs +1.52 (accepted).
- Real-world evidence is preliminary: one phone, one session, 3 approaches (slow-to-medium speed, edge speed 1-5 deg/s), no moving light on the phone, baseline from a different session.
- Thresholds are per camera/lighting/noise level; the FOV is an estimate (webcam 60 assumed, iPhone 67 specification-based; 68.2 cross-check).
- The phototaxis light detector cannot be used on real video (the wall-gradient blocker); demo 2 shows the turn as 0.
- 1-D representation: elevation is collapsed, the camera covers 12-24 of the 72 columns; an object partly outside the field of view loses one flank.
- LIF point-neuron model: the connectome does not compute looming, loom -> MDN is silent.
- Collision test: clean scene, one scenario, clearance measured from the thorax centre, weak R-side control (4/5 collisions, mean -0.05); the disc is virtual.
- Real time: snapshot ~64 ms (GPU), visualizer 12-18 fps.

## 9. Next steps

1. Mecanum car integration: live camera -> radial front-end + hybrid-B trigger; latency and threshold calibration to be measured on the robot.
2. Fix the phototaxis light detector (absolute brightness / saturation, or contrast relative to the local background); verify on real video. This is a prerequisite for phototaxis on arbitrary real video.
3. (Optional) If latency is a problem, detection by rate-crossing or a threshold sweep; it gives up some separation.
4. (Optional) Phone clips: moving light (A) and slow/fast approaches (B_slow, B_fast, fast lateral baseline).

## 10. Open questions

- Does the A (moving light) separation hold on the phone too? (Currently webcam only: B_avg/A 4.55-4.88x.)
- Speed dependence: what does the cumulative channel do on slow and fast approaches? A fast lateral baseline is needed.
- Latency reduction: how much separation must be given up, and where does 217 ms go?
- How much do the thresholds change with camera and lighting on the robot; is automatic calibration possible? (The adaptive threshold alone did not solve it.)
- Is the silence of the PVLP141 path in the LIF due to the model simplification or the connectivity?
- The recording distance of H_clean_v2 is unverified (the FOV cross-check depends on it).

## 11. Escape reflex, BANC check, physics alternatives (30 Nov)

### Escape reflex: startle -> stable dash (DEFAULT since 30 Nov; `backward` and `freeze` kept for comparison)

`run_hybrid(..., escape="jump")` in `flysim/sim_hybrid.py` is now the default (the "stable dash"). The first hybrid-B trigger starts a fixed sequence: 100 ms freeze (startle), then for 100 ms the fly body is given a 0.15 m/s velocity, 15 deg above horizontal and away from the threat centre, with its angular velocity set to zero (legs idle), then normal arbitration. Options: `escape="backward"` (100 ms freeze + 500 ms backward walking at -0.5), `escape="freeze"` or `None` (the old freeze-only hybrid B), `"jump_fast"` (2.0 m/s), `"swerve"`, `"swerve90"`, `"swerve90_fast"`.

IMPORTANT: the dash is a physics shortcut, not a muscle model, and FlyGym has no flight: the compiled model has 48 actuators, all leg joints, and no wing joints (the wing meshes are cosmetic, contype 0). The body velocity is overwritten on the free joint for 100 ms; there are no take-off or landing dynamics. History: the first version (0.3 m/s, 45 deg) threw the fly about 40 mm away and kept it sliding; a sweep at 15 deg showed that 0.3 m/s still tilts the thorax 36-40 deg (30-41 mm moved), 0.2 m/s 19-26 deg, 0.15 m/s 13-15 deg (8-9 mm), 0.1 m/s 8 deg (2-5 mm), so 0.15 m/s was chosen (single trials; `tilt_deg` is now a column of the hybrid log). Stable-dash test (`outputs/escape4/`, 5+5 trials): thorax tilt mean max 15.5 deg (worst 18.4), final tilt <= 6.5 deg, largest excursion from the start 17 mm over the 1.2 s run, 0 physics errors. The simulator knows where the threat is; a robot would have to estimate the direction. `scripts/make_flygym_demo.py` has its own copy of the loop; its `loom` clip uses the same dash with a tracking camera and is the primary Demo 3 file `outputs/demo_for_advisor/03_flygym/03a_loom_jump.mp4` (one run: min clearance +2.21, no collision, the fly ends 0.69 from the light; renders are not bit-reproducible, earlier renders of other versions varied by about 0.5). The earlier freeze-only clip is kept as `03a_loom_freeze_only.mp4`.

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
| **freeze + backward (default)** | 0/10 | **+0.88** | +0.33 | 38 deg heading change |
| 90 deg swerve + run (1.0) | 9/10 | -0.74 | -1.90 | pivot then run: still runs toward the threat |
| 180 deg swerve + run (1.0) | 9/10 | -1.11 | -2.07 | turns only 75 deg in 0.5 s |
| 90 deg swerve + run at 1.5 | 8/10 | -0.68 | -2.71 | speed 1.5 is stable (26 vs 18 mm/s, no NaN) but does not fix it |
| jump 2.0 m/s, NO freeze stage (now `jump_fast`, earlier name `jump`) | 0/10 | +2.05 | +1.73 | **4/10 runs crashed the physics (mjWARN_BADQACC) at ~0.7 s**, after the 0.55 s clearance window |
| jump 0.3 m/s, NO freeze stage (earlier name `jump_slow`) | 0/10 | +2.32 | +1.37 | historical; this is the number first quoted, but it had no freeze stage |
| freeze 100 ms + jump 0.3 m/s, 45 deg (earlier default) | 0/10 | +1.77 | +1.24 | `outputs/escape3/`; fly thrown ~40 mm and sliding |
| **freeze 100 ms + stable dash 0.15 m/s, 15 deg, no rotation (default `jump`)** | 0/10 | **+1.63** | +0.67 | `outputs/escape4/`; tilt <= 18 deg, 0 physics errors |

How to read this: backward walking is the best result obtained with the walker itself; the jump rows are not comparable to it (see the warning above). The swerves fail because the walker has a minimum turning radius (3.4) and cannot pivot, so it keeps travelling toward the threat that is ahead of it; faster walking changes little. The dash/jump groups beat the baseline, but they are a physics shortcut: the body velocity is overwritten for 100 ms up and away from the threat (no muscles, no legs, no landing control). 2.0 m/s is about 100x the walking speed and displaces the fly by ~200 mm in an arena where the disc has a 3.6 radius, so that group is not a realistic target; 0.3 m/s at 45 deg threw the fly ~40 mm; the default stable dash (0.15 m/s, 15 deg, no rotation) keeps it upright and within ~17 mm, and still gives +1.63 against +0.88 for backward walking (worst case +0.67 against +0.33). That difference is not significance-tested (10 trials, one scenario), and it is only usable on a robot that can really perform such a dash. Caveats: one frontal scenario, the virtual disc vanishes at 0.55 s (clearance is only measured up to then), no significance testing, jump direction = away from the disc centre (the simulator knows it; a robot would have to estimate it).
