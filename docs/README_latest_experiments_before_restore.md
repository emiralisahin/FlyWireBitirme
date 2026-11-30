# flysim

FlyWire connectome LIF brain driving a FlyGym walking fly toward a light (phototaxis), plus a looming/freeze reflex.

## Limitations and scientific finding

In every condition we tested, the LIF connectome acted as a delayed pass-through for the looming reflex rather than as a computing stage: with the explicit Reichardt front-end, DNp01 reproduced the front-end's selectivity but fired about 50 ms later than a direct trigger (about 61 ms against 10 ms) and bought about 1 mm less clearance, and a blind timer set to DNp01's median onset did equally well in the clean scenario (0/10 collisions each); under noise (sigma = 0.2 of peak) plus 5 Hz flicker the connectome amplified the noise (about 270 Hz with no disc, saturating at 650-700 Hz) and its false-positive rate was 24/24 at every threshold, no better than the direct trigger; and NMDA integration on DNp01 (16 settings of tau_NMDA = 30-100 ms and g/g_leak = 1-30) produced no operating point with false positives below 0.10 (AUC 0.52-0.62). The 50 ms averaging that does work was first reported as FP 0.00 / detection 0.92, but that was in-sample; on held-out seeds it is FP 0.17 / detection 1.00, so the benchmark is noisier than it first looked. A fully connectome-based motion pathway (Strategy B) is anatomically feasible, since the matrix contains 6,243 T4 and 6,002 T5 neurons about three synapses from R1-6 and projecting strongly to LPLC2 (about 14k and 22k synapses), but it was not attempted because the uniform LIF model lacks the unequal input delays that give T4/T5 direction selectivity, so a more detailed neuron model would be needed. The resulting architecture is therefore hybrid: the brain (W matrix, LIF, ridge decoder) handles phototaxis, while looming uses an explicit Reichardt front-end, M_L + M_R, a 50 ms leaky average and a threshold to trigger a freeze that suppresses the phototaxis command; in closed-loop validation this gave 0/10 collisions and 0/10 false positives in the clean collision scenario and 1/10 collisions and 0/10 false positives under the dirty stress, with the threshold calibrated separately for each noise level (a single threshold tuned on the dirty noise floor missed the clean disc entirely), so noise-adaptive gain control remains an open limitation.

## Threshold calibration (camera replay)

**The threshold must be calibrated with a motion baseline (a moving light on a static scene), not only a static scene; otherwise phototaxis motion triggers false freezes.** Procedure (`flysim/calibration.py`): record a 20-30 s clip of the static scene plus a moving bright light, compute the smoothed front-end signal (`M_avg`, first 0.5 s ignored), and set threshold = 1.3 x its maximum (`motion_inclusive_threshold`).

Synthetic clips (`python -m flysim.calibration --synth`, results in `outputs/calibration/`), baseline = 24 s of moving light with seeds different from the test clips:

| threshold | clip A (moving light) | clip B (approaching object) | clip C / Cgray (static) |
|---|---|---|---|
| static baseline, 9.54e-5 | 3 false freezes (220/240 frames) | detected, but first at 1.2 s (noise-level trigger) | 0 / 0 |
| motion-inclusive, 8.78e-4 | 0 | 1 episode at 2.3 s | 0 / 0 |

Adaptive threshold (`AdaptiveThreshold`: max(theta, 1.3 x p99 of the last 10 s), updated every 1 s) was tested and **not adopted** as the default: from a cold start it false-freezes on clip A for the first ~10 s (2 episodes, 5 if frozen samples are excluded from the buffer); on a long warm stream it converges to about 8.3e-4, close to the motion-inclusive value, with no false freezes after warm-up (`outputs/calibration/adaptive_warm_stream.txt`). It never decreases, so after a real event it stays near that event's peak (2.9e-2 after clip B) and would miss a weaker later one. It is only a candidate if warmed up in the target condition and given a decay.

Caveats: the clips are synthetic (sensor noise sigma 0.03 is an assumption); the threshold is still per condition (camera, lighting); no real webcam footage has been tested yet.

## Limitations (looming front-end)

Reichardt correlator fires on all motion, not just radial expansion. Real LPLC2 has radial expansion opponency (Klapoetke et al. 2022; citation not verified here, noted only as a direction). This is the root cause of the moving-light false positive. Fixing it requires either (1) motion-inclusive threshold calibration (adopted), or (2) explicit radial opponency in the front-end (future work).

## Real webcam test (640x480 @ ~30 fps, hfov 60 deg assumed, dark room, single recording session)

Clips in `outputs/camera_real/raw/` (C static, A light moving, B approach, M 25 s motion baseline); results, logs and side-by-side videos in `outputs/camera_real/`; diagnostics in `real_signals.png`, `diag_*`.

| clip | freeze episodes | smoothed signal max | synthetic result |
|---|---|---|---|
| C static | 0 | 6.7e-5 | 0 |
| A moving light | 0 (turns toward the light: sign correct on 84%, corr 0.56 with -sin(azimuth), vs 81% / 0.62 synthetic) | 7.2e-3 | 0 |
| B approach | **0 (expected 1: missed)** | 1.1e-2, at the very end of the clip | 1 episode at 2.3 s |
| M baseline | threshold = 1.3 x max = **1.6e-2** | 1.2e-2 | 8.8e-4 |

What worked: static scene is clean (0 freezes, signal 1e-5 level, below the synthetic noise assumption); phototaxis steers toward a real moving light; the front-end costs about 0.7 ms per frame.

What did not: the real moving light drives the front-end about 20x harder than the synthetic one (1.2e-2 vs 6.8e-4; saturated source, lens flare rays, auto-exposure pumping: mean luminance swings 0.35-0.6 while the light moves), so the motion-inclusive threshold (1.6e-2) ended up above the approach event (1.1e-2) and the freeze never fired. The correlator cannot separate looming from vigorous motion by amplitude alone; this is the radial-opponency limitation above, now observed on real footage. The threshold is not transferable between synthetic and real footage and must be re-calibrated per camera and lighting.

Confounds (do not over-read B): the B clip shows the bright light source (saturated, max luminance 1.0 for the whole clip) with glare, not a clean dark-room hand approach, and the growth happens in the last ~0.5 s, so it is a weak looming test; one take per clip, no repeats; A's ground-truth azimuth is the centroid of saturated pixels.

Timing: average capture rate 29.9-30.2 fps, but `cap.read()` returns frames in bursts (median interval 9-32 ms, worst gap 79-91 ms), so the "dropped frame" counts in `*.capture.json` (45-619) measure read jitter, not sensor frame loss; the saved mp4 has constant spacing, so replay sees uniform dt. Front-end plus phototaxis brain takes 68-70 ms per frame (about 14 fps), so the phototaxis branch is not real-time at 30 fps; the looming reflex alone is.

## Real webcam: threshold options, saturation mask, frame skipping (pre-re-recording, old B clip)

`python -m flysim.calibration --real DIR [--sat-mask] [--photo-every 3] [--theta M_max|M_p95|C+H_max|C_max]` prints every threshold option on every clip, with and without the mask. Optional `H.mp4` (moving hand, no light) enables `C+H_max`; any `B*.mp4` is evaluated as an approach take.

Episodes (A / B-old / C / M) on the current real clips, mask off: `M_max` (1.3 x max, 1.6e-2) 0/0/0/0; `M_p95` (1.3 x p95, 9.1e-3) 0/1/0/5; `C_max` (static only, 8.7e-5) 2/1/0/2. `M_p95` is the only one that catches the old B clip (at 7.74 s, the last 0.4 s, where the signal is 1.14e-2), without false freezes on A or C, but it freezes 5 times on M itself (in-sample by construction) so it will false-freeze on fast light motion. `C_max` false-freezes on any moving light. No option is validated on a clean hand approach yet.

Saturation mask (`replay(..., sat_mask=True)`: edge drive zeroed in azimuth columns with pixels > 0.95, +-1 column): **rejected, off by default.** On real footage it made the moving-light signal larger, not smaller (A 7.2e-3 -> 1.6e-2, M 1.2e-2 -> 1.9e-2; M_max rose to 2.4e-2), and false freezes rose under the lower thresholds (A 0 -> 5 at M_p95). Likely cause (not tested): the moving mask boundary and the zeroed blob interior create sharp column-to-column steps that the correlator reads as motion. C is unchanged (nothing saturated).

Phototaxis frame skipping (`replay(..., photo_every=3)`, turn held between brain updates): mean 23 ms/frame (43 fps average throughput) against 33 ms budget, but frames that run the brain still take 70-150 ms (worst 150 ms including warm-up), so per-frame latency is not real-time; a worker thread for the brain would be needed. Turn on A: 78% sign-correct (82% at every frame, 1 take, not significant); correlation of the two turn traces 0.68 (the brain output is unseeded, so part of that may be run-to-run noise; not checked).

## Real-data evidence on the radial-opponency limitation (status: open, pending clean hand takes)

On real webcam footage the moving light (M, max 1.23e-2) and the approaching bright object (old B, max 1.14e-2) produce front-end signals of the same magnitude. A threshold above M's max (1.6e-2) misses the approach; a threshold below it (M_p95, 9.1e-3) catches the approach but false-freezes on moving light (5 episodes on M itself). On the synthetic clips this did not occur: the moving light peaked at 6.8e-4 against 2.7e-2 for the approach, a 40x gap that one threshold separates. The real light is a worse case because of saturation, flare and auto-exposure pumping, so the real-data overlap is evidence that the correlator cannot separate looming from vigorous motion by amplitude, which is what radial opponency would address.

Caveat: the old B clip is a flashlight with glare, not a clean looming test, and it is a single take. Decision rule for the clean hand takes (no light, dark room; B_slow, B_med, B_fast): if their signal max exceeds the motion-baseline threshold without false freezes on A/C, the motion-inclusive threshold is validated on real data; if not, explicit radial opponency moves from future work to required. Optional baselines: `H.mp4` (hand moving laterally, no light, 25 s fine) enables the `C+H_max` threshold.

Tested and rejected: saturation mask. Known limitation: frames that run the phototaxis brain take 70-150 ms (frame skipping x3 gives 23 ms average, 43 fps, but not per-frame real-time; a worker thread is future work).

## Clean hand-approach takes (dark room, no light source): result

`B_slow` (10 s, approach ~5 s), `B_med` (8 s, ~3 s), `B_fast` (6 s, 1-2 s) and `H` (25 s, hand moving laterally at constant distance). In all three B clips the hand clearly approaches and covers the lens (changed-pixel fraction 0.9 at the end; B_med goes fully black at ~4.3 s). Smoothed front-end signal max: B_slow 1.9e-3, B_med 1.3e-3, B_fast 2.3e-3, against H (lateral hand) 4.0e-3, C 6.7e-5, A 7.2e-3, M 1.2e-2.

Freeze episodes, mask off (A / B_slow / B_med / B_fast / C / H / M): `M_max` (1.6e-2) 0/0/0/0/0/0/0; `M_p95` (9.1e-3) 0/0/0/0/0/0/5; `C+H_max` (5.2e-3) 4/0/0/0/0/0/9. **No threshold catches any clean approach**: the lowest option (5.2e-3) is 2-4x above every B signal, and lowering the threshold below H's own 4.0e-3 would false-freeze on lateral hand motion, which produces a larger signal than the approach. So the failure is not a threshold-calibration problem. By the decision rule above, explicit radial-expansion selectivity moves from optional future work to required, and the earlier detection on the flashlight clip should be read as a response to a saturated light, not as validated looming detection.

(Correction: an earlier version of this paragraph ruled out low contrast from peak edge drive; the controlled test in Experiment 1 below shows contrast is in fact a major factor.) Untested hypotheses: the hand is off-centre, non-circular and enters from below, so it is not the symmetric expanding ring the bank assumes; the camera covers only 12 of 72 azimuth columns (60 deg), so the edges leave the field of view quickly; the 33 ms detector delay is tuned for different edge speeds than a real approach produces. Note that the existing bank already uses outward-oriented opponent detectors, so "adding radial opponency" has to mean something beyond it, to be specified. Single take per speed; one session; one person's hand.

Side note: `cap.read()` burst jitter again inflates the recorder's "dropped" counts (474-1892); real average rate 29.9-30.2 fps. Clips with no bright light skip the phototaxis brain (no blob), so their per-frame cost is not comparable.

## Experiment 1: synthetic disc through the real camera path (`outputs/camera_real/exp1_geometry.py`, `.csv`)

A synthetic disc (hand-sized: radius 10 cm, 0.60 m -> 0.08 m, still for 2 s, then the approach) was composited onto the real static clip C (real wall, real sensor noise) and run through the real path (60 deg, 320x180, same R1-6 mapping, same front-end). Smoothed signal max (real B takes: 1.3e-3 to 2.3e-3; H 4.0e-3; A 7.2e-3; thresholds C+H 5.2e-3, M_p95 9.1e-3, M_max 1.6e-2):

| approach | centre | dark disc, contrast -0.27 | faint disc, contrast +0.05 |
|---|---|---|---|
| fast, 1.5 s | centred | 8.0e-3 | 1.0e-3 |
| fast, 1.5 s | from below (elevation -25 deg) | 4.6e-4 | 2.4e-4 |
| slow, 5 s | centred | 3.2e-3 | 3.8e-4 |
| slow, 5 s | from below | 2.9e-4 | 8.7e-5 |

Reading: (1) the camera path itself is not broken: a centred, high-contrast disc fires, though only moderately (8.0e-3, below the M thresholds; synthetic B reached 2.7e-2 with a different size and trajectory, which was not separated out). (2) Contrast alone reproduces the weak real response: a faint centred disc gives 1.0e-3, in the range of the real B takes (1.3e-3 to 2.3e-3), with no geometry difference; the edge drive is an unnormalised luminance difference, so the response falls steeply with contrast. (3) Entering from below cuts the signal a further 4-17x. The measured real hand-minus-wall luminance is not constant (median +0.10 on B_fast, -0.06 on B_slow, range -0.08 to +0.2); the faint disc used +0.05. Not yet tested: whether the front-end separates expansion from lateral translation at equal contrast, which is the selectivity question behind radial opponency.

## Experiment 1b: expansion vs lateral translation vs static, equal contrast (`outputs/camera_real/exp1b_selectivity.py`, `.csv`)

Same real path as Experiment 1. Matched angular edge speed v: expansion = centred disc, radius 6 -> 40 deg at v; translation = fixed-radius disc moving -25 -> +25 deg at v; static = fixed disc. Signal max after 1 s:

| contrast | v (deg/s) | expansion | translation R=10 deg (ratio) | translation R=20 deg (ratio) | static |
|---|---|---|---|---|---|
| dark -0.27 | 10 | 3.2e-3 | 1.6e-3 (2.0) | 3.4e-3 (0.96) | 1.8e-4 |
| dark -0.27 | 20 | 5.8e-3 | 3.2e-3 (1.8) | 6.4e-3 (0.91) | 1.8e-4 |
| dark -0.27 | 40 | 9.4e-3 | 5.8e-3 (1.6) | 1.15e-2 (0.82) | 1.8e-4 |
| faint +0.05 | 10 | 3.4e-4 | 1.5e-4 (2.2) | 2.2e-4 (1.55) | 1.1e-4 |
| faint +0.05 | 20 | 6.4e-4 | 2.6e-4 (2.5) | 4.1e-4 (1.57) | 1.1e-4 |
| faint +0.05 | 40 | 1.1e-3 | 4.6e-4 (2.4) | 7.7e-4 (1.46) | 1.1e-4 |

Ratio expansion/translation ranges 0.82-2.5 and depends on the translating disc's size; at equal size it is about 1 (dark disc, R=20 deg: translation is larger than expansion). By the pre-agreed rule (ratio < 2) the front-end is **not selective** for expansion. Static control gives only the noise floor (1-2e-4). Signal also scales steeply with contrast (dark vs faint: 10-18x), so a 1-2.5x selectivity is swamped by scene-to-scene contrast differences; contrast normalisation is a separate, still-needed fix but would not by itself create selectivity.

Why (from `looming.py`): `_oriented` gives, for a bank centre c, the signed outward motion of edge energy at every column on both sides of c, pooled; `bank_motion` sums that over each eye's field (MASK L/R are the eye fields, not the sides of c) and takes the best of 7 centres spaced 30 deg. A translating object moves outward relative to any centre placed upstream of it, so the best-of-bank centre makes translation look like expansion. What is missing relative to LPLC2-style radial opponency is the requirement that the centre is *surrounded*: outward motion on BOTH sides of the centre at once.

## Radial-opponency front-end (`flysim/looming_radial.py`, `RadialLoomingFrontEnd`; looming.py untouched)

Per bank centre (every 10 deg), net outward flow is summed separately left and right of the centre; the centre scores 2 x min(max(S_left,0), max(S_right,0)) / MREF, then best centre, 50 ms average, threshold as before. Use with `replay(..., frontend=RadialLoomingFrontEnd)`. Self-check: `python -m flysim.looming_radial`. Scripts and CSVs: `outputs/camera_real/exp_radial*.py|csv`. The `--real` CLI still uses the old front-end.

Experiment 1b (equal contrast, matched edge speed), ratio expansion / translation: old mean 1.66 (0.82-2.5); **radial mean 4.88 (min 2.95, max 7.91)**, all 12 conditions above 2. Expansion signal is unchanged (e.g. 3.05e-3 vs 3.23e-3), translation falls 2-10x; static control is the noise floor (0.7-1.3e-4).

Real clips, smoothed signal max (old -> radial): A 7.2e-3 -> 1.07e-3 (0.15x); H 4.0e-3 -> 1.47e-3 (0.37x); M 1.23e-2 -> 1.66e-3 (0.14x); B_slow 1.95e-3 -> 7.6e-4 (0.39x); B_med 1.33e-3 -> 5.8e-4 (0.43x); B_fast 2.33e-3 -> 6.3e-4 (0.27x); C 6.7e-5 -> 5.1e-5. B stays 11-15x above the static noise floor, but **still below H and A (B/H = 0.39-0.52 radial vs 0.33-0.59 old: no real improvement)**. Recalibrated thresholds (radial): M_max 2.2e-3, M_p95 9.6e-4, C+H_max 1.9e-3. Freeze episodes (A / B_slow / B_med / B_fast / C / H / M): M_max 0/0/0/0/0/0/0; C+H_max 0/0/0/0/0/0/0; M_p95 1/0/0/0/0/7/8. **No threshold detects any clean B take**; the only threshold with zero false freezes (C+H_max) also has zero detections.

Why it does not carry over to real B: on synthetic discs the radial front-end leaves the expansion signal unchanged in every geometry (hand-sized disc from below: 3.7e-4 dark / 2.2e-4 faint, fast; below the residual that real A and H keep after the radial front-end, 1.1e-3 and 1.5e-3). So the selectivity fix removes rigid-translation responses, but (1) the approach signal of a faint, from-below hand is intrinsically small, and (2) real A and H retain residual signal from non-rigid, non-circular motion (blooming light, fingers and arm) that still looks radially consistent. Contrast normalisation (separate experiment, not done yet) addresses the first only if H and A have higher contrast than B; not yet tested.

## Contrast normalisation flag (preview on the existing hand/light clips)

`RadialLoomingFrontEnd(contrast_normalize=True)` divides the edge drive by the local mean luminance (Weber contrast: e x 0.3 / max(local mean over +-2 columns, 0.03), clipped at 1.5); `replay` passes the luminance columns to front-ends that set `wants_lum` (use `functools.partial(RadialLoomingFrontEnd, contrast_normalize=True)`). Self-check: halving the scene brightness shrinks the plain response to 0.25x and the normalised one to 1.00x.

Preview on the existing clips (signal max radial -> radial+norm): A 1.07e-3 -> 1.12e-3; H 1.47e-3 -> 1.75e-3; M 1.66e-3 -> 0.99e-3; B_slow 7.6e-4 -> 6.4e-4; B_med 5.8e-4 -> 4.4e-4; B_fast 6.3e-4 -> 5.1e-4; C 5.1e-5 -> 4.0e-5. **It does not help on these clips**: B falls (0.76-0.84x) while H and A do not, so B/H gets worse. This contradicts the hypothesis that H and A simply have higher contrast than B; the weak hand-approach signal is not (only) a contrast problem on these recordings. Black-paper takes (`scripts/record_paper.py`, `outputs/camera_real/raw_paper/`) are the next test. `outputs/camera_real/exp_contrast_preview.py|csv`.

## Black-paper takes (`raw_paper/`; `outputs/camera_real/exp_paper*.py|csv`, `paper_frames.png`)

Flat black paper (luminance about 0.02 vs wall 0.28), approach takes B_slow/B_med/B_fast and a lateral take H, with C, A, M reused from `raw/`. Frames show fingers beside the paper, the paper starting left of centre in the lower half of the frame, and the head at the right edge; B takes end with the lens covered.

Signal max (old / radial / radial+norm): B_slow 8.7e-3 / 3.3e-3 / 1.0e-2; B_med 1.6e-2 / 7.4e-3 / 3.9e-2; B_fast 1.4e-2 / 3.9e-3 / 1.4e-2; H 1.5e-2 / 3.4e-3 / 8.5e-3; C 6.7e-5 / 5.1e-5 / 4.0e-5; A 7.2e-3 / 1.1e-3 / 1.1e-3; M 1.2e-2 / 1.7e-3 / 9.9e-4. Contrast matters: paper approaches are 6-10x stronger than the hand approaches (old front-end).

Ratios B/H (slow, med, fast): old 0.59, 1.07, 0.95; radial 0.98, 2.18, 1.15 (B_avg/H 1.44); radial+norm 1.21, 4.58, 1.63 (B_avg/H 2.47). B_avg/A: old 1.78; radial 4.55; radial+norm 18.9. So the radial front-end clearly separates approach from the moving light (A) but only marginally from the lateral paper (H), and only one of three takes clears 2x against H.

Freeze episodes with C+H_max (A / C / H / M zero in every case): radial (theta 4.4e-3): B_slow 0, B_med 1, B_fast 0; radial+norm (theta 1.1e-2): B_slow 0, B_med 2, B_fast 1; old (1.9e-2): none. Margin without false freezes exists only in-sample with radial+norm: B_slow 1.04e-2 vs H max 8.5e-3 (a 21% gap), so a 1.3x margin on H already loses B_slow.

Contrast normalisation: on the paper clips it raises B by 3.1-5.3x and H by 2.5x (B/H improves, A and C not hurt: A 1.07e-3 -> 1.12e-3, C 5.1e-5 -> 4.0e-5); on the earlier hand clips it lowers B 0.76-0.84x and raises H 1.19x (hurts). Likely mechanism for the large paper gain (not tested): dark-object Weber contrast with the 0.03 luminance floor gives very high gain at the paper's edges; the result depends on that floor.

Caveat on H: the paper's dark-area fraction in H varies 8x (5th-95th percentile) and grows faster than 0.05/s in 30% of frames, and the radial H peak (9.9 s) coincides with area growth, so H is not a pure constant-depth translation (paper entering the frame, hand-held depth wobble); the B/H ratios therefore understate the front-end's selectivity by an unknown amount. One take per condition, one session, one person.

## Contrast-normalisation floor sweep (paper clips; `outputs/camera_real/exp_floor_sweep.py`, `exp_floor_covered.py`)

Signal max for floors 0.01 / 0.03 / 0.05 / 0.10 (plain radial): B_slow 1.04e-2 / 1.04e-2 / 1.08e-2 / 1.26e-2 (3.3e-3); B_med 3.9e-2 / 3.9e-2 / 4.1e-2 / 4.7e-2 (7.4e-3); B_fast 1.5e-2 / 1.4e-2 / 7.5e-3 / 7.8e-3 (3.9e-3). H (8.5e-3), A (1.1e-3), C (4.0e-5), M (9.9e-4) are identical at every floor (the floor never binds there). Bavg/H: 2.51 / 2.47 / 2.31 / 2.62 (plain 1.44); Bmin/H: 1.22 / 1.21 / 0.88 / 0.91; Bavg/A 17.6-19.9; A/C unchanged (27.9). Floors 0.01 and 0.03 differ by at most 7%; floors >= 0.05 lose B_fast (its peak at 1.86 s needs gain where the local luminance is 0.03-0.05, just before the lens is covered) and push the worst take below H. The overall maximum of every take occurs before the lens is covered (B_slow 4.9 s vs covered from 6.1 s, B_med 2.2 vs 2.5, B_fast 1.9 vs 2.2), so the gain is not driven by covered-lens noise; the covered phase itself carries a residual 3-15e-3 with the low floors. Decision: keep 0.03. Not tested: sensor noise at very low luminance, and dark scenes other than the paper.

## H_clean in isolation (`outputs/camera_real/exp_hclean*.py`, `h_clean_diag.png`)

640x480, 741 frames, 29.6 fps, 25.0 s (worst read gap 357 ms; largest frame-to-frame jump at 17.7 s, not at the signal peak). Signal max (old / radial / radial+norm): 1.08e-2 / 2.31e-3 / 4.54e-3, i.e. 0.73x / 0.68x / 0.53x of the first paper H (1.47e-2 / 3.4e-3 / 8.5e-3); still 2-4x A (1.1e-3) and M (1.7e-3). The paper stays inside the frame (bounding box x 23-302 of 320, y 25-223 of 240; touches an edge in 0% of frames) and the arm is essentially absent (main dark blob = 96% of the dark area, a second sizeable blob in 2% of frames). It is **not** a constant-depth lateral baseline: dark-area fraction 0.067-0.257 (max-min = 129% of the mean, std 26%), paper height (immune to yaw) varies 1.56x, log-area growth std 0.70/s with 39% of frames growing faster than 10%/s, in step with the sweep (the arm pivots, so the paper moves on an arc: nearer on one side, farther on the other). The radial signal correlates weakly with area growth (0.10) and more with lateral speed (0.31), so the response to H_clean is not explained by the expansion it contains. Next H take should slide the paper along a straight guide (e.g. flat along a wall or table edge parallel to the image plane), not pivot at the elbow.

## Sensitivity to the assumed horizontal FOV (`outputs/camera_real/exp_hfov_sensitivity.py`, `hfov_sensitivity.csv`; webcam paper clips, H_clean = first take)

Changing --hfov from 65 to 70 deg changes a single clip's signal max by up to +33% (radial, B_slow) / +42% (radial+norm, B_slow), and B_avg/H_clean from 2.08 to 1.98 (radial) and 4.82 to 5.88 (radial+norm); at 75 deg radial B_avg/H_clean jumps to 3.73 (2.05 at 67 deg). The 5-degree column quantisation makes the dependence non-smooth. A ratio that rests on a margin below about 2x (or about 30%) should therefore not be read as decisive; ratios well above 2x are robust to the FOV uncertainty. Phone FOV used for the phone clips: 67 deg (specification-based estimate, not measured; the video crop depends on stabilisation); report results at 65 / 67 / 70.

## Phone baseline H_clean_v2 (iPhone, fixed paper on the wall, moving camera; `outputs/camera_real/exp_hclean_v2.py`, `h_clean_v2_diag.png`)

The file is HEVC 10-bit HLG HDR, 1920x1080 stored, 60 fps, with a 90-degree rotation flag, although HDR was meant to be off and the clip was described as landscape. The sweep runs along the stored horizontal axis, so the stored orientation was used: converted with `-display_rotation 0` (a plain `-noautorotate` keeps the tag and OpenCV then rotates the output to portrait), HLG tone-mapped to BT.709, 30 fps, 640x360. Original timestamps: 1602 frames, 26.7 s, worst gap 18.3 ms, no stalls.

Signal max, hfov 67 deg (65 / 70 in brackets), old / radial / radial+norm: 4.2e-3 [3.7e-3 / 5.3e-3] / 8.7e-4 [6.6e-4 / 1.25e-3] / 7.6e-4 [6.1e-4 / 1.14e-3], against webcam H_clean 1.08e-2 / 2.31e-3 / 4.54e-3 and webcam old H 1.47e-2 / 3.40e-3 / 8.53e-3 (different camera: indicative only). Clean-baseline checks: dark-area fraction 0.084-0.096 ((max-min)/mean 14%, std/mean 3%), paper height 60-68 px (1.13x), no frame-edge contact (bounding box x 54-253 of 320, y 47-157 of 180): all pass. Shake: residual RMS 0.10 deg (x) / 0.06 deg (y), uncorrelated with the radial signal (r = -0.02); the one visible spike is the phone being stopped at the end of the clip. Radial signal vs |sweep speed|: r = +0.40, i.e. the residual translation response scales with speed.

Caveats: the sweep is slow (median 4, 95th percentile 10 deg/s, 23 deg span, 7 reversals) with a vertical drift of about 10 deg, while edge speeds in the planned approach takes are about 1.3-9 (slow), 2-15 (medium) and 4-32 deg/s (fast; paper 21 cm wide, 60 -> 20 cm), so the baseline covers slow and medium approaches but not fast ones; the radial response grows with speed (Experiment 1b), so a faster clean sweep is needed for B_fast. The remaining phone clips must use the same capture settings and the same conversion command as this one.

## Phone Batch 1: C + B_med_1/2/3 vs H_clean_v2 (`outputs/camera_real/exp_batch1.py`, `batch1_diag.png`, `exp_batch1_*.csv`)

Orientation check: all five .MOV files are stored 1920x1080 HEVC Main 10 HLG at 60 fps; the rotation tag is 0 for C and the B takes and +90 for H_clean_v2 (so H_clean_v2 is NOT stored portrait). The stored frames show the same scene geometry in all clips (paper long side along the stored horizontal, same wall seam and marks), so the tag on H_clean_v2 is spurious and one conversion (`-display_rotation 0`, `scripts/convert_phone.py`) applies to all; effective aspect ratio and FOV match. Remaining differences: H_clean_v2 was a different session (wall luminance 0.39 vs 0.49; wall/paper ratio 24.7x vs 13.8-17.7x) and the paper subtends 18-19 deg there vs 20-47 deg in the B takes.

Signal max, hfov 67 (old / radial / radial+norm): C 7.2e-4 / 2.4e-4 / 1.5e-4; B_med_1 3.4e-3 / 3.1e-3 / 2.7e-3; B_med_2 2.4e-3 / 1.9e-3 / 1.7e-3; B_med_3 3.8e-3 / 3.3e-3 / 3.1e-3; H_clean_v2 4.2e-3 / 8.7e-4 / 7.6e-4. B_med mean +- std (n=3): radial 2.77e-3 +- 7.9e-4 (CV 28%), radial+norm 2.48e-3 +- 7.1e-4 (CV 29%). Ratio B_med mean / H_clean_v2: old 0.77x (fails), **radial 3.18x, radial+norm 3.25x**; at hfov 65 / 70: radial 3.57x / 2.57x, radial+norm 3.27x / 2.89x; worst single take at 67: 2.15x / 2.21x (at hfov 70 radial the worst take falls to 1.69x). With theta = 1.3 x max(C, H_clean_v2) (radial 1.1e-3, radial+norm 9.9e-4): no freeze on C or H_clean_v2; all three B takes freeze (B_med_1 first at 2.1-2.6 s, B_med_3 at 1.5-2.1 s, B_med_2 only at 7.5 s), as several short episodes (0.1-0.7 s) because the signal hovers near the threshold. The old front-end detects nothing.

Geometry: the takes are slower and shorter-range than the planned medium approach: paper width grows 23 -> 47, 20 -> 40, 20 -> 45 deg (roughly 84 -> 41 cm for a 29.7 cm side), one-edge speed median 1-2 / 95th percentile 2-5 deg/s, no edge contact; dark fraction 0.11-0.14 -> 0.41-0.56. These edge speeds are below the baseline's sweep (median 4 / 95th percentile 10 deg/s) and the paper is larger (conservative for the contrast and speed, favourable on size). Limits: three takes from one session, one phone, fixed paper and moving camera (the whole scene expands, not only the paper), A not yet recorded, B_slow and B_fast not yet recorded.

FOV cross-check between H_clean_v2 and the other phone clips (`exp_fov_crosscheck.py`, `exp_fov_bound.py`): the paper is 36.6% of the 320-px frame width in C, 29.7-34.4% at the start of the B_med takes and 27.8% in H_clean_v2. If C was 60 cm from an A4 sheet (29.7 cm wide, landscape), the pinhole geometry gives hfov = 68.2 deg, consistent with the 65-70 deg estimate (an A4 side of 21 cm would give 51 deg, not plausible). With the same FOV, H_clean_v2 would have been about 81 cm away (1.31x C's distance); at 40 cm it would need an impossible 106 deg, at 60 cm about 83 deg. The recording distance of H_clean_v2 is unconfirmed. If the true FOV of H_clean_v2 were wider than that of the B takes, B_med/H_clean_v2 would fall (radial / radial+norm): 3.2x / 3.2x for 61 deg, 2.7x / 2.6x at 67.4, 2.0x / 1.8x at 75, 2.0x / 1.6x at 83 deg.

## Real-world validation (summary of the camera work)

**Setup.** iPhone 17 main camera, 1080p 60 fps HEVC HLG HDR, converted with `scripts/convert_phone.py` (stored orientation, HLG tone-mapped, 30 fps, 640x360), assumed hfov 67 deg (spec-based; pinhole geometry from C at 60 cm with an A4 sheet gives 68 deg). A fixed black A4 sheet on a plain wall; the camera moves (lateral sweep for the baseline, approach for the B takes), so the whole scene flows, not only the paper. Clips: `H_clean_v2` (lateral baseline), `C` (static), `B_med_1/2/3` (approach). Scripts: `outputs/camera_real/exp_final.py` (this table), `exp_batch1.py`, `exp_hclean_v2.py`.

**H_clean_v2 is a valid lateral baseline:** dark-area fraction varies 14% ((max-min)/mean), paper height 1.13x, no frame-edge contact, no arm in view, camera shake 0.1 deg RMS and uncorrelated with the signal (r = -0.02).

| smoothed signal max, hfov 67 | old | radial | radial+norm |
|---|---|---|---|
| C (static) | 7.2e-4 | 2.4e-4 | 1.5e-4 |
| H_clean_v2 (lateral) | 4.2e-3 | 8.7e-4 | 7.6e-4 |
| B_med_1 / 2 / 3 | 3.4e-3 / 2.4e-3 / 3.8e-3 | 3.1e-3 / 1.9e-3 / 3.3e-3 | 2.7e-3 / 1.7e-3 / 3.1e-3 |
| B_med mean +- std (CV) | 3.2e-3 +- 7.2e-4 (22%) | 2.8e-3 +- 7.9e-4 (28%) | 2.5e-3 +- 7.1e-4 (29%) |
| B_med mean / H_clean_v2 | 0.77x | **3.18x** | **3.25x** |
| worst take / H_clean_v2 | 0.57x | 2.15x | 2.21x |
| H_clean_v2 / C | 5.8x | 3.6x | 5.1x |

With theta = 1.3 x max(C, H_clean_v2) (radial+norm 9.9e-4, radial 1.1e-3): C and H_clean_v2 give no freeze; all three B takes freeze with either radial front-end (radial+norm: first freeze 0.9 / 5.5 / 1.3 s after the approach starts for takes 3 / 2 / 1; take 2 only at 7.5 s, near the end of the clip), as 1-7 short episodes each (0.1-0.7 s; 0.3-1.9 s frozen in total), because the signal hovers around the threshold. The old front-end detects nothing (B_med / H_clean_v2 = 0.77x). Sensitivity to the assumed FOV (all clips at the same hfov 65 / 70): mean ratio 3.57x / 2.57x (radial), 3.27x / 2.89x (radial+norm); if H_clean_v2 alone had a wider FOV than the B takes (75 / 83 deg, which would need an unconfirmed, implausible recording distance), radial falls to 2.0x / 2.0x and radial+norm to 1.8x / 1.6x.

**What this supports.** On real footage with a high-contrast object, the radial front-end responds to an approach about 3x more than to the clean lateral baseline, and the old front-end cannot separate them (0.77x). Static scenes stay at the noise floor (no false freeze on C). This is preliminary support, not full validation.

**Not recorded / unverified on the phone:** the moving-light stimulus A (no A/B separation on the phone), B_slow and B_fast (no speed dependence; the baseline's sweep, median 4 / 95th percentile 10 deg/s, also does not cover fast approaches). The B_med takes were slower and shorter than the planned medium approach (paper width 20-23 -> 40-47 deg; one-edge speed median 1-2, 95th percentile 2-5 deg/s; the paper never got closer than about 41 cm), so they are best described as slow-to-medium. **Indirect evidence from the webcam:** with the same front-end code (hfov 60 assumed), radial+norm gave B_avg / A = 18.9 (plain radial 4.55) for black-paper approaches against a moving flashlight, and a ratio of 2.47 (radial 1.44) against a lateral baseline that was contaminated by an arm; different camera, scene, lighting and object distances, so it is supporting, not equivalent, evidence. Synthetic Experiment 1b (rigid discs through the real camera path) gave expansion/translation ratios of 2.95-7.9 at 10-40 deg/s.

**Limitations.** One camera, one session, one paper size and scene, three takes with a take-to-take spread of 22-29%; H_clean_v2 was recorded in a different session from C and the B takes (wall luminance 0.39 vs 0.49, paper 18-19 deg vs 20-47 deg wide, recording distance unconfirmed); the freeze trigger fires in fragments and, for one take, late; the FOV is an estimate. Full validation (several speeds, a moving light on the phone, more takes and sessions, a speed-matched baseline) is future work.


# FlyWire Connectome + FlyGym Projesi — Durum Özeti

## Proje Amacı
FlyWire connectome + LIF beynini FlyGym sineğine bağlayarak otonom davranış 
geliştirmek: fototaksi (ışığa gitme) + looming (üzerine gelen nesneden kaçma).

## Mevcut Durum (Özet)
- Fototaksi: ✅ Çalışıyor (beyin + W matrisi, sim.py dokunulmamış)
- Looming (hibrit): ✅ Çalışıyor (Direct front-end + 50ms averaging → freeze, 
  beyin fototaksi için)
- Radial opponency (sentetik): ✅ Mükemmel (ratio 4.85-7.91)
- Radial opponency (gerçek, orta hız): ✅ Destekleniyor (B_med = 3.2× H, 
  iPhone 17, temiz baseline)
- Gerçek robot: ❌ Henüz yok

## Dosya Yapısı
- sim.py: Fototaksi (dokunulmamış, korunuyor)
- flysim/looming.py: Front-end + 50ms avg + threshold + kalibrasyon
- flysim/sim_hybrid.py: run_hybrid() — arbitration (freeze > phototaxis)
- flysim/looming_radial.py: RadialLoomingFrontEnd (radial opponency)
- flysim/camera_replay.py: Kamera replay testi (offline video)
- scripts/record_paper.py: Kağıt kayıt script'i (H_clean, B_slow/med/fast)
- scripts/record_bh.py: B/H kayıt script'i
- scripts/record_clips.py: Genel klip kayıt script'i
- README.md: Bilimsel bulgular + sınırlamalar + real-world validation
- outputs/camera_real/: Tüm deneysel çıktılar (CSV, plot, video)

## Bilimsel Bulgular (README'de detaylı)

### 1. Pass-Through Bulgusu (Kesin)
- LIF connectome looming için gecikmeli pass-through
- Clean senaryo: DNp01 = Timer 65ms (p=0.71), 0/10 çarpışma
- Dirty senaryo: DNp01 daha kötü (noise amplify, 270 Hz no-disc)
- NMDA 16 setting: hepsi başarısız (saturation, 269-360 Hz)
- Literatürle uyumlu: Lappalainen et al. 2024, Shiu et al. 2024
  (ama alıntılar doğrulanmadı, README'de yok)

### 2. T4/T5 W Matrisinde Var Ama...
- 6243 T4, 6002 T5 nöron
- R1-6 → T4/T5 (3 hop), T4/T5 → LPLC2 (14k-22k sinaps)
- Ama uniform LIF'te direction-selective delay yok
- Strategy B (saf connectome) anatomik olarak mümkün ama başarısız beklenir

### 3. MDN (Geri Yürüme) Bağlantısı Yok
- DNp01 → MDN: 0 sinaps (1-hop ve 2-hop)
- MDN tonik ateşleme: 84-156 Hz (uyaran yokken)
- Biyolojik doğru (Sen et al. 2019, Cande et al. 2018)
- Freeze doğru karar

### 4. Radial Opponency (Sentetik)
- Ratio 4.85-7.91 (10-40°/s, dark ve faint contrast)
- Algoritma: her iki tarafta dışa akış (min(max(L,0), max(R,0)))
- Daha ince merkez aralığı (10°)

### 5. Radial Opponency (Gerçek, iPhone 17)
- Setup: siyah kağıt duvara bantlı, telefon kitap üzerinde kameraya doğru it
- H_clean_v2: temiz baseline (14% dark-area, 1.13× height, 0 edge contact)
- B_med: 3.18× (radial), 3.25× (radial+norm) H'ye göre
- C: 0 false freeze
- Old front-end: 0.77× (ayırt edemiyor)
- Sınırlama: 3 take, 1 seans, slow-to-medium hız, A kaydedilmedi

## Kamera Replay Sonuçları
- Sentetik: statik 0 FP, looming 0/1, fototaksi %81
- Gerçek webcam: C ve A temiz, B (flashlight yaklaşımı) başarısız
- Gerçek telefon: C, H_clean_v2, B_med ×3 temiz (yukarıda)

## Hibrit Model (Ana Pipeline)
- Looming: Direct front-end M_L + M_R, 50ms leaky avg, threshold → freeze
- Freeze: speed=0, phototaxis iptal
- Phototaxis: beyin (W matrisi + ridge decoder)
- Threshold: per-condition kalibrasyon gerekli (bilinen sınırlama)
- Motion-inclusive eşik (8.78e-4): hareketli ışık false positive çözüldü

## Önemli Kararlar
- Pass-through bulgusu kabul edildi, hibrit model uygulandı
- Strategy B (saf T4/T5) future work olarak belgelendi
- Alıntılar README'ye eklenmedi (doğrulanmadı)
- Threshold per-condition kalibrasyon bilinen sınırlama
- Motion-inclusive eşik adopt edildi (statik + hareket baseline)

## Sıradaki Adımlar (Yol Haritası)
1. README finalize (yapıldı)
2. Robot entegrasyonu (mecanum araba / drone)
3. (Opsiyonel) A ayrımı + hız testi (telefonda)
4. (Gelecek) Direction-selective delays (saf connectome)

## Teknik Detaylar
- Seed yok (FlyGym reset random), doğal spread 11,100-16,900 step
- iPhone 17: 1× lens, 1080p, HDR (tone-mapped), 60fps → 30fps convert
- ffmpeg: venv_flygym/Lib/site-packages/imageio_ffmpeg/binaries/
- H_clean_v2: 1920×1080 landscape, 89px paper width (H), 117px (C at 60cm)
- Freeze: ~600ms, onset 25ms (clean) / 105ms (dirty)
- Clean: 0/10 çarpışma, dirty σ=0.2: 1/10 çarpışma, 0 FP



## Limitations and scientific finding

In every condition we tested, the LIF connectome acted as a delayed pass-through for the looming reflex rather than as a computing stage: with the explicit Reichardt front-end, DNp01 reproduced the front-end's selectivity but fired about 50 ms later than a direct trigger (about 61 ms against 10 ms) and bought about 1 mm less clearance, and a blind timer set to DNp01's median onset did equally well in the clean scenario (0/10 collisions each); under noise (sigma = 0.2 of peak) plus 5 Hz flicker the connectome amplified the noise (about 270 Hz with no disc, saturating at 650-700 Hz) and its false-positive rate was 24/24 at every threshold, no better than the direct trigger; and NMDA integration on DNp01 (16 settings of tau_NMDA = 30-100 ms and g/g_leak = 1-30) produced no operating point with false positives below 0.10 (AUC 0.52-0.62). The 50 ms averaging that does work was first reported as FP 0.00 / detection 0.92, but that was in-sample; on held-out seeds it is FP 0.17 / detection 1.00, so the benchmark is noisier than it first looked. A fully connectome-based motion pathway (Strategy B) is anatomically feasible, since the matrix contains 6,243 T4 and 6,002 T5 neurons about three synapses from R1-6 and projecting strongly to LPLC2 (about 14k and 22k synapses), but it was not attempted because the uniform LIF model lacks the unequal input delays that give T4/T5 direction selectivity, so a more detailed neuron model would be needed. The resulting architecture is therefore hybrid: the brain (W matrix, LIF, ridge decoder) handles phototaxis, while looming uses an explicit Reichardt front-end, M_L + M_R, a 50 ms leaky average and a threshold to trigger a freeze that suppresses the phototaxis command; in closed-loop validation this gave 0/10 collisions and 0/10 false positives in the clean collision scenario and 1/10 collisions and 0/10 false positives under the dirty stress, with the threshold calibrated separately for each noise level (a single threshold tuned on the dirty noise floor missed the clean disc entirely), so noise-adaptive gain control remains an open limitation.

## Threshold calibration (camera replay)

**The threshold must be calibrated with a motion baseline (a moving light on a static scene), not only a static scene; otherwise phototaxis motion triggers false freezes.** Procedure (`flysim/calibration.py`): record a 20-30 s clip of the static scene plus a moving bright light, compute the smoothed front-end signal (`M_avg`, first 0.5 s ignored), and set threshold = 1.3 x its maximum (`motion_inclusive_threshold`).

Synthetic clips (`python -m flysim.calibration --synth`, results in `outputs/calibration/`), baseline = 24 s of moving light with seeds different from the test clips:

| threshold | clip A (moving light) | clip B (approaching object) | clip C / Cgray (static) |
|---|---|---|---|
| static baseline, 9.54e-5 | 3 false freezes (220/240 frames) | detected, but first at 1.2 s (noise-level trigger) | 0 / 0 |
| motion-inclusive, 8.78e-4 | 0 | 1 episode at 2.3 s | 0 / 0 |

Adaptive threshold (`AdaptiveThreshold`: max(theta, 1.3 x p99 of the last 10 s), updated every 1 s) was tested and **not adopted** as the default: from a cold start it false-freezes on clip A for the first ~10 s (2 episodes, 5 if frozen samples are excluded from the buffer); on a long warm stream it converges to about 8.3e-4, close to the motion-inclusive value, with no false freezes after warm-up (`outputs/calibration/adaptive_warm_stream.txt`). It never decreases, so after a real event it stays near that event's peak (2.9e-2 after clip B) and would miss a weaker later one. It is only a candidate if warmed up in the target condition and given a decay.

Caveats: the clips are synthetic (sensor noise sigma 0.03 is an assumption); the threshold is still per condition (camera, lighting); no real webcam footage has been tested yet.

## Limitations (looming front-end)

Reichardt correlator fires on all motion, not just radial expansion. Real LPLC2 has radial expansion opponency (Klapoetke et al. 2022; citation not verified here, noted only as a direction). This is the root cause of the moving-light false positive. Fixing it requires either (1) motion-inclusive threshold calibration (adopted), or (2) explicit radial opponency in the front-end (future work).

## Real webcam test (640x480 @ ~30 fps, hfov 60 deg assumed, dark room, single recording session)

Clips in `outputs/camera_real/raw/` (C static, A light moving, B approach, M 25 s motion baseline); results, logs and side-by-side videos in `outputs/camera_real/`; diagnostics in `real_signals.png`, `diag_*`.

| clip | freeze episodes | smoothed signal max | synthetic result |
|---|---|---|---|
| C static | 0 | 6.7e-5 | 0 |
| A moving light | 0 (turns toward the light: sign correct on 84%, corr 0.56 with -sin(azimuth), vs 81% / 0.62 synthetic) | 7.2e-3 | 0 |
| B approach | **0 (expected 1: missed)** | 1.1e-2, at the very end of the clip | 1 episode at 2.3 s |
| M baseline | threshold = 1.3 x max = **1.6e-2** | 1.2e-2 | 8.8e-4 |

What worked: static scene is clean (0 freezes, signal 1e-5 level, below the synthetic noise assumption); phototaxis steers toward a real moving light; the front-end costs about 0.7 ms per frame.

What did not: the real moving light drives the front-end about 20x harder than the synthetic one (1.2e-2 vs 6.8e-4; saturated source, lens flare rays, auto-exposure pumping: mean luminance swings 0.35-0.6 while the light moves), so the motion-inclusive threshold (1.6e-2) ended up above the approach event (1.1e-2) and the freeze never fired. The correlator cannot separate looming from vigorous motion by amplitude alone; this is the radial-opponency limitation above, now observed on real footage. The threshold is not transferable between synthetic and real footage and must be re-calibrated per camera and lighting.

Confounds (do not over-read B): the B clip shows the bright light source (saturated, max luminance 1.0 for the whole clip) with glare, not a clean dark-room hand approach, and the growth happens in the last ~0.5 s, so it is a weak looming test; one take per clip, no repeats; A's ground-truth azimuth is the centroid of saturated pixels.

Timing: average capture rate 29.9-30.2 fps, but `cap.read()` returns frames in bursts (median interval 9-32 ms, worst gap 79-91 ms), so the "dropped frame" counts in `*.capture.json` (45-619) measure read jitter, not sensor frame loss; the saved mp4 has constant spacing, so replay sees uniform dt. Front-end plus phototaxis brain takes 68-70 ms per frame (about 14 fps), so the phototaxis branch is not real-time at 30 fps; the looming reflex alone is.

## Real webcam: threshold options, saturation mask, frame skipping (pre-re-recording, old B clip)

`python -m flysim.calibration --real DIR [--sat-mask] [--photo-every 3] [--theta M_max|M_p95|C+H_max|C_max]` prints every threshold option on every clip, with and without the mask. Optional `H.mp4` (moving hand, no light) enables `C+H_max`; any `B*.mp4` is evaluated as an approach take.

Episodes (A / B-old / C / M) on the current real clips, mask off: `M_max` (1.3 x max, 1.6e-2) 0/0/0/0; `M_p95` (1.3 x p95, 9.1e-3) 0/1/0/5; `C_max` (static only, 8.7e-5) 2/1/0/2. `M_p95` is the only one that catches the old B clip (at 7.74 s, the last 0.4 s, where the signal is 1.14e-2), without false freezes on A or C, but it freezes 5 times on M itself (in-sample by construction) so it will false-freeze on fast light motion. `C_max` false-freezes on any moving light. No option is validated on a clean hand approach yet.

Saturation mask (`replay(..., sat_mask=True)`: edge drive zeroed in azimuth columns with pixels > 0.95, +-1 column): **rejected, off by default.** On real footage it made the moving-light signal larger, not smaller (A 7.2e-3 -> 1.6e-2, M 1.2e-2 -> 1.9e-2; M_max rose to 2.4e-2), and false freezes rose under the lower thresholds (A 0 -> 5 at M_p95). Likely cause (not tested): the moving mask boundary and the zeroed blob interior create sharp column-to-column steps that the correlator reads as motion. C is unchanged (nothing saturated).

Phototaxis frame skipping (`replay(..., photo_every=3)`, turn held between brain updates): mean 23 ms/frame (43 fps average throughput) against 33 ms budget, but frames that run the brain still take 70-150 ms (worst 150 ms including warm-up), so per-frame latency is not real-time; a worker thread for the brain would be needed. Turn on A: 78% sign-correct (82% at every frame, 1 take, not significant); correlation of the two turn traces 0.68 (the brain output is unseeded, so part of that may be run-to-run noise; not checked).

## Real-data evidence on the radial-opponency limitation (status: open, pending clean hand takes)

On real webcam footage the moving light (M, max 1.23e-2) and the approaching bright object (old B, max 1.14e-2) produce front-end signals of the same magnitude. A threshold above M's max (1.6e-2) misses the approach; a threshold below it (M_p95, 9.1e-3) catches the approach but false-freezes on moving light (5 episodes on M itself). On the synthetic clips this did not occur: the moving light peaked at 6.8e-4 against 2.7e-2 for the approach, a 40x gap that one threshold separates. The real light is a worse case because of saturation, flare and auto-exposure pumping, so the real-data overlap is evidence that the correlator cannot separate looming from vigorous motion by amplitude, which is what radial opponency would address.

Caveat: the old B clip is a flashlight with glare, not a clean looming test, and it is a single take. Decision rule for the clean hand takes (no light, dark room; B_slow, B_med, B_fast): if their signal max exceeds the motion-baseline threshold without false freezes on A/C, the motion-inclusive threshold is validated on real data; if not, explicit radial opponency moves from future work to required. Optional baselines: `H.mp4` (hand moving laterally, no light, 25 s fine) enables the `C+H_max` threshold.

Tested and rejected: saturation mask. Known limitation: frames that run the phototaxis brain take 70-150 ms (frame skipping x3 gives 23 ms average, 43 fps, but not per-frame real-time; a worker thread is future work).

## Clean hand-approach takes (dark room, no light source): result

`B_slow` (10 s, approach ~5 s), `B_med` (8 s, ~3 s), `B_fast` (6 s, 1-2 s) and `H` (25 s, hand moving laterally at constant distance). In all three B clips the hand clearly approaches and covers the lens (changed-pixel fraction 0.9 at the end; B_med goes fully black at ~4.3 s). Smoothed front-end signal max: B_slow 1.9e-3, B_med 1.3e-3, B_fast 2.3e-3, against H (lateral hand) 4.0e-3, C 6.7e-5, A 7.2e-3, M 1.2e-2.

Freeze episodes, mask off (A / B_slow / B_med / B_fast / C / H / M): `M_max` (1.6e-2) 0/0/0/0/0/0/0; `M_p95` (9.1e-3) 0/0/0/0/0/0/5; `C+H_max` (5.2e-3) 4/0/0/0/0/0/9. **No threshold catches any clean approach**: the lowest option (5.2e-3) is 2-4x above every B signal, and lowering the threshold below H's own 4.0e-3 would false-freeze on lateral hand motion, which produces a larger signal than the approach. So the failure is not a threshold-calibration problem. By the decision rule above, explicit radial-expansion selectivity moves from optional future work to required, and the earlier detection on the flashlight clip should be read as a response to a saturated light, not as validated looming detection.

(Correction: an earlier version of this paragraph ruled out low contrast from peak edge drive; the controlled test in Experiment 1 below shows contrast is in fact a major factor.) Untested hypotheses: the hand is off-centre, non-circular and enters from below, so it is not the symmetric expanding ring the bank assumes; the camera covers only 12 of 72 azimuth columns (60 deg), so the edges leave the field of view quickly; the 33 ms detector delay is tuned for different edge speeds than a real approach produces. Note that the existing bank already uses outward-oriented opponent detectors, so "adding radial opponency" has to mean something beyond it, to be specified. Single take per speed; one session; one person's hand.

Side note: `cap.read()` burst jitter again inflates the recorder's "dropped" counts (474-1892); real average rate 29.9-30.2 fps. Clips with no bright light skip the phototaxis brain (no blob), so their per-frame cost is not comparable.

## Experiment 1: synthetic disc through the real camera path (`outputs/camera_real/exp1_geometry.py`, `.csv`)

A synthetic disc (hand-sized: radius 10 cm, 0.60 m -> 0.08 m, still for 2 s, then the approach) was composited onto the real static clip C (real wall, real sensor noise) and run through the real path (60 deg, 320x180, same R1-6 mapping, same front-end). Smoothed signal max (real B takes: 1.3e-3 to 2.3e-3; H 4.0e-3; A 7.2e-3; thresholds C+H 5.2e-3, M_p95 9.1e-3, M_max 1.6e-2):

| approach | centre | dark disc, contrast -0.27 | faint disc, contrast +0.05 |
|---|---|---|---|
| fast, 1.5 s | centred | 8.0e-3 | 1.0e-3 |
| fast, 1.5 s | from below (elevation -25 deg) | 4.6e-4 | 2.4e-4 |
| slow, 5 s | centred | 3.2e-3 | 3.8e-4 |
| slow, 5 s | from below | 2.9e-4 | 8.7e-5 |

Reading: (1) the camera path itself is not broken: a centred, high-contrast disc fires, though only moderately (8.0e-3, below the M thresholds; synthetic B reached 2.7e-2 with a different size and trajectory, which was not separated out). (2) Contrast alone reproduces the weak real response: a faint centred disc gives 1.0e-3, in the range of the real B takes (1.3e-3 to 2.3e-3), with no geometry difference; the edge drive is an unnormalised luminance difference, so the response falls steeply with contrast. (3) Entering from below cuts the signal a further 4-17x. The measured real hand-minus-wall luminance is not constant (median +0.10 on B_fast, -0.06 on B_slow, range -0.08 to +0.2); the faint disc used +0.05. Not yet tested: whether the front-end separates expansion from lateral translation at equal contrast, which is the selectivity question behind radial opponency.

## Experiment 1b: expansion vs lateral translation vs static, equal contrast (`outputs/camera_real/exp1b_selectivity.py`, `.csv`)

Same real path as Experiment 1. Matched angular edge speed v: expansion = centred disc, radius 6 -> 40 deg at v; translation = fixed-radius disc moving -25 -> +25 deg at v; static = fixed disc. Signal max after 1 s:

| contrast | v (deg/s) | expansion | translation R=10 deg (ratio) | translation R=20 deg (ratio) | static |
|---|---|---|---|---|---|
| dark -0.27 | 10 | 3.2e-3 | 1.6e-3 (2.0) | 3.4e-3 (0.96) | 1.8e-4 |
| dark -0.27 | 20 | 5.8e-3 | 3.2e-3 (1.8) | 6.4e-3 (0.91) | 1.8e-4 |
| dark -0.27 | 40 | 9.4e-3 | 5.8e-3 (1.6) | 1.15e-2 (0.82) | 1.8e-4 |
| faint +0.05 | 10 | 3.4e-4 | 1.5e-4 (2.2) | 2.2e-4 (1.55) | 1.1e-4 |
| faint +0.05 | 20 | 6.4e-4 | 2.6e-4 (2.5) | 4.1e-4 (1.57) | 1.1e-4 |
| faint +0.05 | 40 | 1.1e-3 | 4.6e-4 (2.4) | 7.7e-4 (1.46) | 1.1e-4 |

Ratio expansion/translation ranges 0.82-2.5 and depends on the translating disc's size; at equal size it is about 1 (dark disc, R=20 deg: translation is larger than expansion). By the pre-agreed rule (ratio < 2) the front-end is **not selective** for expansion. Static control gives only the noise floor (1-2e-4). Signal also scales steeply with contrast (dark vs faint: 10-18x), so a 1-2.5x selectivity is swamped by scene-to-scene contrast differences; contrast normalisation is a separate, still-needed fix but would not by itself create selectivity.

Why (from `looming.py`): `_oriented` gives, for a bank centre c, the signed outward motion of edge energy at every column on both sides of c, pooled; `bank_motion` sums that over each eye's field (MASK L/R are the eye fields, not the sides of c) and takes the best of 7 centres spaced 30 deg. A translating object moves outward relative to any centre placed upstream of it, so the best-of-bank centre makes translation look like expansion. What is missing relative to LPLC2-style radial opponency is the requirement that the centre is *surrounded*: outward motion on BOTH sides of the centre at once.

## Radial-opponency front-end (`flysim/looming_radial.py`, `RadialLoomingFrontEnd`; looming.py untouched)

Per bank centre (every 10 deg), net outward flow is summed separately left and right of the centre; the centre scores 2 x min(max(S_left,0), max(S_right,0)) / MREF, then best centre, 50 ms average, threshold as before. Use with `replay(..., frontend=RadialLoomingFrontEnd)`. Self-check: `python -m flysim.looming_radial`. Scripts and CSVs: `outputs/camera_real/exp_radial*.py|csv`. The `--real` CLI still uses the old front-end.

Experiment 1b (equal contrast, matched edge speed), ratio expansion / translation: old mean 1.66 (0.82-2.5); **radial mean 4.88 (min 2.95, max 7.91)**, all 12 conditions above 2. Expansion signal is unchanged (e.g. 3.05e-3 vs 3.23e-3), translation falls 2-10x; static control is the noise floor (0.7-1.3e-4).

Real clips, smoothed signal max (old -> radial): A 7.2e-3 -> 1.07e-3 (0.15x); H 4.0e-3 -> 1.47e-3 (0.37x); M 1.23e-2 -> 1.66e-3 (0.14x); B_slow 1.95e-3 -> 7.6e-4 (0.39x); B_med 1.33e-3 -> 5.8e-4 (0.43x); B_fast 2.33e-3 -> 6.3e-4 (0.27x); C 6.7e-5 -> 5.1e-5. B stays 11-15x above the static noise floor, but **still below H and A (B/H = 0.39-0.52 radial vs 0.33-0.59 old: no real improvement)**. Recalibrated thresholds (radial): M_max 2.2e-3, M_p95 9.6e-4, C+H_max 1.9e-3. Freeze episodes (A / B_slow / B_med / B_fast / C / H / M): M_max 0/0/0/0/0/0/0; C+H_max 0/0/0/0/0/0/0; M_p95 1/0/0/0/0/7/8. **No threshold detects any clean B take**; the only threshold with zero false freezes (C+H_max) also has zero detections.

Why it does not carry over to real B: on synthetic discs the radial front-end leaves the expansion signal unchanged in every geometry (hand-sized disc from below: 3.7e-4 dark / 2.2e-4 faint, fast; below the residual that real A and H keep after the radial front-end, 1.1e-3 and 1.5e-3). So the selectivity fix removes rigid-translation responses, but (1) the approach signal of a faint, from-below hand is intrinsically small, and (2) real A and H retain residual signal from non-rigid, non-circular motion (blooming light, fingers and arm) that still looks radially consistent. Contrast normalisation (separate experiment, not done yet) addresses the first only if H and A have higher contrast than B; not yet tested.

## Contrast normalisation flag (preview on the existing hand/light clips)

`RadialLoomingFrontEnd(contrast_normalize=True)` divides the edge drive by the local mean luminance (Weber contrast: e x 0.3 / max(local mean over +-2 columns, 0.03), clipped at 1.5); `replay` passes the luminance columns to front-ends that set `wants_lum` (use `functools.partial(RadialLoomingFrontEnd, contrast_normalize=True)`). Self-check: halving the scene brightness shrinks the plain response to 0.25x and the normalised one to 1.00x.

Preview on the existing clips (signal max radial -> radial+norm): A 1.07e-3 -> 1.12e-3; H 1.47e-3 -> 1.75e-3; M 1.66e-3 -> 0.99e-3; B_slow 7.6e-4 -> 6.4e-4; B_med 5.8e-4 -> 4.4e-4; B_fast 6.3e-4 -> 5.1e-4; C 5.1e-5 -> 4.0e-5. **It does not help on these clips**: B falls (0.76-0.84x) while H and A do not, so B/H gets worse. This contradicts the hypothesis that H and A simply have higher contrast than B; the weak hand-approach signal is not (only) a contrast problem on these recordings. Black-paper takes (`scripts/record_paper.py`, `outputs/camera_real/raw_paper/`) are the next test. `outputs/camera_real/exp_contrast_preview.py|csv`.

## Black-paper takes (`raw_paper/`; `outputs/camera_real/exp_paper*.py|csv`, `paper_frames.png`)

Flat black paper (luminance about 0.02 vs wall 0.28), approach takes B_slow/B_med/B_fast and a lateral take H, with C, A, M reused from `raw/`. Frames show fingers beside the paper, the paper starting left of centre in the lower half of the frame, and the head at the right edge; B takes end with the lens covered.

Signal max (old / radial / radial+norm): B_slow 8.7e-3 / 3.3e-3 / 1.0e-2; B_med 1.6e-2 / 7.4e-3 / 3.9e-2; B_fast 1.4e-2 / 3.9e-3 / 1.4e-2; H 1.5e-2 / 3.4e-3 / 8.5e-3; C 6.7e-5 / 5.1e-5 / 4.0e-5; A 7.2e-3 / 1.1e-3 / 1.1e-3; M 1.2e-2 / 1.7e-3 / 9.9e-4. Contrast matters: paper approaches are 6-10x stronger than the hand approaches (old front-end).

Ratios B/H (slow, med, fast): old 0.59, 1.07, 0.95; radial 0.98, 2.18, 1.15 (B_avg/H 1.44); radial+norm 1.21, 4.58, 1.63 (B_avg/H 2.47). B_avg/A: old 1.78; radial 4.55; radial+norm 18.9. So the radial front-end clearly separates approach from the moving light (A) but only marginally from the lateral paper (H), and only one of three takes clears 2x against H.

Freeze episodes with C+H_max (A / C / H / M zero in every case): radial (theta 4.4e-3): B_slow 0, B_med 1, B_fast 0; radial+norm (theta 1.1e-2): B_slow 0, B_med 2, B_fast 1; old (1.9e-2): none. Margin without false freezes exists only in-sample with radial+norm: B_slow 1.04e-2 vs H max 8.5e-3 (a 21% gap), so a 1.3x margin on H already loses B_slow.

Contrast normalisation: on the paper clips it raises B by 3.1-5.3x and H by 2.5x (B/H improves, A and C not hurt: A 1.07e-3 -> 1.12e-3, C 5.1e-5 -> 4.0e-5); on the earlier hand clips it lowers B 0.76-0.84x and raises H 1.19x (hurts). Likely mechanism for the large paper gain (not tested): dark-object Weber contrast with the 0.03 luminance floor gives very high gain at the paper's edges; the result depends on that floor.

Caveat on H: the paper's dark-area fraction in H varies 8x (5th-95th percentile) and grows faster than 0.05/s in 30% of frames, and the radial H peak (9.9 s) coincides with area growth, so H is not a pure constant-depth translation (paper entering the frame, hand-held depth wobble); the B/H ratios therefore understate the front-end's selectivity by an unknown amount. One take per condition, one session, one person.

## Contrast-normalisation floor sweep (paper clips; `outputs/camera_real/exp_floor_sweep.py`, `exp_floor_covered.py`)

Signal max for floors 0.01 / 0.03 / 0.05 / 0.10 (plain radial): B_slow 1.04e-2 / 1.04e-2 / 1.08e-2 / 1.26e-2 (3.3e-3); B_med 3.9e-2 / 3.9e-2 / 4.1e-2 / 4.7e-2 (7.4e-3); B_fast 1.5e-2 / 1.4e-2 / 7.5e-3 / 7.8e-3 (3.9e-3). H (8.5e-3), A (1.1e-3), C (4.0e-5), M (9.9e-4) are identical at every floor (the floor never binds there). Bavg/H: 2.51 / 2.47 / 2.31 / 2.62 (plain 1.44); Bmin/H: 1.22 / 1.21 / 0.88 / 0.91; Bavg/A 17.6-19.9; A/C unchanged (27.9). Floors 0.01 and 0.03 differ by at most 7%; floors >= 0.05 lose B_fast (its peak at 1.86 s needs gain where the local luminance is 0.03-0.05, just before the lens is covered) and push the worst take below H. The overall maximum of every take occurs before the lens is covered (B_slow 4.9 s vs covered from 6.1 s, B_med 2.2 vs 2.5, B_fast 1.9 vs 2.2), so the gain is not driven by covered-lens noise; the covered phase itself carries a residual 3-15e-3 with the low floors. Decision: keep 0.03. Not tested: sensor noise at very low luminance, and dark scenes other than the paper.

## H_clean in isolation (`outputs/camera_real/exp_hclean*.py`, `h_clean_diag.png`)

640x480, 741 frames, 29.6 fps, 25.0 s (worst read gap 357 ms; largest frame-to-frame jump at 17.7 s, not at the signal peak). Signal max (old / radial / radial+norm): 1.08e-2 / 2.31e-3 / 4.54e-3, i.e. 0.73x / 0.68x / 0.53x of the first paper H (1.47e-2 / 3.4e-3 / 8.5e-3); still 2-4x A (1.1e-3) and M (1.7e-3). The paper stays inside the frame (bounding box x 23-302 of 320, y 25-223 of 240; touches an edge in 0% of frames) and the arm is essentially absent (main dark blob = 96% of the dark area, a second sizeable blob in 2% of frames). It is **not** a constant-depth lateral baseline: dark-area fraction 0.067-0.257 (max-min = 129% of the mean, std 26%), paper height (immune to yaw) varies 1.56x, log-area growth std 0.70/s with 39% of frames growing faster than 10%/s, in step with the sweep (the arm pivots, so the paper moves on an arc: nearer on one side, farther on the other). The radial signal correlates weakly with area growth (0.10) and more with lateral speed (0.31), so the response to H_clean is not explained by the expansion it contains. Next H take should slide the paper along a straight guide (e.g. flat along a wall or table edge parallel to the image plane), not pivot at the elbow.

## Sensitivity to the assumed horizontal FOV (`outputs/camera_real/exp_hfov_sensitivity.py`, `hfov_sensitivity.csv`; webcam paper clips, H_clean = first take)

Changing --hfov from 65 to 70 deg changes a single clip's signal max by up to +33% (radial, B_slow) / +42% (radial+norm, B_slow), and B_avg/H_clean from 2.08 to 1.98 (radial) and 4.82 to 5.88 (radial+norm); at 75 deg radial B_avg/H_clean jumps to 3.73 (2.05 at 67 deg). The 5-degree column quantisation makes the dependence non-smooth. A ratio that rests on a margin below about 2x (or about 30%) should therefore not be read as decisive; ratios well above 2x are robust to the FOV uncertainty. Phone FOV used for the phone clips: 67 deg (specification-based estimate, not measured; the video crop depends on stabilisation); report results at 65 / 67 / 70.

## Phone baseline H_clean_v2 (iPhone, fixed paper on the wall, moving camera; `outputs/camera_real/exp_hclean_v2.py`, `h_clean_v2_diag.png`)

The file is HEVC 10-bit HLG HDR, 1920x1080 stored, 60 fps, with a 90-degree rotation flag, although HDR was meant to be off and the clip was described as landscape. The sweep runs along the stored horizontal axis, so the stored orientation was used: converted with `-display_rotation 0` (a plain `-noautorotate` keeps the tag and OpenCV then rotates the output to portrait), HLG tone-mapped to BT.709, 30 fps, 640x360. Original timestamps: 1602 frames, 26.7 s, worst gap 18.3 ms, no stalls.

Signal max, hfov 67 deg (65 / 70 in brackets), old / radial / radial+norm: 4.2e-3 [3.7e-3 / 5.3e-3] / 8.7e-4 [6.6e-4 / 1.25e-3] / 7.6e-4 [6.1e-4 / 1.14e-3], against webcam H_clean 1.08e-2 / 2.31e-3 / 4.54e-3 and webcam old H 1.47e-2 / 3.40e-3 / 8.53e-3 (different camera: indicative only). Clean-baseline checks: dark-area fraction 0.084-0.096 ((max-min)/mean 14%, std/mean 3%), paper height 60-68 px (1.13x), no frame-edge contact (bounding box x 54-253 of 320, y 47-157 of 180): all pass. Shake: residual RMS 0.10 deg (x) / 0.06 deg (y), uncorrelated with the radial signal (r = -0.02); the one visible spike is the phone being stopped at the end of the clip. Radial signal vs |sweep speed|: r = +0.40, i.e. the residual translation response scales with speed.

Caveats: the sweep is slow (median 4, 95th percentile 10 deg/s, 23 deg span, 7 reversals) with a vertical drift of about 10 deg, while edge speeds in the planned approach takes are about 1.3-9 (slow), 2-15 (medium) and 4-32 deg/s (fast; paper 21 cm wide, 60 -> 20 cm), so the baseline covers slow and medium approaches but not fast ones; the radial response grows with speed (Experiment 1b), so a faster clean sweep is needed for B_fast. The remaining phone clips must use the same capture settings and the same conversion command as this one.

## Phone Batch 1: C + B_med_1/2/3 vs H_clean_v2 (`outputs/camera_real/exp_batch1.py`, `batch1_diag.png`, `exp_batch1_*.csv`)

Orientation check: all five .MOV files are stored 1920x1080 HEVC Main 10 HLG at 60 fps; the rotation tag is 0 for C and the B takes and +90 for H_clean_v2 (so H_clean_v2 is NOT stored portrait). The stored frames show the same scene geometry in all clips (paper long side along the stored horizontal, same wall seam and marks), so the tag on H_clean_v2 is spurious and one conversion (`-display_rotation 0`, `scripts/convert_phone.py`) applies to all; effective aspect ratio and FOV match. Remaining differences: H_clean_v2 was a different session (wall luminance 0.39 vs 0.49; wall/paper ratio 24.7x vs 13.8-17.7x) and the paper subtends 18-19 deg there vs 20-47 deg in the B takes.

Signal max, hfov 67 (old / radial / radial+norm): C 7.2e-4 / 2.4e-4 / 1.5e-4; B_med_1 3.4e-3 / 3.1e-3 / 2.7e-3; B_med_2 2.4e-3 / 1.9e-3 / 1.7e-3; B_med_3 3.8e-3 / 3.3e-3 / 3.1e-3; H_clean_v2 4.2e-3 / 8.7e-4 / 7.6e-4. B_med mean +- std (n=3): radial 2.77e-3 +- 7.9e-4 (CV 28%), radial+norm 2.48e-3 +- 7.1e-4 (CV 29%). Ratio B_med mean / H_clean_v2: old 0.77x (fails), **radial 3.18x, radial+norm 3.25x**; at hfov 65 / 70: radial 3.57x / 2.57x, radial+norm 3.27x / 2.89x; worst single take at 67: 2.15x / 2.21x (at hfov 70 radial the worst take falls to 1.69x). With theta = 1.3 x max(C, H_clean_v2) (radial 1.1e-3, radial+norm 9.9e-4): no freeze on C or H_clean_v2; all three B takes freeze (B_med_1 first at 2.1-2.6 s, B_med_3 at 1.5-2.1 s, B_med_2 only at 7.5 s), as several short episodes (0.1-0.7 s) because the signal hovers near the threshold. The old front-end detects nothing.

Geometry: the takes are slower and shorter-range than the planned medium approach: paper width grows 23 -> 47, 20 -> 40, 20 -> 45 deg (roughly 84 -> 41 cm for a 29.7 cm side), one-edge speed median 1-2 / 95th percentile 2-5 deg/s, no edge contact; dark fraction 0.11-0.14 -> 0.41-0.56. These edge speeds are below the baseline's sweep (median 4 / 95th percentile 10 deg/s) and the paper is larger (conservative for the contrast and speed, favourable on size). Limits: three takes from one session, one phone, fixed paper and moving camera (the whole scene expands, not only the paper), A not yet recorded, B_slow and B_fast not yet recorded.

FOV cross-check between H_clean_v2 and the other phone clips (`exp_fov_crosscheck.py`, `exp_fov_bound.py`): the paper is 36.6% of the 320-px frame width in C, 29.7-34.4% at the start of the B_med takes and 27.8% in H_clean_v2. If C was 60 cm from an A4 sheet (29.7 cm wide, landscape), the pinhole geometry gives hfov = 68.2 deg, consistent with the 65-70 deg estimate (an A4 side of 21 cm would give 51 deg, not plausible). With the same FOV, H_clean_v2 would have been about 81 cm away (1.31x C's distance); at 40 cm it would need an impossible 106 deg, at 60 cm about 83 deg. The recording distance of H_clean_v2 is unconfirmed. If the true FOV of H_clean_v2 were wider than that of the B takes, B_med/H_clean_v2 would fall (radial / radial+norm): 3.2x / 3.2x for 61 deg, 2.7x / 2.6x at 67.4, 2.0x / 1.8x at 75, 2.0x / 1.6x at 83 deg.

## Real-world validation (summary of the camera work)

**Setup.** iPhone 17 main camera, 1080p 60 fps HEVC HLG HDR, converted with `scripts/convert_phone.py` (stored orientation, HLG tone-mapped, 30 fps, 640x360), assumed hfov 67 deg (spec-based; pinhole geometry from C at 60 cm with an A4 sheet gives 68 deg). A fixed black A4 sheet on a plain wall; the camera moves (lateral sweep for the baseline, approach for the B takes), so the whole scene flows, not only the paper. Clips: `H_clean_v2` (lateral baseline), `C` (static), `B_med_1/2/3` (approach). Scripts: `outputs/camera_real/exp_final.py` (this table), `exp_batch1.py`, `exp_hclean_v2.py`.

**H_clean_v2 is a valid lateral baseline:** dark-area fraction varies 14% ((max-min)/mean), paper height 1.13x, no frame-edge contact, no arm in view, camera shake 0.1 deg RMS and uncorrelated with the signal (r = -0.02).

| smoothed signal max, hfov 67 | old | radial | radial+norm |
|---|---|---|---|
| C (static) | 7.2e-4 | 2.4e-4 | 1.5e-4 |
| H_clean_v2 (lateral) | 4.2e-3 | 8.7e-4 | 7.6e-4 |
| B_med_1 / 2 / 3 | 3.4e-3 / 2.4e-3 / 3.8e-3 | 3.1e-3 / 1.9e-3 / 3.3e-3 | 2.7e-3 / 1.7e-3 / 3.1e-3 |
| B_med mean +- std (CV) | 3.2e-3 +- 7.2e-4 (22%) | 2.8e-3 +- 7.9e-4 (28%) | 2.5e-3 +- 7.1e-4 (29%) |
| B_med mean / H_clean_v2 | 0.77x | **3.18x** | **3.25x** |
| worst take / H_clean_v2 | 0.57x | 2.15x | 2.21x |
| H_clean_v2 / C | 5.8x | 3.6x | 5.1x |

With theta = 1.3 x max(C, H_clean_v2) (radial+norm 9.9e-4, radial 1.1e-3): C and H_clean_v2 give no freeze; all three B takes freeze with either radial front-end (radial+norm: first freeze 0.9 / 5.5 / 1.3 s after the approach starts for takes 3 / 2 / 1; take 2 only at 7.5 s, near the end of the clip), as 1-7 short episodes each (0.1-0.7 s; 0.3-1.9 s frozen in total), because the signal hovers around the threshold. The old front-end detects nothing (B_med / H_clean_v2 = 0.77x). Sensitivity to the assumed FOV (all clips at the same hfov 65 / 70): mean ratio 3.57x / 2.57x (radial), 3.27x / 2.89x (radial+norm); if H_clean_v2 alone had a wider FOV than the B takes (75 / 83 deg, which would need an unconfirmed, implausible recording distance), radial falls to 2.0x / 2.0x and radial+norm to 1.8x / 1.6x.

**What this supports.** On real footage with a high-contrast object, the radial front-end responds to an approach about 3x more than to the clean lateral baseline, and the old front-end cannot separate them (0.77x). Static scenes stay at the noise floor (no false freeze on C). This is preliminary support, not full validation.

**Not recorded / unverified on the phone:** the moving-light stimulus A (no A/B separation on the phone), B_slow and B_fast (no speed dependence; the baseline's sweep, median 4 / 95th percentile 10 deg/s, also does not cover fast approaches). The B_med takes were slower and shorter than the planned medium approach (paper width 20-23 -> 40-47 deg; one-edge speed median 1-2, 95th percentile 2-5 deg/s; the paper never got closer than about 41 cm), so they are best described as slow-to-medium. **Indirect evidence from the webcam:** with the same front-end code (hfov 60 assumed), radial+norm gave B_avg / A = 18.9 (plain radial 4.55) for black-paper approaches against a moving flashlight, and a ratio of 2.47 (radial 1.44) against a lateral baseline that was contaminated by an arm; different camera, scene, lighting and object distances, so it is supporting, not equivalent, evidence. Synthetic Experiment 1b (rigid discs through the real camera path) gave expansion/translation ratios of 2.95-7.9 at 10-40 deg/s.

**Limitations.** One camera, one session, one paper size and scene, three takes with a take-to-take spread of 22-29%; H_clean_v2 was recorded in a different session from C and the B takes (wall luminance 0.39 vs 0.49, paper 18-19 deg vs 20-47 deg wide, recording distance unconfirmed); the freeze trigger fires in fragments and, for one take, late; the FOV is an estimate. Full validation (several speeds, a moving light on the phone, more takes and sessions, a speed-matched baseline) is future work.


# FlyWire Connectome + FlyGym Projesi — Durum Özeti

## Proje Amacı
FlyWire connectome + LIF beynini FlyGym sineğine bağlayarak otonom davranış 
geliştirmek: fototaksi (ışığa gitme) + looming (üzerine gelen nesneden kaçma).

## Mevcut Durum (Özet)
- Fototaksi: ✅ Çalışıyor (beyin + W matrisi, sim.py dokunulmamış)
- Looming (hibrit): ✅ Çalışıyor (Direct front-end + 50ms averaging → freeze, 
  beyin fototaksi için)
- Radial opponency (sentetik): ✅ Mükemmel (ratio 4.85-7.91)
- Radial opponency (gerçek, orta hız): ✅ Destekleniyor (B_med = 3.2× H, 
  iPhone 17, temiz baseline)
- Gerçek robot: ❌ Henüz yok

## Dosya Yapısı
- sim.py: Fototaksi (dokunulmamış, korunuyor)
- flysim/looming.py: Front-end + 50ms avg + threshold + kalibrasyon
- flysim/sim_hybrid.py: run_hybrid() — arbitration (freeze > phototaxis)
- flysim/looming_radial.py: RadialLoomingFrontEnd (radial opponency)
- flysim/camera_replay.py: Kamera replay testi (offline video)
- scripts/record_paper.py: Kağıt kayıt script'i (H_clean, B_slow/med/fast)
- scripts/record_bh.py: B/H kayıt script'i
- scripts/record_clips.py: Genel klip kayıt script'i
- README.md: Bilimsel bulgular + sınırlamalar + real-world validation
- outputs/camera_real/: Tüm deneysel çıktılar (CSV, plot, video)

## Bilimsel Bulgular (README'de detaylı)

### 1. Pass-Through Bulgusu (Kesin)
- LIF connectome looming için gecikmeli pass-through
- Clean senaryo: DNp01 = Timer 65ms (p=0.71), 0/10 çarpışma
- Dirty senaryo: DNp01 daha kötü (noise amplify, 270 Hz no-disc)
- NMDA 16 setting: hepsi başarısız (saturation, 269-360 Hz)
- Literatürle uyumlu: Lappalainen et al. 2024, Shiu et al. 2024
  (ama alıntılar doğrulanmadı, README'de yok)

### 2. T4/T5 W Matrisinde Var Ama...
- 6243 T4, 6002 T5 nöron
- R1-6 → T4/T5 (3 hop), T4/T5 → LPLC2 (14k-22k sinaps)
- Ama uniform LIF'te direction-selective delay yok
- Strategy B (saf connectome) anatomik olarak mümkün ama başarısız beklenir

### 3. MDN (Geri Yürüme) Bağlantısı Yok
- DNp01 → MDN: 0 sinaps (1-hop ve 2-hop)
- MDN tonik ateşleme: 84-156 Hz (uyaran yokken)
- Biyolojik doğru (Sen et al. 2019, Cande et al. 2018)
- Freeze doğru karar

### 4. Radial Opponency (Sentetik)
- Ratio 4.85-7.91 (10-40°/s, dark ve faint contrast)
- Algoritma: her iki tarafta dışa akış (min(max(L,0), max(R,0)))
- Daha ince merkez aralığı (10°)

### 5. Radial Opponency (Gerçek, iPhone 17)
- Setup: siyah kağıt duvara bantlı, telefon kitap üzerinde kameraya doğru it
- H_clean_v2: temiz baseline (14% dark-area, 1.13× height, 0 edge contact)
- B_med: 3.18× (radial), 3.25× (radial+norm) H'ye göre
- C: 0 false freeze
- Old front-end: 0.77× (ayırt edemiyor)
- Sınırlama: 3 take, 1 seans, slow-to-medium hız, A kaydedilmedi

## Kamera Replay Sonuçları
- Sentetik: statik 0 FP, looming 0/1, fototaksi %81
- Gerçek webcam: C ve A temiz, B (flashlight yaklaşımı) başarısız
- Gerçek telefon: C, H_clean_v2, B_med ×3 temiz (yukarıda)

## Hibrit Model (Ana Pipeline)
- Looming: Direct front-end M_L + M_R, 50ms leaky avg, threshold → freeze
- Freeze: speed=0, phototaxis iptal
- Phototaxis: beyin (W matrisi + ridge decoder)
- Threshold: per-condition kalibrasyon gerekli (bilinen sınırlama)
- Motion-inclusive eşik (8.78e-4): hareketli ışık false positive çözüldü

## Önemli Kararlar
- Pass-through bulgusu kabul edildi, hibrit model uygulandı
- Strategy B (saf T4/T5) future work olarak belgelendi
- Alıntılar README'ye eklenmedi (doğrulanmadı)
- Threshold per-condition kalibrasyon bilinen sınırlama
- Motion-inclusive eşik adopt edildi (statik + hareket baseline)

## Sıradaki Adımlar (Yol Haritası)
1. README finalize (yapıldı)
2. Robot entegrasyonu (mecanum araba / drone)
3. (Opsiyonel) A ayrımı + hız testi (telefonda)
4. (Gelecek) Direction-selective delays (saf connectome)

## Teknik Detaylar
- Seed yok (FlyGym reset random), doğal spread 11,100-16,900 step
- iPhone 17: 1× lens, 1080p, HDR (tone-mapped), 60fps → 30fps convert
- ffmpeg: venv_flygym/Lib/site-packages/imageio_ffmpeg/binaries/
- H_clean_v2: 1920×1080 landscape, 89px paper width (H), 117px (C at 60cm)
- Freeze: ~600ms, onset 25ms (clean) / 105ms (dirty)
- Clean: 0/10 çarpışma, dirty σ=0.2: 1/10 çarpışma, 0 FP





## Brain visualizer (`scripts/brain_viz.py`, no physics)

`python scripts/brain_viz.py` opens a live 4-panel window (keys L light, B looming disc, S static, Space pause, Q quit); `python scripts/brain_viz.py --record` saves a GIF and an MP4 of each mode plus a still to `outputs/brain_viz/`. Options: `--frontend old|radial` (default old = flysim/looming.py; radial = flysim/looming_radial.py), `--hfov 120`, `--photo-every 3`, `--seconds 8`, `--modes LBS`. The fly never moves: a synthetic 320x180 scene goes through the same retinotopic maps as `camera_replay.py`; R1-6 -> looming front-end -> 50 ms average -> freeze trigger (threshold = 1.3 x the largest signal over 12 s of moving light plus 3 s of static scene, calibrated at start-up); R7/R8 -> retinotopic input -> LIF connectome -> ridge decoder -> turn; arbitration and leg amplitudes as in `sim_hybrid`/`control.Steering` (freeze -> turn 0, speed 0). Panel 3 also shows the DNp01 rate: the two DNp01 neurons read out of a second connectome run in which the looming signal drives the LC4 + LPLC2 neurons (gain chosen so that DNp01 starts firing when the signal reaches the freeze threshold; the freeze itself comes from the front-end, DNp01 is a readout). Checks: moving-light turn vs -sin(true bearing) corr 0.90, sign correct on 91% of frames; static: no freeze and no turn; looming: freeze on 27% of frames (old front-end, 2.9x threshold) or 34% (radial, 8.8x). Notes: the phototaxis run must not share a connectome run with the LC drive (a drive of 1-3 units shifted the decoder output by about -0.5); the eyes are not cleanly lateralised in this retinotopic map (both eyes' neurons spread over the field), so the per-eye activity readout is nearly symmetric; the live window runs at about 15-18 fps (blitting; the brain adds a 70 ms step every 3rd frame), the recordings use fixed 30 fps simulated time.

## Related work and follow-up experiments

**"Fly Rig Anatomy" (boat.horse/fly/)**, created 2026-09-12, revised 2026-09-23; the author is not named, calls themself a hobbyist and says the text is mostly written by AI; not peer reviewed. A Strandbeest robot driven by the MaleCNS v1.0 connectome (166,700 neurons, 25.6 M edges) with the Shiu et al. LIF model. I read about the first 100k of its 164k characters; the points below were checked against the page, not taken from memory.

- **Consistent with our finding:** under photoreceptor drive "visual projection neurons stayed at 0.9 Hz whatever the image"; they therefore inject at T4/T5, LC4 and LPLC2, the same strategy as ours. Independent, but weak corroboration given the source.
- **Their choices that differ from ours:** angular size to LPLC2 (0.2 mV/deg) and expansion rate to LC4 (0.35 mV/deg/s), each capped at 30 mV, citing Ache et al. (year not given on the page); Farnebäck optical flow with a median instead of a mean, a coherence requirement across most of the eye and 120 ms persistence (their earlier mean-based version "fired on a third of all frames from ordinary movement"); GPU (RTX 3070 Ti, GeNN) at about 14 ms per tick against about 85 ms on CPU; closed-loop sensory feedback (Johnston's and chordotonal organs).
- **MDN:** they report that "a two-tick MDN burst at a loom had driven a third of a second of full reverse" and added a readout rule (MDN must out-spike the forward neuron for a whole window, plus a dead band). It is an incident, not a designed pathway.
- **Not like theirs:** our brain already runs on the GPU (CUDA; about 65-70 ms per 230-step snapshot); the 14-18 fps of the live visualizer is limited by matplotlib drawing, not by the CPU.

**Task 1: MDN inputs in our FlyWire W** (`outputs/related_work/exp_mdn.py`, `exp_mdn_lif.py`, `.txt`). W is a signed integer synapse matrix; MDN is 4 neurons (2 per side), all descending neurons. No direct synapse onto MDN from DNp01, DNp02, DNp04 or DNp11 (DNp09: 5). The descending neurons that do project to MDN are DNpe023 (617), DNpe022 (214), DNge124 (129), DNa03 (49) and MDN itself (57); the strongest non-DN inputs are LAL160, AN_LAL_1, LAL162, PS183, LAL181. Two-hop paths exist from DNp02 (via DNge124, 3,163) and DNp04 (via PVLP141, 723), none from DNp01, and DNp11 is net inhibitory (-25,431). **The looming pathway reaches MDN at two hops through a non-DN interneuron: LC4 -> PVLP141 -> MDN (summed path weight 60,633, excitatory only) and LPLC2 -> PVLP141 -> MDN (summed path weight 6,273)**, bypassing every DN above. So "DNp01 -> MDN = 0" is true but incomplete: a loom -> MDN route exists in the FlyWire matrix. In our LIF model it is not functional: driving LC4 + LPLC2 hard (PVLP141 at 605-985 Hz; DNp01/02/04/11 saturating) leaves MDN at 0-38 Hz at every setting, with no trend. Whether the other project's loom -> MDN burst reflects MaleCNS vs FlyWire, or model details, cannot be decided from our data.

**Task 2: LC4 / LPLC2 split** (`exp_related_front.py`). The radial front-end now also returns `rate` (expansion rate, LC4-like) and `cum` (leaky integral of the expansion, tau 500 ms, LPLC2-like "size"). Phone B_med mean / H_clean_v2: rate 3.18x (worst take 2.15x), cum 5.84x (3.12x), combined 0.2 x size + 0.35 x velocity with each channel normalised to its own threshold (1.3 x max over C and H_clean_v2) 4.02x (2.44x). The cumulative channel separates approach from lateral motion better than the rate alone and is not slower in practice (first crossing 0.7 / 2.8 / 0.2 s after the approach starts against 0.8 / 5.5 / 0.3 s for the rate). The mV gains of the other project were used only as the relative weight 0.2 : 0.35 of normalised channels, not as absolute currents, and the channels were not fed into the connectome; so this tests the signal, not DNp01. Oracle channels from the segmented paper (true angular size and edge velocity) do worse than the front-end: size 2.19x (not selective, it only reflects the larger paper), velocity 2.4x (H_clean_v2 itself shows 1.7 deg/s of apparent growth).

**Task 3: median, coherence gate, 120 ms** (`exp_related_front.py`, `exp_coherence.py`). Phone B_med mean / H_clean_v2 (webcam B_avg / A in brackets): baseline 3.18x (4.55x); 120 ms average alone 4.38x (3.86x), fewer fragmented freezes (4 / 2 / 2 episodes per take instead of 7 / 1 / 5), 3 of 3 detected; median alone 3.61x (2.72x); coherence > 70% alone 1.48x (1.12x), 2 of 3 detected; all three together 0.99x (0.49x), 1 of 3 detected. Rejected: the coherence gate and the median. In our 1-D column representation a side has only about 3 active columns, so the outward fraction is quantised (0.33, 0.5, 0.67, 1.0) and, more importantly, a static scene gives the same fraction as a real approach (0.63 against 0.67); a gate of 0.5-0.6 helps the phone ratio (3.69x) but lowers the webcam B/A (3.9-3.4x). Their 2-D flow has thousands of pixels; the gate does not carry over to 1-D edge columns. The only variant that helped on both camera sets' goals is the longer average, with a cost on the webcam moving-light separation (4.55x to 3.86x). Phone A was never recorded, so the A column is webcam; B and H on the phone, B and A on the webcam.

**Our own contributions, stated narrowly:** a negative result on the connectome as a looming computer (LIF pass-through, 16 NMDA settings, no operating point), a specified and tested radial-opponency front-end for 1-D edge columns, a single-session preliminary real-world check (iPhone, three takes), and the reproducible scripts for all of it. These are not a full validation.

### Update after the combination test and the MDN diagnostic

**Combination of the two winners** (`outputs/related_work/exp_combine.py`; phone B_med mean / H_clean_v2 with worst take, webcam paper B mean / A with worst take; all with zero false freezes on the baseline clips): rate + 50 ms (baseline) 3.18x (2.15x) / 4.55x (3.11x); rate + 120 ms 4.38x (2.98x) / 3.86x (2.53x); cumulative of the raw expansion 5.84x (3.12x) / 4.88x (3.35x); cumulative fed by the 120 ms average 6.16x (3.01x) / 4.45x (3.19x); combined 0.2 size + 0.35 velocity with 120 ms 5.21x (3.04x) / 4.43x (2.98x). Episodes per B_med take: rate 120 ms [4, 2, 2], cumulative [2, 3, 1]. The cumulative channel is the best or tied on both sets; the 120 ms average affects only the rate channel and adds nothing once the cumulative channel is used (feeding the integrator with it: +5% on the phone, -9% on the webcam, within the noise of three takes). The cumulative channel is the primary looming channel in `scripts/brain_viz.py`, with the 120 ms rate channel shown as the secondary line (`--frontend old --channel rate` restores the previous behaviour; `sim_hybrid.py` is unchanged). Cost: a freeze driven by the cumulative channel lasts longer (synthetic disc 2.7 s against 1.6 s for the rate channel; real takes up to 3.8 s against 2.0 s), because the integral decays with tau 500 ms and the release level is relative to a small threshold (`exp_freeze_duration.py`). The median and the coherence gate are dropped.

**Why the loom -> MDN path is silent in our LIF** (`exp_mdn_why.py`). "66k" is a summed path weight (sum over paths of the product of two synapse counts: LC4 60,633 + LPLC2 6,273), not a synapse count; 101 of the 314 LC4/LPLC2 neurons connect to the two PVLP141 neurons (492 and 630 synapses), which give each MDN neuron 10-24 synapses (about 2 mV per spike against a 7 mV threshold distance). But PVLP141 supplies only 1.6% of MDN's excitatory input (7,447 from 183 neurons) against -4,777 of inhibition from 105 neurons, and MDN's baseline rate in our model is 0 Hz with the tonic visual input only (not tonic firing). Even with PVLP141 driven directly to 510-1000 Hz, MDN reaches only 1-85 Hz, non-monotonically. So the loom -> MDN path exists anatomically (LC4/LPLC2 -> PVLP141 -> MDN) and is functionally silent in this model; the earlier statement that the absence of a DNp01 -> MDN connection was "biologically correct" is withdrawn.

**Related-work note:** the Fly Rig Anatomy page is a hobbyist project, largely AI-written and not peer reviewed; treat it as weak corroboration, not a citation. We adopted from it the idea of separate size and rate channels (the cumulative channel wins on our data) and a longer averaging window for the rate channel; the coherence gate does not transfer to 1-D edge columns. `scripts/brain_viz.py` recordings made with the previous defaults (old front-end, 50 ms) are in `outputs/brain_viz/old_frontend/`; the ones in `outputs/brain_viz/` use the new defaults.

### Loom -> MDN pathway: summary statement

The loom -> MDN pathway is anatomically present in the connectome (LC4/LPLC2 -> PVLP141 -> MDN; summed path weight about 66.9k, the sum over paths of the product of two synapse counts, not a synapse count) but functionally silent in our LIF model. PVLP141 supplies only 1.6% of MDN's excitatory input (7,447 from 183 neurons, against -4,777 of inhibition from 105 neurons), and driving PVLP141 directly to 510-1000 Hz leaves MDN at 1-85 Hz (0-38 Hz when LC4 + LPLC2 are driven instead). DNp01 -> MDN is absent (also DNp02, DNp04, DNp11), so neither path is functional in the model. Whether the silence reflects the point-neuron LIF simplification (uniform synaptic weights, no dendritic computation, no neuromodulation) or the real connectivity (a minor excitatory input against strong inhibition) is not resolved by our data; the anatomical path is not evidence of a biological absence, and the earlier "biologically correct" remark about the missing DNp01 -> MDN link is withdrawn. The Fly Rig Anatomy report of a loom-driven MDN burst is an incident that led them to add a readout rule, not a designed pathway; that source is a hobbyist project, largely AI-written and not peer reviewed (weak corroboration only).

### Hybrid freeze trigger: cumulative detection, rate release (`HybridFreezeTrigger` in `flysim/looming_radial.py`; `outputs/related_work/exp_hybrid.py`)

Detection on the cumulative (LPLC2-like) channel, release on the rate (LC4-like, 120 ms) channel; thresholds are 1.3 x the maximum of each channel over the baseline clips (phone: C and H_clean_v2; webcam: C and A). The literal version (A: after a release, a new freeze needs the cumulative channel to decay below 0.7 x its threshold first, otherwise the still-high integral re-triggers at once) shortens the freezes but leaves expansion unprotected: on phone B_med_3 it freezes for 0.5 s in total while the rate channel is above its threshold for 1.8 s more with the trigger released, and 0.5 s on B_med_1, 0.3 s on webcam B_slow. Variant B (`retrigger="rate"`: after a release the freeze may restart while the integral is still high if the rate channel is above its threshold again) has no unprotected expansion (0.0 s on all phone takes; 0.1 s on webcam B_fast).

| per take (phone B_med_1 / 2 / 3, longest freeze s / total frozen s) | longest | total | first freeze after approach start |
|---|---|---|---|
| rate (120 ms) | 2.0 / 0.4 / 2.0 | 3.2 / 0.7 / 2.5 | +0.7 / +3.9 / +0.2 s |
| cumulative | 3.8 / 1.0 / 3.8 | 4.5 / 2.4 / 3.8 | +0.7 / +2.8 / +0.2 s |
| hybrid A (literal) | 2.0 / 0.4 / 0.5 | 2.2 / 0.8 / 0.5 | +0.7 / +2.8 / +0.2 s |
| **hybrid B (rate re-trigger)** | **2.0 / 0.4 / 2.0** | **3.2 / 0.8 / 2.5** | **+0.7 / +2.8 / +0.2 s** |

Webcam paper takes (B_slow / B_med / B_fast, longest freeze): rate 0.4 / 1.3 / 0.6 s, cumulative 2.1 / 2.0 / 1.2 s, hybrid B 0.4 / 1.2 / 0.6 s; synthetic disc: rate 1.6 s, cumulative 2.7 s, hybrid 1.5 s. The detection channel is the cumulative one, so the separation is unchanged (phone B_med / H_clean_v2 5.84x, worst take 3.12x; webcam B / A 4.88x, worst 3.35x); no false freezes on the baseline clips. Result: hybrid B gives the separation and the earlier first detection of the cumulative channel (phone B_med_2 first freeze at 4.8 s against 6.0 s for the rate trigger) with the freeze durations of the rate trigger (longest 2.0 s on real takes). Wired into `sim_hybrid.py` (`trigger='hybrid_b'`, the default; `'freeze'` keeps the original behaviour, `'rate'` and `'cumulative'` are plain triggers) and `brain_viz.py` (`--trigger hybrid_b`, the default; `--trigger cum|rate` for the plain ones); see the collision test below. Limits: three takes, one session, the re-arm and release fractions (0.7) not tuned.

### Collision test with the hybrid-B trigger (`scripts/collision_test.py`, `outputs/hybrid_b/`)

Scenario reconstructed from the earlier logs in `outputs/hybrid` and `outputs/freeze` (the original script was not saved): fly at (0.5, 0) facing +x, phototaxis in geometric mode; a virtual disc grows from radius 0.3 to 3.6 over 0.5 s and vanishes at 0.55 s, centred at (5.5, +1.5) (L) or (5.5, -1.5) (R); 12,000 physics steps = 1.2 s; collision = minimum clearance < 0, measured from the thorax centre (the body extends beyond it and is not modelled). 5 trials per side. The legacy `'freeze'` path reproduces the old logs (first freeze 25-30 ms, 0.64 s frozen, clearance +1.46 to +1.54 against +1.44 to +1.57 before).

| trigger (10 trials) | collisions | mean min clearance (worst) | first freeze | frozen time | released at |
|---|---|---|---|---|---|
| control (no freeze) | 9 / 10 (L 5/5, R 4/5) | -0.43 (-0.91) | none | none | none |
| freeze (legacy: 50 ms front-end) | 0 / 10 | +1.52 (+1.46) | 27 ms | 0.64 s | 0.67 s |
| rate (radial, 120 ms) | 0 / 10 | +1.15 (+1.02) | 114 ms | 0.77 s | 0.89 s |
| cumulative (radial) | 0 / 10 | +0.58 (+0.32) | 221 ms | 0.98 s, still frozen when the run ended at 1.2 s | not within the run |
| **hybrid B** | **0 / 10** | **+0.61 (+0.37)** | **217 ms** | **0.68 s** | **0.90 s** |

Hybrid B avoids every collision (control 9/10), releases 0.35 s after the threat has vanished (cumulative: not within the run), and has one freeze per trial. It does **not** give a better clearance than the legacy freeze: +0.61 against +1.52, because detection comes about 190 ms later (217 ms against 27 ms). Cause (measured on the logged trajectory): the radial channels respond much more weakly than the legacy front-end to a small, distant disc, since both flanks must expand and the signals are smoothed (at t = 0.1 s: rate 0.019 against 0.36 for the legacy signal). The radial thresholds were set at equal false-positive margin (1.3 x the maximum over a no-threat run at the noise level where the legacy trigger's calibrated threshold equals its theta = 0.05: rate 0.028, cumulative 0.0113); other settings would move the latency/clearance trade-off, not tested. The control grazes the disc on the R side (mean clearance -0.05, one trial +0.09), so the R-side result is a weak test; the mean clearance is the better measure. Clean scene only (sigma = 0); the noisy stress scenario was not rerun. Real-world detection delays on the phone clips are in the section above.

Dendritic computation (or neuromodulation) as a way to recruit the loom -> MDN path is a hypothesis for future work, not a result.
