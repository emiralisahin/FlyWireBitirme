"""Real-time webcam test of the looming reflex ONLY (radial front-end + hybrid-B trigger; no phototaxis, no brain).

    venv_flygym/Scripts/python.exe scripts/realtime_webcam.py [--cam 0] [--hfov 60] [--calib 5] [--theta-cum X --theta-rate Y]

Start-up: hold still ~5 s (nothing moving in view): thresholds = 1.3 x max of each channel over that idle window (calibrate_hybrid; thresholds are per camera / lighting, so the
simulator's values cannot be reused). Same chain as the offline replay: pinhole -> retinotopic R1-6 columns -> edge drive -> RadialLoomingFrontEnd(tau 120 ms) -> HybridFreezeTrigger(retrigger="rate").
Escape sequence on a trigger (SIMULATED, nothing moves): FREEZE 100 ms -> JUMP 100 ms -> NORMAL (shown NORMAL_S s, then SAFE again).
For best results approach the camera with a COMPACT DARK object (book, phone, black rectangle). Extended limbs (an arm) may not trigger reliably, see PROJECT_STATE.md section 8.
Locked live config: --center centroid (default), --sector-hold 5 (default); no --lateral / --both; --margin 1.3 (default).
Keys: q quit | r reset trigger | s snapshot | v toggle slow-mo recording (captured frames written at 10 fps -> 3x slower playback).
"""
import os; os.environ.setdefault("FLYSIM_DATA", "flywire")   # Demos 1-5 stay on FlyWire (PROJECT_STATE 16.37)
import argparse, csv, sys, time, winsound
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from expansion import centroid_sector_score, flow_of, foe_sector_score
from flysim.calibration import SKIP_S
from flysim.camera_replay import Pinhole, columns_from_neurons, edge_drive, neuron_azimuth, neuron_luminance
from flysim.brain_map import BrainMap, BrainReadout, glow
from flysim.sim_hybrid import ESC_FREEZE_S, JUMP_S as ESC_JUMP_S
from flysim.looming_radial import HybridFreezeTrigger, RadialLoomingFrontEnd, calibrate_hybrid

FREEZE_S, JUMP_S, NORMAL_S, W = ESC_FREEZE_S, ESC_JUMP_S, 1.0, 320                     # escape timing read from flysim.sim_hybrid (100 ms + 100 ms), RECOVER shown NORMAL_S s
COL = dict(SAFE=(0, 200, 0), FREEZE=(0, 255, 255), JUMP=(0, 0, 255), NORMAL=(255, 100, 0))    # BGR
OUT = Path("outputs"); DEMO = OUT / "demo_for_advisor" / "04_webcam_looming"


def beep():                                     # winsound.Beep blocks; run it off-thread so the loop is not stalled
    import threading; threading.Thread(target=winsound.Beep, args=(1200, 120), daemon=True).start()


_TEX = cv2.GaussianBlur(np.random.default_rng(1).standard_normal((256, 256)).astype(np.float32), (0, 0), 3.0); _TEX = _TEX / (np.abs(_TEX).max() + 1e-9)    # fixed speckle, scales with the disc
MOTIONS = {"1": "approach", "2": "retreat", "3": "lateral", "4": "diagonal", "5": "static"}


def disc_state(name, u, w, h, a):
    """(radius, cx, cy) in native frame pixels at progress u in [0,1]. Radii are given for a 1280-px-wide frame and scaled to the real width."""
    k = w / 1280.0; rs, re = a.disc_radius_start * k, a.disc_radius_end * k
    if name == "approach": return rs + (re - rs) * u, w / 2, h / 2
    if name == "retreat": return re + (rs - re) * u, w / 2, h / 2
    if name == "lateral": return 80 * k, w * (0.1 + 0.8 * u), h / 2
    if name == "diagonal": return 80 * k, w * (0.2 + 0.6 * u), h * (0.2 + 0.6 * u)
    return 80 * k, w / 2, h / 2                                     # static


def draw_disc(img, r, cx, cy, colour, amp, alpha=1.0):
    """Textured disc composited on img (in place). amp = texture amplitude in grey levels (0 = flat disc)."""
    d = max(int(round(2 * r)), 4); H_, W_ = img.shape[:2]; x0, y0 = int(round(cx - d / 2)), int(round(cy - d / 2))
    xs, ys = slice(max(x0, 0), min(x0 + d, W_)), slice(max(y0, 0), min(y0 + d, H_))
    if xs.start >= xs.stop or ys.start >= ys.stop: return
    tex = cv2.resize(_TEX, (d, d), interpolation=cv2.INTER_LINEAR); yy, xx = np.mgrid[0:d, 0:d]; m = (xx - d / 2 + 0.5) ** 2 + (yy - d / 2 + 0.5) ** 2 <= (d / 2) ** 2
    sx, sy = slice(xs.start - x0, xs.stop - x0), slice(ys.start - y0, ys.stop - y0); patch = np.clip(np.array(colour, np.float32)[None, None, :] + tex[sy, sx, None] * amp, 0, 255)
    reg = img[ys, xs]; mm = m[sy, sx]; reg[mm] = (alpha * patch[mm] + (1.0 - alpha) * reg[mm]).astype(np.uint8)


def summarize(fires, labels, name, scene=None):
    from collections import Counter
    print(f"done: {fires} fires, log {name}" + (f"; fires by synthetic motion: {dict(Counter(labels))}" if any(l != 'none' for l in labels) else ""))
    if scene and scene[0]:
        pct = 100.0 * scene[1] / scene[0]; print(f"scene check: {pct:.0f}% of the frames WITHOUT a disc had sector > 0.35 (clean still scene: 0-3%)" + ("  <-- the real scene moved during this run (hand / person / phone shake): fires labelled 'none' or 'lateral' may be real motion, not the synthetic disc" if pct > 5 else ""))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cam", type=int, default=0); ap.add_argument("--hfov", type=float, default=60.0)
    ap.add_argument("--calib", type=float, default=5.0); ap.add_argument("--theta-cum", type=float); ap.add_argument("--theta-rate", type=float)
    ap.add_argument("--margin", type=float, default=1.3, help="threshold = margin x max over the calibration window")
    ap.add_argument("--lateral", type=float, default=0.0, help="extra calibration seconds in which YOU wave SIDEWAYS (never toward the camera): puts a lateral-motion baseline into the thresholds")
    ap.add_argument("--min-cum", type=float, default=3e-5); ap.add_argument("--min-rate", type=float, default=1.2e-4)   # absolute floors for the thresholds (webcam values measured 1 Dec; a near-noise-free still scene, e.g. an iPhone camera, calibrates ~100x lower and then the latch never releases)
    ap.add_argument("--both", action="store_true", help="fire only if rate > theta_rate as well as the hybrid-B cum detection")
    ap.add_argument("--consec", type=int, default=1, help="frames the fire condition must hold in a row"); ap.add_argument("--refractory", type=float, default=0.0, help="s after a trigger with no new trigger")
    ap.add_argument("--debug", action="store_true", help="print cum, rate and both over-threshold ratios every frame")
    ap.add_argument("--sector-threshold", type=float, default=0.35, help="optical-flow gate: the motion-centroid sector expansion score must exceed this (scripts/expansion.py)")
    ap.add_argument("--moving-min-px", type=int, default=50, help="fewer moving pixels than this -> static (score 0)"); ap.add_argument("--flow-cutoff", type=float, default=1.0, help="px/frame below which a flow vector is not 'moving' (1.0 = noise-safe on the static webcam clip; 0.5 let noise through)")
    ap.add_argument("--sector-hold", type=int, default=5, help="keep the gate open this many frames after the score last exceeded the threshold (an approach only scores above it on 20-70% of its frames)")
    ap.add_argument("--center", choices=["foe", "centroid"], default="centroid", help="sector centre: motion centroid (default) or focus of expansion (falls back to the centroid when no expansion is found; UNSTABLE in live testing, kept for future work)")
    ap.add_argument("--synthetic", action="store_true", help="composite a synthetic disc on the live frame BEFORE the pipeline (keys 1 approach, 2 retreat, 3 lateral, 4 diagonal, 5 static on/off, space repeat, d raw/composited); ground truth is logged")
    ap.add_argument("--disc-radius-start", type=float, default=20); ap.add_argument("--disc-radius-end", type=float, default=200, help="radii in px of a 1280-wide frame (scaled to the real width)")
    ap.add_argument("--disc-duration", type=float, default=1.0, help="seconds an approach/retreat/lateral/diagonal motion takes"); ap.add_argument("--disc-colour", default="0,0,0", help="B,G,R")
    ap.add_argument("--disc-bg", type=int, default=0, choices=[0, 1], help="1 = convert the live frame to grayscale before drawing"); ap.add_argument("--disc-texture", type=float, default=30.0, help="speckle amplitude in grey levels (0 = flat disc)")
    ap.add_argument("--auto-stage1", action="store_true", help="with --synthetic: run the stage-1 script by itself (5 approaches, 5 lateral, 10 s static, 3 s apart) and quit with per-stage fire counts")
    ap.add_argument("--fps", type=float, default=30.0, help="frame rate the front-end time constants assume (the measured start-up rate swung 15-64 fps between runs on the same 30 fps camera and made lateral false fires appear and vanish); 0 = measure over the 3 s warm-up")
    ap.add_argument("--sector-confirm", type=int, default=2, help="the sector score must exceed the threshold on this many consecutive frames before the gate opens (a lateral disc has ONE onset frame above it; the 5-frame hold used to turn that into a leak)")
    ap.add_argument("--disc-fade", type=float, default=0.15, help="seconds the synthetic disc fades in / out (0 = pop in / out)")
    ap.add_argument("--auto-demo", action="store_true", help="with --synthetic: unattended demo clip: one approach, slow-mo recorded (frames written at 10 fps) into outputs/demo_for_advisor/04_webcam_looming/, then quit")
    ap.add_argument("--no-brain", action="store_true", help="do not open the second window 'Brain Map' (2.5D FlyWire map) (loads the LIF brain on the GPU; DNp01 readout runs in a background thread)")
    a = ap.parse_args(); OUT.mkdir(exist_ok=True); DEMO.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.cam, cv2.CAP_MSMF)
    if not cap.isOpened(): raise SystemExit("webcam not available")
    bmap = ro = None; map_img = None; brain_state = dict(lc_i=0.0, dnp01=None, stop=False)
    if not a.no_brain:
        import threading, torch
        from flysim.brain import LIFBrain
        from flysim.config import WARMUP_STEPS, Config
        _cfg = Config(); _brain = LIFBrain(_cfg.lif); ro = BrainReadout(_brain, _cfg.lif.dt); bmap = BrainMap((800, 600), inset=True); _I = torch.zeros(_brain.N, device=_brain.dev); _I[_brain.inL] = _brain.p.base_current; _I[_brain.inR] = _brain.p.base_current

        def _worker():                                      # always works on the latest looming drive; the camera loop never waits for the GPU
            while not brain_state["stop"]:
                lc = brain_state["lc_i"]; brain_state["dnp01"] = ro.dnp01(_I, lc, WARMUP_STEPS)
                if lc < 2.0: time.sleep(0.02)
        threading.Thread(target=_worker, daemon=True).start()

        def _renderer():                                    # the 2.5D map costs 30-70 ms per frame: render it in its own thread so the camera loop keeps its frame rate
            while not brain_state["stop"]:
                req = brain_state.get("req")
                if req is not None: brain_state["img"] = bmap.render(*req)
                time.sleep(0.03)
        threading.Thread(target=_renderer, daemon=True).start()
    i16, t16 = neuron_azimuth(["R1-6"]); cam = None; fe = trig = None; stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_f = open(OUT / f"realtime_webcam_{stamp}.csv", "w", newline=""); lw = csv.writer(log_f)
    lw.writerow(["timestamp", "frame_idx", "cum", "rate", "cum_over_theta", "rate_over_theta", "trigger_state", "phase", "fps", "proc_ms", "sector_score", "flow_ms", "centre", "synthetic_motion", "disc_radius", "disc_cx", "disc_cy"])

    warm_ts = []; t0 = time.perf_counter(); n = 0; fps = 0.0; last = t0; mode = "WARMUP"; fe_t0 = None
    cal_cum, cal_rate = [], []; th_c, th_r = a.theta_cum, a.theta_rate; run_ok = 0; pending = fz_prev = False; prev8 = None; sgate = False; meth = "static"; sc, cen, hold, flow_ms, sconsec = 0.0, None, 0, 0.0, 0; scene = [0, 0]; calib_s = a.calib + a.lateral
    colour = tuple(int(x) for x in a.disc_colour.split(",")); cur = None; last_name, last_end, last_motion = "none", -9.0, None; show_raw = False; run_t0 = None; auto = []; fire_labels = []; gt = ("none", 0.0, 0.0, 0.0)
    phase, t_trig, fires, wave_fires = "SAFE", None, 0, 0
    rec, slow_frames = False, []

    def build(fps_est):                         # front-end dt must match the real frame interval
        return RadialLoomingFrontEnd(dt_ms=1000.0 / fps_est, delay_ms=1000.0 / fps_est, tau_ms=120.0)

    while True:
        ok, bgr = cap.read()
        if not ok: break
        t_cap = time.perf_counter(); t = t_cap - t0; n += 1
        fps = 0.9 * fps + 0.1 / max(t_cap - last, 1e-6) if n > 1 else 0.0; last = t_cap
        raw_bgr = bgr
        if a.synthetic:
            if a.disc_bg: bgr = cv2.cvtColor(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
            else: bgr = bgr.copy()
            if mode == "RUN" and run_t0 is None: run_t0 = t; auto = ([(2 + 3 * i, "approach") for i in range(5)] + [(17 + 3 * i, "lateral") for i in range(5)] + [(32, "static"), (42, "static"), (45, "quit")]) if a.auto_stage1 else ([(1.5, "rec_on"), (2.5, "approach"), (9.0, "rec_off"), (9.5, "quit")] if a.auto_demo else [])
            while auto and run_t0 is not None and t - run_t0 >= auto[0][0]:
                _, nm = auto.pop(0)
                if nm == "rec_on": rec, slow_frames = True, []; print("slow-mo recording ON", flush=True); continue
                if nm == "rec_off":
                    rec = False; p_ = DEMO / f"webcam_brain_map_demo_{datetime.now():%H%M%S}.mp4"; vw = cv2.VideoWriter(str(p_), cv2.VideoWriter_fourcc(*"mp4v"), 10, (slow_frames[0].shape[1], slow_frames[0].shape[0]))
                    for fr in slow_frames: vw.write(fr)
                    vw.release(); print(f"slow-mo saved: {p_} ({len(slow_frames)} frames @10 fps, capture ~{fps:.0f} fps)", flush=True); continue
                if nm == "quit": cap.release(); cv2.destroyAllWindows(); log_f.close(); summarize(fires, fire_labels, log_f.name, scene); return
                cur = (dict(cur, end=t) if cur.get("end") is None else cur) if (nm == "static" and cur and cur["name"] == "static") else dict(name=nm, t0=t, dur=None if nm == "static" else a.disc_duration, end=None); last_motion = nm if nm != "static" else last_motion
            gt = ("none", 0.0, 0.0, 0.0)
            if cur is not None:
                u = 0.0 if cur["dur"] is None else (t - cur["t0"]) / cur["dur"]
                al = min(1.0, (t - cur["t0"]) / max(a.disc_fade, 1e-6)) if a.disc_fade > 0 else 1.0                                  # fade in / out so the disc does not pop in or out (a pop is not an expansion but drives the detector)
                if cur["dur"] is not None and a.disc_fade > 0: al = min(al, (1.0 - u) * cur["dur"] / a.disc_fade)
                if cur.get("end") is not None and a.disc_fade > 0: al = min(al, 1.0 - (t - cur["end"]) / a.disc_fade)
                if u >= 1.0 or (cur.get("end") is not None and t - cur["end"] >= a.disc_fade): last_name, last_end, cur = cur["name"], t, None
                else: r_, cx_d, cy_d = disc_state(cur["name"], u, bgr.shape[1], bgr.shape[0], a); draw_disc(bgr, r_, cx_d, cy_d, colour, a.disc_texture, float(np.clip(al, 0.0, 1.0))); gt = (cur["name"], r_, cx_d, cy_d)
        g8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY); g8 = cv2.resize(g8, (W, round(g8.shape[0] * W / g8.shape[1])), interpolation=cv2.INTER_AREA); g = g8.astype(np.float32) / 255.0
        if cam is None: cam = Pinhole(g.shape[1], g.shape[0], a.hfov)
        cum = rate = 0.0; fz = False
        if mode == "WARMUP": warm_ts.append(t)
        if mode == "WARMUP" and t > 3.0:        # 3 s warm-up (auto-exposure, camera start-up); fps = mean rate over the last 2 s (the old 1-s count read 9-17 fps on 30 fps cameras; the MEDIAN interval is wrong too: frames arrive in bursts)
            w_ = [x for x in warm_ts if x >= 1.0]; fps_est = a.fps if a.fps > 0 else (len(w_) - 1) / (w_[-1] - w_[0]); fe = build(fps_est); mode, fe_t0 = "CALIB", t_cap
        if fe is not None:
            e = edge_drive(columns_from_neurons(neuron_luminance(cam.columns(g), t16), t16)); f = fe.update(e); cum, rate = f["cum"], f["avg"]
            if mode == "CALIB":
                if t_cap - fe_t0 > SKIP_S: cal_cum.append(cum); cal_rate.append(rate)
                if t_cap - fe_t0 > calib_s:
                    c0, r0 = calibrate_hybrid(cal_cum, cal_rate, a.margin); c, r = max(c0, a.min_cum), max(r0, a.min_rate); th_c, th_r = th_c or c, th_r or r
                    if (c0 < a.min_cum or r0 < a.min_rate) and not (a.theta_cum or a.theta_rate): print(f"calibrated thresholds below the floors (cum {c0:.2e} rate {r0:.2e}): floors applied", flush=True)
                    trig = HybridFreezeTrigger(th_c, th_r, retrigger="rate"); mode = "RUN"; print(f"thresholds: cum {th_c:.3e}  rate {th_r:.3e}  (fps {fps_est:.1f})", flush=True)
            elif mode == "RUN":
                t_fl = time.perf_counter(); sc, cen, meth = ((lambda r: (r[0], r[1], r[3]))(foe_sector_score(flow_of(prev8, g8), a.flow_cutoff, a.moving_min_px)) if a.center == "foe" else (lambda r: (r[0], r[1], "centroid"))(centroid_sector_score(flow_of(prev8, g8), a.flow_cutoff, a.moving_min_px))) if prev8 is not None else (0.0, None, "static"); flow_ms = (time.perf_counter() - t_fl) * 1e3
                sconsec = sconsec + 1 if sc > a.sector_threshold else 0; hold = a.sector_hold if sconsec >= a.sector_confirm else max(hold - 1, 0); sgate = sconsec >= a.sector_confirm or hold > 0
                fz = trig.update(t, cum, rate)
                if a.synthetic and gt[0] == "none": scene[0] += 1; scene[1] += int(sc > a.sector_threshold)      # real-scene motion check: frames without a disc should have no expansion
                if fz and not fz_prev: pending = True            # only a NEW latch of the hybrid-B trigger may start a sequence (not a latch that is still held)
                if not fz: pending = False
                fz_prev = fz
                run_ok = run_ok + 1 if fz and sgate and (not a.both or rate > th_r) else 0
                gate = phase in ("SAFE", "NORMAL") and (t_trig is None or t - t_trig > max(FREEZE_S + JUMP_S, a.refractory))
                if pending and not gate: pending = False         # a latch blocked by the sequence / refractory is dropped, not fired later
                if pending and run_ok >= a.consec:               # start the sequence
                    phase, t_trig, pending = "FREEZE", t, False; fires += 1; wave_fires += 1; fire_labels.append(gt[0] if gt[0] != "none" else (last_name if t - last_end < 1.5 else "none")); beep(); print(f"TRIGGER #{fires} at t={t:.2f}s  cum/th {cum / th_c:.2f}  rate/th {rate / th_r:.2f}  sector {sc:+.2f}", flush=True)
        prev8 = g8
        if bmap is not None and mode == "RUN":
            brain_state["lc_i"] = float(min(5.0 * cum / th_c, 12.0))      # same mapping as scripts/brain_viz.py (primary channel = cumulative)
            brain_state["req"] = (t, glow(rate, th_r), glow(cum, th_c), float(np.clip((brain_state["dnp01"] or 0.0) / 1000.0, 0, 1)), {"NORMAL": "RECOVER"}.get(phase, phase))   # phase = the sim_hybrid sequence FREEZE, JUMP, NORMAL; rendered off the main loop
            im_ = brain_state.get("img"); map_img = None if im_ is None else bmap.stamp_state(im_, {"NORMAL": "RECOVER"}.get(phase, phase))      # state stamped on every frame, the scene image may be older
        if t_trig is not None:                  # sequence timing
            dt = t - t_trig
            phase = "FREEZE" if dt < FREEZE_S else "JUMP" if dt < FREEZE_S + JUMP_S else "NORMAL" if dt < FREEZE_S + JUMP_S + NORMAL_S else "SAFE"
            if phase == "SAFE": t_trig = None
        if a.debug and mode == "RUN": print(f"f{n} t={t:.2f} cum={cum:.3e} rate={rate:.3e} cum/th={cum / th_c:.2f} rate/th={rate / th_r:.2f} fz={int(fz)} sector={sc:+.2f} flow={flow_ms:.1f}ms {phase}", flush=True)
        proc_ms = (time.perf_counter() - t_cap) * 1e3
        state = phase if mode == "RUN" else mode
        if mode == "RUN": lw.writerow([f"{time.time():.3f}", n, f"{cum:.6g}", f"{rate:.6g}", f"{cum / th_c:.4f}", f"{rate / th_r:.4f}", int(fz), phase.lower() if phase != "SAFE" else "safe", f"{fps:.1f}", f"{proc_ms:.2f}", f"{sc:.4f}", f"{flow_ms:.2f}", meth, gt[0], f"{gt[1]:.1f}", f"{gt[2]:.1f}", f"{gt[3]:.1f}"])

        # ---- display
        vis = (raw_bgr if show_raw else bgr).copy(); H_, W_ = vis.shape[:2]; c = COL.get(phase, (160, 160, 160)) if mode == "RUN" else (160, 160, 160)
        thick = 24 if (t_trig is not None and phase in ("FREEZE", "JUMP")) else 8
        cv2.rectangle(vis, (0, 0), (W_ - 1, H_ - 1), c, thick)
        def put(s, y, col=(255, 255, 255)):
            cv2.putText(vis, s, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(vis, s, (16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 1)
        if mode == "RUN":
            put(f"cum {cum:.2e} ({cum / th_c:.2f}x th)   rate {rate:.2e} ({rate / th_r:.2f}x th)", 36)
            put(f"sector {sc:+.2f} (gate > {a.sector_threshold:.2f}: {'OPEN' if sgate else 'closed'})   flow {flow_ms:.1f} ms  centre {meth}", 114, (0, 255, 0) if sgate else (200, 200, 200))
            if cen is not None:
                cx_, cy_ = int(cen[0] * W_ / g8.shape[1]), int(cen[1] * H_ / g8.shape[0]); cv2.drawMarker(vis, (cx_, cy_), ((0, 255, 0) if meth == "foe" else (0, 165, 255)) if sgate else (255, 0, 255), cv2.MARKER_CROSS, 40, 2)
        else:
            left = max(0.0, calib_s - (t_cap - fe_t0)) if fe_t0 else 0.0
            put((f"{mode}: wave SIDEWAYS (not toward camera)" if fe_t0 and left <= a.lateral else f"{mode}: hold still, nothing moving in view") + (f" ({left:.1f}s)" if fe_t0 else ""), 36, (0, 255, 255))
        put(f"state {state}   fps {fps:.1f}   proc {proc_ms:.1f} ms   fires {fires}", 62)
        put(f"since trigger: {(t - t_trig) * 1e3:.0f} ms" if t_trig is not None else "since trigger: -", 88)
        seq = f"t=0ms: TRIGGER > t={FREEZE_S * 1e3:.0f}ms: JUMP START > t={(FREEZE_S + JUMP_S) * 1e3:.0f}ms: NORMAL"; put(seq, H_ - 20, c)
        pan = map_img if (bmap is not None and mode == "RUN") else None
        if rec: put("REC slow-mo", 140, (0, 0, 255)); slow_frames.append(vis.copy() if pan is None else np.hstack([vis, cv2.resize(pan, (round(pan.shape[1] * vis.shape[0] / pan.shape[0]), vis.shape[0]))]))
        if pan is not None: cv2.imshow("Brain Map", pan)
        cv2.imshow("looming reflex (webcam)", vis); k = cv2.waitKey(1) & 0xFF
        if k == ord("q"): break
        if a.synthetic and mode == "RUN":
            if k == ord("d"): show_raw = not show_raw
            nm = MOTIONS.get(chr(k)) if k != 255 else None
            if k == ord(" ") and last_motion: nm = last_motion
            if nm:
                cur = (dict(cur, end=t) if cur.get("end") is None else cur) if (nm == "static" and cur and cur["name"] == "static") else dict(name=nm, t0=t, dur=None if nm == "static" else a.disc_duration, end=None)
                if nm != "static": last_motion = nm
        if k == ord("r"): trig = HybridFreezeTrigger(th_c, th_r, retrigger="rate") if th_c else None; phase, t_trig, wave_fires = "SAFE", None, 0; print("trigger reset", flush=True)
        if k == ord("s"): p = OUT / f"realtime_webcam_{stamp}_{n}.png"; cv2.imwrite(str(p), vis); print("saved", p, flush=True)
        if k == ord("v"):
            if not rec: rec, slow_frames = True, []; print("slow-mo recording ON", flush=True)
            else:
                rec = False; p = DEMO / f"wave_slowmo_{datetime.now():%H%M%S}.mp4"; vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (slow_frames[0].shape[1], slow_frames[0].shape[0])) if slow_frames else None
                if vw:
                    for fr in slow_frames: vw.write(fr)
                    vw.release(); print(f"slow-mo saved: {p} ({len(slow_frames)} frames @10 fps, capture ~{fps:.0f} fps)", flush=True)
    brain_state["stop"] = True; cap.release(); cv2.destroyAllWindows(); log_f.close(); summarize(fires, fire_labels, log_f.name, scene)


if __name__ == "__main__":
    main()
