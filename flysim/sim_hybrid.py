"""Hybrid closed loop: brain-driven phototaxis + looming reflex (front-end + 50 ms average -> freeze).

Freeze trigger (`trigger=` of run_hybrid):
    'hybrid_b'   (default) radial front-end; detect on the cumulative channel, release on the rate channel (120 ms), re-trigger while the integral is still high
                 if the rate is above its threshold again (looming_radial.HybridFreezeTrigger, retrigger="rate")
    'cumulative' radial front-end, plain FreezeTrigger on the cumulative channel      'rate'  radial front-end, plain FreezeTrigger on the rate channel (120 ms)
    'freeze'     the original behaviour: LoomingFrontEnd (50 ms) + FreezeTrigger(hp.theta)

Arbitration (looming overrides phototaxis):
    frozen  -> both leg amplitudes 0; the phototaxis policy and steering state are skipped entirely
    otherwise -> phototaxis exactly as in sim.run (brain + W matrix + ridge decoder + PD steering)

sim.py is untouched; this module re-creates its setup so the two can be compared directly.
"""
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .brain import LIFBrain
from .config import Config
from .control import Steering
from .decoder import RETINO_PATH, load_or_train, train_retinotopic
from .looming import FreezeTrigger, LoomingFrontEnd, ThreatDisc, observe
from .looming_radial import HybridFreezeTrigger, RadialLoomingFrontEnd
from .policies import GeometricPolicy, VisionPolicy
from .retinotopy import Retinotopy
from .vision import Eyes
from .world import World


@dataclass(frozen=True)
class HybridParams:
    theta: float = 0.05          # freeze threshold on the 50 ms averaged signal (clean scene; calibrate per noise level!)
    sigma: float = 0.0           # simulated photoreceptor noise (fraction of peak edge drive)
    flicker: float = 0.0         # simulated 5 Hz background flicker depth
    seed: int = 0
    theta_rate: float | None = None   # radial triggers: thresholds of the rate / cumulative channel; None -> channel_thresholds() (both must be given together)
    theta_cum: float | None = None
    centre_deg: float = 15.0               # trigger "graded_hybrid": radial front-end within +-centre_deg of the heading, graded DNp01 outside (16.35)
    graded_lc_scale: float = 8.0           # trigger "graded": scale of DNp01's excitatory LPLC2/LC4 inputs (PROJECT_STATE 16.32; x8 since 16.39, was x2)
    graded_inh_scale: float = 0.15         # trigger "graded": scale of DNp01's inhibitory inputs (PROJECT_STATE 16.31)
    graded_pvlp010_scale: float = 1.0      # trigger "graded": extra scale of PVLP010 -> DNp01 inhibition, on top of graded_inh_scale (16.39, opt-in)
    graded_theta_x: float | None = None   # trigger "graded": threshold on DNp01 membrane x instead of rate > 0.5 (PROJECT_STATE 16.30)


@dataclass
class HybridResult:
    log: pd.DataFrame
    stop_step: int | None
    final_dist: float
    start_dist: float
    min_clearance: float = float("nan")
    n_freezes: int = 0
    first_freeze_ms: float | None = None
    tumble_cutoff: bool = False                 # the tumble safety cutoff of the jump escape fired

    @property
    def collided(self):
        return bool(self.min_clearance < 0) if not np.isnan(self.min_clearance) else None


TRIGGERS = ("hybrid_b", "cumulative", "rate", "freeze", "graded", "graded_hybrid", "graded_compete")   # graded: DNp01 of the graded MaleCNS model (flysim.dual_brain, opt-in)
# Two-stage escape (DEFAULT escape="jump"; escape=None or "freeze" gives the original freeze-only behaviour): on the first trigger, freeze ESC_FREEZE_S (startle), then act for ESC_ACT_S, then fall back to the normal arbitration.
#   'backward': both sides at -0.5 (negative drive reverses the CPG -> backward walking)
#   'swerve'  : pivot away from the threat (one side forward, one side reversed) until the heading has turned 180 deg, then forward at 1.0; the pivot may not finish within ESC_ACT_S
SWERVES = {"swerve": (np.pi, 1.0), "swerve90": (np.pi / 2, 1.0), "swerve90_fast": (np.pi / 2, 1.5)}   # name -> (pivot angle, run amplitude); 1.5 was checked to be stable (no NaN, 1.4x the 1.0 speed)
#   'jump', 'jump_fast', 'jump_legacy': ESC_FREEZE_S freeze, then for JUMP_S the fly body is given a take-off velocity (see JUMPS) up and away from the threat centre, legs idle, angular velocity zeroed (stays upright).
#                        This is a physics shortcut (velocity set on the free joint every control step), not a muscle model.
# name -> (take-off speed mm/s, launch elevation deg, zero angular velocity during the impulse, tumble cutoff deg or None)
#   'jump'        stable dash (default): 0.15 m/s, 15 deg, no rotation (thorax tilt <= ~18 deg, ~8-17 mm moved)
#   'jump_fast'   2.0 m/s, 15 deg (about 100x the walking speed; the physics crashed in 4/10 runs with the old 45 deg version)
#   'jump_legacy' the first version, kept for comparison: 0.3 m/s, 45 deg, rotation not zeroed, no cutoff (threw the fly ~40 mm and kept it sliding)
# Tumble safety cutoff: while the impulse is applied and for TUMBLE_SETTLE_S after it, whenever the thorax tilt exceeds the cutoff the impulse stops and the angular velocity is zeroed (defensive net against future speed/angle changes).
TUMBLE_DEG = 30.0
TUMBLE_SETTLE_S = 0.3        # the cutoff keeps watching the tilt for this long after the impulse (the tilt builds up on landing, after the 100 ms window)
JUMPS = {"jump": (150.0, 15.0, True, TUMBLE_DEG), "jump_fast": (2000.0, 15.0, True, TUMBLE_DEG), "jump_legacy": (300.0, 45.0, False, None), "mecanum": (2000.0, 0.0, True, TUMBLE_DEG)}
#   'mecanum'     opt-in Mecanum-car proxy: 50 ms freeze, then a flat (0 deg) 2.0 m/s dash away from the threat for 100 ms; the body is pushed, no wheel model
ESC_FREEZE_OVERRIDE = {"mecanum": 0.05}
JUMP_S = 0.1
ESCAPES = (None, "freeze", "backward") + tuple(SWERVES) + tuple(JUMPS)
ESC_FREEZE_S, ESC_ACT_S, ESC_BACK_AMP, ESC_RUN_AMP = 0.1, 0.5, -0.5, 1.0
TAU_CUM_MS = 500.0                    # time constant of the cumulative channel (RadialLoomingFrontEnd default tau_size_ms)


_TH_CACHE = {}


def _baseline_max(fe, sigma, flicker, dt_ms, seed, T_ms=5000.0):
    """Largest rate / cumulative / legacy-average value of a front-end over 5 s without a threat at the given noise level (start-up ignored)."""
    rng = np.random.default_rng(seed); mx = {"avg": 0.0, "cum": 0.0}
    for i in range(int(T_ms / dt_ms)):
        f = fe.update(observe(None, 0.0, i * dt_ms / 1000.0, rng, sigma, flicker))
        if i > 50:
            mx["avg"] = max(mx["avg"], f["avg"]); mx["cum"] = max(mx["cum"], f.get("cum", 0.0))
    return mx


def channel_thresholds(hp: HybridParams, dt_ms: float):
    """(theta_rate, theta_cum) for the radial front-end. Explicit values in `hp` win. Otherwise 1.3 x the maximum of each channel over 5 s without a threat, at the noise level of the scene
    (hp.sigma, hp.flicker); in a clean scene (no noise) the thresholds would be arbitrary, so they use the noise level at which the LEGACY trigger's calibrated threshold (1.3 x max of its
    averaged signal) equals hp.theta, i.e. both triggers get the same false-positive margin."""
    if hp.theta_rate is not None and hp.theta_cum is not None:
        return hp.theta_rate, hp.theta_cum
    key = (hp.theta, hp.sigma, hp.flicker, round(dt_ms, 6), hp.seed)
    if key in _TH_CACHE:
        return _TH_CACHE[key]
    sigma = hp.sigma
    if hp.sigma == 0 and hp.flicker == 0:
        lo, hi = 1e-4, 2.0
        for _ in range(22):
            mid = 0.5 * (lo + hi); th_old = 1.3 * _baseline_max(LoomingFrontEnd(dt_ms=dt_ms), mid, 0.0, dt_ms, hp.seed + 1)["avg"]
            lo, hi = (mid, hi) if th_old < hp.theta else (lo, mid)
        sigma = 0.5 * (lo + hi)
    m = _baseline_max(RadialLoomingFrontEnd(dt_ms=dt_ms, tau_ms=120.0), sigma, hp.flicker, dt_ms, hp.seed + 1); _TH_CACHE[key] = (1.3 * m["avg"], 1.3 * m["cum"]); return _TH_CACHE[key]


def _tilt(world):
    """Angle (deg) between the thorax z axis and the world z axis (0 = upright, 90 = on its side)."""
    q = world.mj_d.xquat[world._thorax]; return float(np.degrees(np.arccos(np.clip(1 - 2 * (q[1] ** 2 + q[2] ** 2), -1, 1))))


def run_hybrid(mode: str, cfg: Config = Config(), threat: ThreatDisc | None = None, hp: HybridParams = HybridParams(),
               verbose: bool = False, n_steps: int | None = None, trigger: str = "graded_hybrid", escape: str | None = "jump") -> HybridResult:
    if escape not in ESCAPES:
        raise ValueError(f"unknown escape {escape!r}, expected one of {ESCAPES}")
    if mode not in ("geometric", "vision"):
        raise ValueError(f"unknown mode {mode!r}")
    if trigger not in TRIGGERS:
        raise ValueError(f"unknown trigger {trigger!r}, expected one of {TRIGGERS}")
    brain = LIFBrain(cfg.lif)
    world = World(cfg.sim.light_pos, cfg.sim.light_radius, enable_vision=(mode == "vision"),
                  cpg_freq=cfg.sim.cpg_freq, color=cfg.sim.light_color)
    retino = Retinotopy(brain, cfg.retino)
    dec = load_or_train(RETINO_PATH, train_retinotopic, brain, retino)
    if mode == "geometric":
        policy = GeometricPolicy(brain, retino, dec)
    else:
        eyes = Eyes(world, cfg)
        policy = VisionPolicy(brain, retino, eyes, dec, cfg)
    ctl = cfg.control
    if mode == "vision":
        ctl = replace(ctl, stop_dist=cfg.vision.stop_dist)
    steer = Steering(ctl)

    dt = float(getattr(world.controller, "timestep", 1e-4))
    ue = cfg.control.update_every
    ms = ue * dt * 1000.0
    gl = None
    fe = None
    if trigger in ("graded", "graded_hybrid", "graded_compete"):                     # PROJECT_STATE 16.28: the graded brain's DNp01 decides (graded_hybrid: only off-centre, 16.35)
        from .dual_brain import GradedLoom
        gl = GradedLoom(warm_steps=120, theta_x=hp.graded_theta_x, inh_scale=hp.graded_inh_scale, lc_scale=hp.graded_lc_scale,
                        pvlp010_scale=hp.graded_pvlp010_scale)
    if trigger == "graded":
        pass
    elif trigger == "freeze":                                       # original behaviour, unchanged
        fe = LoomingFrontEnd(dt_ms=ms); _tr = FreezeTrigger(hp.theta); fire = lambda t, f: _tr.update(t, f["avg"])
    else:
        th_r, th_c = channel_thresholds(hp, ms); fe = RadialLoomingFrontEnd(dt_ms=ms, tau_ms=120.0)
        if trigger == "rate": _tr = FreezeTrigger(th_r); fire = lambda t, f: _tr.update(t, f["avg"])
        elif trigger == "cumulative": _tr = FreezeTrigger(th_c); fire = lambda t, f: _tr.update(t, f["cum"])
        else: _tr = HybridFreezeTrigger(th_c, th_r, retrigger="rate"); fire = lambda t, f: _tr.update(t, f["cum"], f["avg"])
    rng = np.random.default_rng(hp.seed)
    amps = (cfg.control.base_fwd, cfg.control.base_fwd)
    log, stop_step, dist = [], None, world.dist_to_light()
    start_dist = dist
    esc_t0, esc_done, esc_h, esc_turned, esc_away = None, False, None, 0.0, 1.0
    fz_s, act_s = (ESC_FREEZE_S, JUMP_S) if escape in JUMPS else (ESC_FREEZE_S, ESC_ACT_S)
    fz_s = ESC_FREEZE_OVERRIDE.get(escape, fz_s)
    if escape == "freeze": escape = None
    tumble_cut, esc_end = False, None
    jdof = next((int(world.mj_m.jnt_dofadr[j]) for j in range(world.mj_m.njnt) if world.mj_m.jnt_type[j] == 0), 0)   # first free joint = the fly body
    for step in range(n_steps or cfg.sim.n_steps):
        if step % ue == 0:
            t = step * dt
            pos = world.fly_pos()
            geo, clr = threat.geometry(t, pos, world.heading()) if threat else (None, None)
            if gl is not None:
                lum = gl.luminance(np.degrees(world.bearing_to_light()),
                                   None if geo is None else (-np.degrees(geo[1]), 0.0, np.degrees(geo[0])))
                if step == 0:
                    gl.reset(lum)                                   # adapted to the first frame (no onset response)
                (dl, dr), frozen = gl.loom_step(lum)
                f = {"mL": dl, "mR": dr, "avg": max(dl, dr), "cum": np.nan}
            if fe is not None:                                      # radial front-end, updated every step (its trigger is stateful)
                e = observe(None if geo is None else geo[0], 0.0 if geo is None else geo[1], t, rng, hp.sigma, hp.flicker)
                fr = fe.update(e); r_frozen = fire(t, fr)
                if gl is None:
                    f, frozen = fr, r_frozen
                elif trigger == "graded_compete":                   # both detectors every step, first to fire wins (16.38)
                    if r_frozen:
                        f = {**f, "cum": 0.5 if frozen else 1.0}    # M_cum 1 = front-end, 0.5 = both in the same step
                    frozen = frozen or r_frozen
                elif geo is not None and abs(np.degrees(geo[1])) <= hp.centre_deg:
                    # shortcut: threat azimuth taken from the simulation's geometry (oracle), on a robot it would come from the camera
                    f, frozen = {**f, "cum": 1.0}, r_frozen         # M_cum = 1 marks steps decided by the front-end
            dist = world.dist_to_light()
            esc_amps = None
            if escape:
                h = world.heading()
                if esc_t0 is None and frozen and not esc_done:           # first trigger starts the sequence; the trigger is ignored until it ends
                    esc_t0, esc_turned, esc_end, esc_away = t, 0.0, t + fz_s + act_s, (-1.0 if geo is None or geo[1] > 0 else 1.0)   # threat on the left (bearing > 0) -> turn right
                if esc_t0 is not None:
                    esc_turned += (h - esc_h + np.pi) % (2 * np.pi) - np.pi if esc_h is not None else 0.0
                    te = t - esc_t0
                    if te < fz_s:
                        esc_amps, frozen = (0.0, 0.0), True
                    elif te < fz_s + act_s:
                        frozen = False
                        if escape == "backward":
                            esc_amps = (ESC_BACK_AMP, ESC_BACK_AMP)
                        elif escape in JUMPS:
                            esc_amps = (0.0, 0.0)
                            away = pos[:2] - np.asarray(threat.center if threat else (pos[0] + 1.0, pos[1]), dtype=float); away = away / (np.linalg.norm(away) + 1e-9)
                            v, el, zero_ang, cut = JUMPS[escape]; el = np.radians(el)
                            if cut is not None and _tilt(world) > cut: tumble_cut = True       # tumble safety cutoff: no more impulse for the rest of the window, spin damped
                            if tumble_cut: world.mj_d.qvel[jdof + 3:jdof + 6] = 0.0
                            else:
                                if zero_ang: world.mj_d.qvel[jdof + 3:jdof + 6] = 0.0
                                world.mj_d.qvel[jdof:jdof + 3] = v * np.array([np.cos(el) * away[0], np.cos(el) * away[1], np.sin(el)])
                        elif abs(esc_turned) < SWERVES[escape][0]:       # pivot: left turn (+) = left side reversed
                            esc_amps = (-1.0, 1.0) if esc_away > 0 else (1.0, -1.0)
                        else:
                            esc_amps = (SWERVES[escape][1],) * 2
                    else:
                        esc_t0, esc_done = None, True                    # sequence over: normal arbitration (a still-active trigger freezes as before)
                if escape in JUMPS and JUMPS[escape][3] is not None and esc_end is not None and t < esc_end + TUMBLE_SETTLE_S and _tilt(world) > JUMPS[escape][3]:
                    tumble_cut = True; world.mj_d.qvel[jdof + 3:jdof + 6] = 0.0     # tumble safety cutoff (impulse window + settle time)
                esc_h = h
            if esc_amps is not None:
                amps = esc_amps
            elif frozen:
                amps = (0.0, 0.0)                                   # freeze; phototaxis suppressed completely
            else:
                d = policy.decide(world)
                used = d.dist if d.dist is not None else dist
                steer.update(d.turn, used, d.bearing)
                amps = (steer.left_amp, steer.right_amp)
                if steer.stopped and stop_step is None:
                    stop_step = step
                    if verbose:
                        print(f"  STOPPED step={step} dist={dist:.3f}")
            log.append((t, pos[0], pos[1], world.heading(), f["mL"], f["mR"], f["avg"], int(frozen), np.nan if clr is None else clr, dist, f.get("cum", np.nan), _tilt(world)))
        if stop_step is not None and step - stop_step > 1000:
            break
        try:
            world.step(*amps)
        except Exception as ex:                                     # same behaviour as sim.run
            print(f"  simulation error at step {step}: {ex}")
            break
    final = world.dist_to_light()
    if mode == "vision":
        eyes.close()
    world.close()
    df = pd.DataFrame(log, columns=["t", "x", "y", "heading", "M_L", "M_R", "M_avg", "frozen", "clearance", "dist_light", "M_cum", "tilt_deg"])
    fr = df.frozen.values.astype(int)
    on = np.where(np.diff(fr) == 1)[0]
    act = df[df.clearance.notna()]
    return HybridResult(df, stop_step, final, start_dist,
                        float(act.clearance.min()) if len(act) else float("nan"),
                        int(len(on)), None if len(on) == 0 else float(df.t.values[on[0] + 1] * 1000), tumble_cut)
