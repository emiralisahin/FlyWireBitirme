"""FlyGym physics demo videos (rendered, top + side view): the hybrid model with the virtual looming disc shown as a real translucent cylinder in the MuJoCo scene.

    python scripts/make_flygym_demo.py --clips loom,phototaxis,control [--seconds 10] [--out outputs/demo_for_advisor/03_flygym]

  loom        verified collision scenario (fly at rest at (0.5, 0), disc centred at (5.5, +1.5) growing 0.3 -> 3.6 over 0.5 s, gone at 0.55 s), hybrid-B trigger  -> freeze before the collision
  phototaxis  no threat, light at (9, 6), hybrid-B trigger active (must not freeze)                                                                          -> walks toward the light and stops
  control     the same scenario as `loom` without any freeze                                                                                                 -> collision
The loop replicates flysim.sim_hybrid.run_hybrid (geometric mode, same front-end, thresholds, trigger and Steering); the first 1.5 s are shown in slow motion (x0.33) because the action is over in about a second.
Overlays: simulated time, FREEZE while the trigger is active, COLLISION once the clearance is negative. Rendering: mujoco.Renderer, offscreen, about 2 ms per frame.
"""
import os; os.environ.setdefault("FLYSIM_DATA", "flywire")   # Demos 1-5 stay on FlyWire (PROJECT_STATE 16.37)
import argparse, subprocess, sys, time
import torch
from pathlib import Path

import cv2
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.brain import LIFBrain
from flysim.config import COLORS, Config
from flysim.control import Steering
from flysim.decoder import RETINO_PATH, load_or_train, train_retinotopic
from flysim.looming import ThreatDisc, observe
from flysim.looming_radial import HybridFreezeTrigger, RadialLoomingFrontEnd
from flysim.policies import GeometricPolicy
from flysim.retinotopy import Retinotopy
from flysim.brain_map import BrainMap, BrainReadout, EscapeState, glow
from flysim.sim_hybrid import ESC_FREEZE_S, JUMP_S, JUMPS, HybridParams, _tilt, channel_thresholds
from flysim.world import ArenaWithLight, World, _contact_placements
from flygym_gymnasium import Fly
from flygym_gymnasium.examples.locomotion import HybridTurningController

FONT = cv2.FONT_HERSHEY_SIMPLEX; PW, PH, MW, BANNER, FPS_OUT = 480, 360, 560, 64, 30; SLOWMO_UNTIL, SLOWMO = 1.5, 3


class ArenaWithThreat(ArenaWithLight):
    """Light arena + a flat translucent cylinder that visualises the virtual looming disc (no contact: the disc is virtual, only drawn)."""
    def __init__(self, light_pos, radius, rgba, threat_center):
        super().__init__(light_pos, radius, rgba)
        if threat_center is not None:
            b = self.root_element.worldbody.add("body", name="threat_body", pos=[threat_center[0], threat_center[1], 0.02])
            b.add("geom", name="threat_geom", type="cylinder", size=[0.3, 0.02], rgba=[1.0, 0.15, 0.1, 0.55], contype=0, conaffinity=0, mass=0)


class DemoWorld(World):
    def __init__(self, light_pos, threat_center, radius=0.6, cpg_freq=24.0, color="yellow"):          # World.__init__ with the threat arena
        self.light_pos = np.asarray(light_pos, dtype=float)
        fly = Fly(name="fly0", enable_vision=False, render_raw_vision=False, contact_sensor_placements=_contact_placements())
        arena = ArenaWithThreat(self.light_pos, radius, COLORS[color][0], threat_center)
        self.controller = HybridTurningController(fly=fly, cameras=[], arena=arena, intrinsic_freqs=np.ones(6) * cpg_freq); self.controller.reset()
        ph = self.controller.physics; self.mj_m, self.mj_d = ph.model.ptr if hasattr(ph.model, "ptr") else ph.model, ph.data.ptr if hasattr(ph.data, "ptr") else ph.data
        self._light_body = mujoco.mj_name2id(self.mj_m, mujoco.mjtObj.mjOBJ_BODY, "light_target")
        self._thorax = next((i for i in range(self.mj_m.nbody) if "thorax" in self.mj_m.body(i).name.lower()), 0)
        self.threat_gid = mujoco.mj_name2id(self.mj_m, mujoco.mjtObj.mjOBJ_GEOM, "threat_geom") if threat_center is not None else -1

    def set_threat(self, radius):
        if self.threat_gid >= 0:
            if radius is None: self.mj_m.geom_rgba[self.threat_gid, 3] = 0.0
            else: self.mj_m.geom_size[self.threat_gid, 0] = radius; self.mj_m.geom_rgba[self.threat_gid, 3] = 0.55


def put(img, s, org, scale=0.6, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA); cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def title_card(lines, size):
    im = np.full((size[1], size[0], 3), 255, np.uint8)
    for k, (s, sc, th) in enumerate(lines):
        (tw, _), _ = cv2.getTextSize(s, FONT, sc, th); cv2.putText(im, s, ((size[0] - tw) // 2, size[1] // 3 + k * 40), FONT, sc, (20, 20, 20), th, cv2.LINE_AA)
    return im


SPEC = {"loom": ("03a_loom_jump", "Hybrid B + escape: freeze (startle), then dash away", "Disc (red) grows at the fly. FREEZE 100 ms, then DASH away (0.15 m/s, 15 deg, physics shortcut), no collision, phototaxis resumes."),
        "phototaxis": ("03b_phototaxis", "Phototaxis, no looming: the fly walks toward the light", "No threat. Expected: the fly turns toward the yellow light and stops near it, with no freeze."),
        "control": ("03c_control_collision", "Control (no freeze): the fly collides", "Same disc, freeze disabled. Expected: COLLISION when the disc reaches the fly.")}


def run_clip(kind, seconds, out_dir):
    name, headline, expect = SPEC[kind]; cfg = Config(); dt = 1e-4; ue = cfg.control.update_every; ms = ue * dt * 1000.0
    center = None if kind == "phototaxis" else (5.5, 1.5); light = (9.0, 6.0, 0.8) if kind == "phototaxis" else cfg.sim.light_pos
    threat = None if center is None else ThreatDisc(center=center)
    world = DemoWorld(light, center, cfg.sim.light_radius, cfg.sim.cpg_freq, cfg.sim.light_color); brain = LIFBrain(cfg.lif); retino = Retinotopy(brain, cfg.retino)
    policy = GeometricPolicy(brain, retino, load_or_train(RETINO_PATH, train_retinotopic, brain, retino)); steer = Steering(cfg.control)
    th_r, th_c = channel_thresholds(HybridParams(), ms); fe = RadialLoomingFrontEnd(dt_ms=ms, tau_ms=120.0); trig = None if kind == "control" else HybridFreezeTrigger(th_c, th_r, retrigger="rate"); rng = np.random.default_rng(0)
    ro = BrainReadout(brain, cfg.lif.dt); bmap = BrainMap((MW, PH)); esc = EscapeState(); I_base = torch.zeros(brain.N, device=brain.dev); I_base[brain.inL] = brain.p.base_current; I_base[brain.inR] = brain.p.base_current
    dn_hold, k_ctl, glows, label = 0.0, 0, (0.0, 0.0, 0.0), "SAFE"
    m, d = world.mj_m, world.mj_d; m.vis.map.zfar = 10.0; ren = mujoco.Renderer(m, PH, PW)   # default far plane (3 x extent) blanks the view beyond camera distance ~40 (tracking camera pulls back to 60)
    top = mujoco.MjvCamera(); top.type = mujoco.mjtCamera.mjCAMERA_FREE; side = mujoco.MjvCamera(); side.type = mujoco.mjtCamera.mjCAMERA_FREE
    mid = np.array([4.5, 3.0 if kind == "phototaxis" else 1.0, 0.0]); top.lookat[:] = mid; top.distance, top.azimuth, top.elevation = (30.0 if kind == "phototaxis" else 24.0), 90, -90
    side.lookat[:] = mid; side.distance, side.azimuth, side.elevation = (30.0 if kind == "phototaxis" else 22.0), -90, -22
    amps = (cfg.control.base_fwd, cfg.control.base_fwd); frames, next_t, collided, frozen, min_clr, freeze_log, first_freeze = [], 0.0, False, False, np.inf, [], None; t_wall = time.time(); n_steps = int(seconds / dt); esc_t0, esc_done, jumping, tumble_cut = None, False, False, False; jdof = next((int(m.jnt_dofadr[j]) for j in range(m.njnt) if m.jnt_type[j] == 0), 0)
    for step in range(n_steps):
        if step % ue == 0:
            t = step * dt; pos = world.fly_pos(); geo, clr = threat.geometry(t, pos, world.heading()) if threat else (None, None)
            e = observe(None if geo is None else geo[0], 0.0 if geo is None else geo[1], t, rng, 0.0, 0.0); f = fe.update(e)
            frozen = bool(trig.update(t, f["cum"], f["avg"])) if trig else False
            if frozen and first_freeze is None: first_freeze = t
            jumping = False
            if kind == "loom":                                      # same two-stage escape as sim_hybrid (default escape='jump'): freeze, then a take-off velocity for JUMP_S
                if esc_t0 is None and frozen and not esc_done: esc_t0 = t
                if esc_t0 is not None:
                    te = t - esc_t0
                    if te < ESC_FREEZE_S: frozen = True
                    elif te < ESC_FREEZE_S + JUMP_S: frozen, jumping = False, True
                    else: esc_t0, esc_done = None, True
            freeze_log.append(frozen)
            if clr is not None:
                min_clr = min(min_clr, clr); collided = collided or clr < 0
            if jumping:
                away = pos[:2] - np.asarray(center, dtype=float); away = away / (np.linalg.norm(away) + 1e-9); v, el, zero_ang, cut = JUMPS["jump"]; el = np.radians(el); amps = (0.0, 0.0)
                if cut is not None and _tilt(world) > cut: tumble_cut = True        # same tumble safety cutoff as sim_hybrid
                if tumble_cut: d.qvel[jdof + 3:jdof + 6] = 0.0
                else: d.qvel[jdof + 3:jdof + 6] = 0.0 if zero_ang else d.qvel[jdof + 3:jdof + 6]; d.qvel[jdof:jdof + 3] = v * np.array([np.cos(el) * away[0], np.cos(el) * away[1], np.sin(el)])
            elif frozen: amps = (0.0, 0.0)
            else:
                dec = policy.decide(world); steer.update(dec.turn, world.dist_to_light(), dec.bearing); amps = (steer.left_amp, steer.right_amp)
            R = None if (threat is None or t > threat.t_end) else threat.r0 + (threat.r1 - threat.r0) * min(t / threat.t_grow, 1.0); world.set_threat(R)
            k_ctl += 1
            if k_ctl % 3 == 1: dn_hold = ro.dnp01(I_base, min(5.0 * f["cum"] / th_c, 12.0), 30)          # DNp01 readout (LIF run with current into LC4 + LPLC2), every 3rd control step, held in between
            label = esc.update(t, frozen=frozen, jumping=jumping)                                         # the REAL flags of this loop (same arbitration as sim_hybrid), so the map is synced with the physics
            glows = (glow(f["avg"], th_r), glow(f["cum"], th_c), float(np.clip(dn_hold / 1000.0, 0, 1)))
            if t >= next_t:
                next_t += 1.0 / FPS_OUT; imgs = []
                if kind == "loom":                                  # tracking camera: midpoint of fly and disc, pulls back as the fly jumps away (cap 60) so both stay visible
                    sep = float(np.linalg.norm(pos[:2] - np.asarray(center))); mid_xy = 0.5 * (pos[:2] + np.asarray(center))
                    for cam, base in ((top, 24.0), (side, 22.0)): cam.lookat[:] = (mid_xy[0], mid_xy[1], 0.0); cam.distance = float(np.clip(base + 1.0 * max(sep - 6.0, 0.0), base, 60.0))
                for cam in (top, side): ren.update_scene(d, camera=cam); imgs.append(cv2.cvtColor(ren.render().copy(), cv2.COLOR_RGB2BGR))
                put(imgs[0], "top view", (8, 22), 0.55); put(imgs[1], "side view", (8, 22), 0.55); put(imgs[0], f"t={t:5.2f} s", (PW - 130, 22), 0.6)
                put(imgs[1], "FREEZE" if frozen else "JUMP" if jumping else "GO", (PW - 150, 34), 1.0, (60, 60, 255) if frozen else (60, 200, 255) if jumping else (90, 220, 90), 2)
                if clr is not None: put(imgs[0], f"clearance {clr:+.2f}", (8, PH - 12), 0.5, (120, 220, 255))
                if collided: put(imgs[0], "COLLISION", (PW // 2 - 110, PH // 2), 1.2, (60, 60, 255), 3)
                if t < SLOWMO_UNTIL: put(imgs[1], f"slow motion x{1 / SLOWMO:.2f} until t={SLOWMO_UNTIL} s", (8, PH - 12), 0.45, (200, 200, 200))
                ban = np.full((BANNER, PW * 2 + MW, 3), 20, np.uint8); put(ban, headline, (10, 26), 0.75, (255, 255, 255), 2); put(ban, expect, (10, 52), 0.47, (120, 220, 255))
                frames.append((t, np.vstack([ban, np.hstack(imgs + [bmap.render(t, glows[0], glows[1], glows[2], label)])])))
        try: world.step(*amps)
        except Exception as ex: print("simulation error:", ex); break
    end_pos = world.fly_pos()[:2].round(2); end_dist = world.dist_to_light(); world.close(); size = (PW * 2 + MW, PH + BANNER); tmp = out_dir / f"_{name}_tmp.mp4"; vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), FPS_OUT, size)
    card = title_card([("FlyGym physics demo", 1.1, 2), (headline, 0.75, 1), ("hybrid B trigger" if kind != "control" else "no escape reflex (control)", 0.65, 1), ("fly: FlyGym/MuJoCo, brain: FlyWire LIF; the disc is virtual (drawn)", 0.5, 1)], size)
    for _ in range(int(1.5 * FPS_OUT)): vw.write(card)
    for t, fr in frames:
        for _ in range(SLOWMO if t < SLOWMO_UNTIL else 1): vw.write(fr)
    vw.release(); import imageio_ffmpeg
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(tmp), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", str(out_dir / f"{name}.mp4")], check=True); tmp.unlink()
    pick = next((fr for t, fr in frames if t > 0.45), frames[len(frames) // 3]) if kind != "phototaxis" else frames[len(frames) // 3][1]; cv2.imwrite(str(out_dir / f"{name}_still.png"), pick)
    fz = np.array(freeze_log); on = np.where(np.diff(np.r_[0, fz.astype(int)]) == 1)[0]
    print(f"{name}: {seconds:.0f} s simulated in {time.time() - t_wall:.0f} s | min clearance {'n/a' if np.isinf(min_clr) else f'{min_clr:+.2f}'} | collision {collided} | first freeze {None if first_freeze is None else round(first_freeze * 1000)} ms | freezes {len(on)}, frozen {fz.sum() * ms / 1000:.2f} s | fly ends at {end_pos}, distance to the light {end_dist:.2f}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--clips", default="loom,phototaxis,control"); ap.add_argument("--seconds", type=float, default=10.0); ap.add_argument("--out", default="outputs/demo_for_advisor/03_flygym"); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for k in a.clips.split(","): run_clip(k, a.seconds, out)


if __name__ == "__main__":
    main()
