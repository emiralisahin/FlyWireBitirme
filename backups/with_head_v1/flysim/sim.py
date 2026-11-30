"""Closed-loop simulation: world + policy + steering."""
from pathlib import Path
from dataclasses import dataclass, field, replace

import numpy as np

from .brain import LIFBrain
from .config import Config, OUTPUT_DIR
from .control import Steering
from .decoder import RETINO_PATH, load_or_train, train_retinotopic
from .outputs import save_trajectory, save_video
from .policies import GeometricPolicy, VisionPolicy
from .retinotopy import Retinotopy
from .vision import Eyes
from .world import TopDownCamera, World


@dataclass
class Result:
    trajectory: np.ndarray
    stop_step: int | None
    final_dist: float
    start_dist: float
    headings: list = field(default_factory=list)
    stop_true_dist: float = float('nan')   # true distance at the moment the stop command fired
    near_bearing_err_deg: float = float('nan')   # mean |used - true bearing| while dist < 1.5
    dist_rel_err: float = float('nan')   # median |est-true|/true over samples with true dist > 1.2
    first_sight_step: int | None = None  # vision: step of the first sighting of the target

    @property
    def approach_pct(self) -> float:
        return (1 - self.final_dist / self.start_dist) * 100


def run(mode: str, cfg: Config = Config(), tag: str | None = None,
        record: bool = True, verbose: bool = True, out_dir=None,
        on_progress=None) -> Result:
    brain = LIFBrain(cfg.lif)
    needs_vision = mode == "vision"

    world = World(cfg.sim.light_pos, cfg.sim.light_radius, enable_vision=needs_vision,
                   cpg_freq=cfg.sim.cpg_freq, color=cfg.sim.light_color,
                   head=cfg.head if needs_vision else None)
    if mode not in ("geometric", "vision"):
        raise ValueError(f"unknown mode {mode!r}")

    retino = Retinotopy(brain, cfg.retino)
    dec = load_or_train(RETINO_PATH, train_retinotopic, brain, retino)
    if mode == "geometric":
        policy = GeometricPolicy(brain, retino, dec)
    else:
        eyes = Eyes(world, cfg)
        policy = VisionPolicy(brain, retino, eyes, dec, cfg)

    ctl = cfg.control
    if mode == "vision":   # visual distance cannot resolve the geometric 0.7 stop
        ctl = replace(ctl, stop_dist=cfg.vision.stop_dist)
    steer = Steering(ctl)
    dist_err = []
    cam = TopDownCamera(world) if record else None
    frames, traj, headings = [], [], []
    near_err = []
    stop_true = float('nan')
    first_sight = None
    stop_step, dist = None, world.dist_to_light()
    start_dist = dist

    for step in range(cfg.sim.n_steps):
        if step % cfg.control.update_every == 0:
            dist = world.dist_to_light()
            d = policy.decide(world)
            if first_sight is None and getattr(policy, "sighted", False):
                first_sight = step
            used = d.dist if d.dist is not None else dist   # vision: estimate; geometric: truth
            if d.dist is not None and dist > 1.2:
                dist_err.append(abs(d.dist - dist) / dist)
            steer.update(d.turn, used, d.bearing)
            if on_progress is not None:
                p = world.fly_pos()
                on_progress(step, dist, (float(p[0]), float(p[1])), steer.stopped)
            if dist < 1.5:
                e = d.bearing - world.bearing_to_light()
                near_err.append(abs(np.rad2deg((e + np.pi) % (2 * np.pi) - np.pi)))
            if steer.stopped and stop_step is None:
                stop_step = step
                stop_true = dist
                if verbose:
                    print(f"  STOPPED step={step} dist={dist:.3f}")
            if verbose and step % 2000 == 0:
                p = world.fly_pos()
                print(f"  step {step:5d} pos=({p[0]:.2f},{p[1]:.2f}) dist={dist:.2f} "
                      f"{d.info} turn={steer.turn_ema:+.2f}")
        if stop_step is not None and step - stop_step > 1000:
            break
        try:
            world.step(steer.left_amp, steer.right_amp)
        except Exception as e:
            print(f"  simulation error at step {step}: {e}")
            break
        if step % cfg.sim.frame_every == 0:
            traj.append(world.fly_pos())
            headings.append(world.heading())
            if cam:
                frames.append(cam.frame())

    final_dist = world.dist_to_light()
    result = Result(np.array(traj), stop_step, final_dist, start_dist, headings, stop_true,
                    float(np.mean(near_err)) if near_err else float('nan'),
                    float(np.median(dist_err)) if dist_err else float('nan'), first_sight)

    if cam:
        cam.close()
    if needs_vision:
        eyes.close()
    world.close()

    if record:
        out = Path(out_dir) if out_dir else OUTPUT_DIR / (tag or mode)
        out.mkdir(parents=True, exist_ok=True)
        save_video(frames, str(out / "run"))
        if len(traj) > 1:
            save_trajectory(traj, cfg.sim.light_pos, cfg.control.stop_dist, str(out / "trajectory"),
                            title=f"{mode}: approach {result.approach_pct:.1f}%")
    if verbose:
        print(f"  start={start_dist:.2f} end={final_dist:.2f} approach={result.approach_pct:.1f}%")
    return result
