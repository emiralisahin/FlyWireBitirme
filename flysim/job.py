"""Run one simulation described by a JSON file; write progress + results next to it.

    python -m flysim.job <job_dir>        (reads <job_dir>/job.json)

job.json: {light_x, light_y, color, n_steps, record, cpg_freq}   (light in the fly's frame:
the fly starts at START facing +x; the UI rotates user-facing world coordinates into this frame).
Writes progress.json while running and result.json at the end (or error.json on failure).
"""
import json
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

START = (0.5, 0.0)       # fly spawn position (x, y); heading +x


def main(job_dir: Path):
    job = json.loads((job_dir / "job.json").read_text())
    try:
        import flysim  # noqa: F401
        from flysim.config import Config
        from flysim.sim import run

        cfg = Config()
        sim = replace(cfg.sim, light_pos=(job["light_x"], job["light_y"], cfg.sim.light_pos[2]),
                      light_color=job["color"], n_steps=int(job["n_steps"]),
                      cpg_freq=float(job.get("cpg_freq", cfg.sim.cpg_freq)))
        cfg = replace(cfg, sim=sim)

        path, last = [], [0.0]

        def on_progress(step, dist, pos, stopped):
            path.append(pos)
            if time.time() - last[0] > 0.7:
                last[0] = time.time()
                (job_dir / "progress.json").write_text(json.dumps(
                    dict(step=step, n_steps=sim.n_steps, dist=dist, path=path, stopped=stopped)))

        r = run("vision", cfg, record=bool(job["record"]), verbose=False,
                out_dir=job_dir / "out", on_progress=on_progress)
        res = dict(stopped=r.stop_step is not None, stop_step=r.stop_step,
                   start_dist=r.start_dist, final_dist=r.final_dist, stop_true_dist=r.stop_true_dist,
                   dist_rel_err=r.dist_rel_err, near_bearing_err_deg=r.near_bearing_err_deg,
                   path=path, trajectory=r.trajectory[:, :2].tolist())
        (job_dir / "result.json").write_text(json.dumps(res))
    except Exception:
        (job_dir / "error.json").write_text(json.dumps(dict(error=traceback.format_exc())))
        raise


if __name__ == "__main__":
    main(Path(sys.argv[1]))
