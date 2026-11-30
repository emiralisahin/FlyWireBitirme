"""Streamlit demo: a FlyWire-connectome brain steers a simulated fly to a colored light.

    venv_flygym\\Scripts\\python.exe -m streamlit run app.py

The jury picks the light's color and position and the fly's initial heading. The simulation runs
in a subprocess (flysim.job) and this page polls its progress file.
"""
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from flysim.config import COLORS, OUTPUT_DIR, ROOT  # noqa: E402
from flysim.job import START  # noqa: E402

STOP_ZONE = 1.2          # observed true distance at which the fly stops (see "About")
MIN_LIGHT_DIST = 2.0     # nearer than this the fly is already inside its braking zone
JOBS_DIR = OUTPUT_DIR / "app_jobs"

st.set_page_config(page_title="Fly light-seeking demo", layout="wide")


# ----------------------------------------------------------------------------- geometry
def rot(v, deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def world_to_fly_frame(light_xy, heading_deg):
    """The simulator always starts the fly facing +x; rotate the light the opposite way instead
    of rotating the fly (equivalent on a flat arena with a color-only target)."""
    s = np.array(START)
    return s + rot(np.asarray(light_xy) - s, -heading_deg)


def fly_frame_to_world(xy, heading_deg):
    s = np.array(START)
    return s + rot(np.asarray(xy) - s, heading_deg)


def hex_of(color):
    r, g, b, _ = COLORS[color][0]
    return "#%02x%02x%02x" % (int(r * 255), int(g * 255), int(b * 255))


def arena_figure(light_xy, heading_deg, color, path=None, title=""):
    fig, ax = plt.subplots(figsize=(6, 6))
    s = np.array(START)
    if path is not None and len(path) > 1:
        p = np.array(path)
        ax.plot(p[:, 0], p[:, 1], "-", color="#1f77b4", lw=1.6, label="fly path")
        ax.plot(*p[-1], "s", color="#d62728", ms=8, label="fly now / end")
    ax.plot(*s, "o", color="#2ca02c", ms=9, label="start")
    d = rot([1, 0], heading_deg) * 0.9
    ax.annotate("", xy=s + d, xytext=s, arrowprops=dict(arrowstyle="-|>", color="#2ca02c", lw=2))
    ax.add_patch(plt.Circle(light_xy, STOP_ZONE, fill=False, ls="--", color="gray", alpha=.6,
                            label=f"stop zone (~{STOP_ZONE})"))
    ax.plot(*light_xy, "*", color=hex_of(color), mec="black", ms=26, label=f"{color} light")
    pts = np.vstack([s, light_xy] + ([np.array(path)] if path is not None and len(path) else []))
    pad = 1.5
    lo, hi = pts.min(0) - pad, pts.max(0) + pad
    c, half = (lo + hi) / 2, max(hi - lo) / 2
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_aspect("equal")
    ax.grid(alpha=.3)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title)
    return fig


# ----------------------------------------------------------------------------- sidebar
st.title("Connectome-driven fly: find the light")
st.caption("A leaky integrate-and-fire network built from the FlyWire connectome turns what the "
           "fly's two compound eyes see into steering. Distance and bearing both come from the "
           "rendered eye images.")

with st.sidebar:
    st.header("Scenario")
    # No form: every edit reruns the page so the preview follows the inputs. A finished result is
    # shown only while the inputs still match the run that produced it (see the results section).
    color = st.selectbox("Light color", list(COLORS), index=0,
                         help="Red and orange are not offered: the fly's own body and legs are "
                              "red/amber, so the vision would confuse them with the target.")
    st.caption("Why no red or orange? The fly's own body and legs are red and amber, so the "
               "vision cannot tell them apart from a red or orange target.")
    c1, c2 = st.columns(2)
    lx = c1.number_input("Light X", value=5.0, step=0.5, format="%.1f")
    ly = c2.number_input("Light Y", value=3.0, step=0.5, format="%.1f")
    heading = st.slider("Fly initial heading (deg)", -180, 180, 0, 15,
                        help="0 = facing +x, +90 = facing +y.")
    n_steps = st.select_slider("Max run length (physics steps)", [30000, 60000, 100000], 60000,
                               help="Most runs end after 4,000-30,000 steps, when the fly "
                                    "stops. The progress bar shows progress toward the light, "
                                    "not this limit.")
    record = st.checkbox("Record video", value=True)
    run_clicked = st.button("Run simulation", type="primary", use_container_width=True)
    st.caption(f"The fly starts at ({START[0]}, {START[1]}).")

light_xy = np.array([lx, ly])
rel = light_xy - np.array(START)
dist0 = float(np.hypot(*rel))
bearing = float((np.rad2deg(np.arctan2(rel[1], rel[0])) - heading + 180) % 360 - 180)

valid = dist0 >= MIN_LIGHT_DIST
side = "left" if bearing > 0 else "right" if bearing < 0 else "straight ahead"
st.info(f"Light is **{dist0:.1f}** units away, **{abs(bearing):.0f}° to the {side}** of the fly's "
        f"heading." if abs(bearing) > 0.5 else f"Light is **{dist0:.1f}** units away, straight ahead.")
if not valid:
    st.error(f"Place the light at least {MIN_LIGHT_DIST} units from the start.")

left, right = st.columns([1, 1])
preview_slot = left.empty()
status_slot = right.empty()
bar_slot = right.empty()
result_slot = right.container()

# ----------------------------------------------------------------------------- run
if run_clicked and valid:
    job_dir = JOBS_DIR / datetime.now().strftime("%Y%m%d_%H%M%S")
    job_dir.mkdir(parents=True, exist_ok=True)
    fly_light = world_to_fly_frame(light_xy, heading)
    (job_dir / "job.json").write_text(json.dumps(dict(
        light_x=float(fly_light[0]), light_y=float(fly_light[1]), color=color,
        n_steps=int(n_steps), record=bool(record))))
    log = open(job_dir / "log.txt", "w")
    proc = subprocess.Popen([sys.executable, "-m", "flysim.job", str(job_dir)], cwd=ROOT,
                            stdout=log, stderr=subprocess.STDOUT)
    st.session_state.update(job_dir=str(job_dir), heading=heading, color=color,
                            light_xy=light_xy.tolist(), sig=(color, lx, ly, heading))

    status_slot.info("Starting: building the brain, calibrating the eyes...")
    bar = bar_slot.progress(0.0, text="0% of the way to the light")
    best, d0 = 0.0, None     # progress never moves backwards (the fly may first turn away)
    while proc.poll() is None:
        pf = job_dir / "progress.json"
        if pf.exists():
            try:
                pr = json.loads(pf.read_text())
                d0 = pr["dist"] if d0 is None else d0
                frac = (d0 - pr["dist"]) / max(d0 - STOP_ZONE, 1e-6)   # same formula as ui_smoke
                best = max(best, min(max(frac, 0.0), 1.0))
                bar.progress(best, text=f"{best * 100:.0f}% of the way to the light")
                status_slot.info(f"step {pr['step']:,} / {pr['n_steps']:,}  ·  distance to light "
                                 f"{pr['dist']:.2f}" + ("  ·  stopped" if pr["stopped"] else ""))
                wp = [fly_frame_to_world(p, heading) for p in pr["path"]]
                fig = arena_figure(light_xy, heading, color, wp, "running...")
                preview_slot.pyplot(fig)
                plt.close(fig)
            except (json.JSONDecodeError, KeyError):
                pass            # file caught mid-write; next poll will get it
        time.sleep(1.0)
    log.close()
    bar_slot.empty()
    status_slot.empty()
    st.rerun()

# ----------------------------------------------------------------------------- results
job = st.session_state.get("job_dir")
stale = job is not None and st.session_state.get("sig") != (color, lx, ly, heading)
if stale:
    job = None          # inputs changed since the last run: show the live scenario preview instead
    status_slot.info("Inputs changed. Press **Run simulation** to run the new scenario.")
if job and (Path(job) / "error.json").exists():
    right.error("The simulation failed.")
    right.code(json.loads((Path(job) / "error.json").read_text())["error"])
elif job and (Path(job) / "result.json").exists():
    r = json.loads((Path(job) / "result.json").read_text())
    h, col, lxy = st.session_state["heading"], st.session_state["color"], np.array(st.session_state["light_xy"])
    wpath = [fly_frame_to_world(p, h) for p in r["trajectory"]]
    fig = arena_figure(lxy, h, col, wpath, "Fly path (world frame)")
    preview_slot.pyplot(fig)
    plt.close(fig)

    with result_slot:
        if r["stopped"]:
            st.success(f"Reached the light and stopped at step {r['stop_step']:,}.")
        else:
            st.warning("The fly did not stop within the time budget.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Start distance", f"{r['start_dist']:.2f}")
        m2.metric("Final distance (true)", f"{r['final_dist']:.2f}")
        m3.metric("Distance-estimate error", "n/a" if r["dist_rel_err"] != r["dist_rel_err"]
                  else f"{r['dist_rel_err'] * 100:.0f}% median")
        out = Path(job) / "out"
        vid = next((p for p in (out / "run.mp4", out / "run.gif") if p.exists()), None)
        if vid is not None:
            if vid.suffix == ".mp4":
                st.video(str(vid))
            else:
                st.image(str(vid))
            st.caption("Video is top-down in the fly-aligned frame (the fly starts facing right); "
                       "the plot on the left shows your world frame.")
else:
    fig = arena_figure(light_xy, heading, color, title="Scenario preview")
    preview_slot.pyplot(fig)
    plt.close(fig)
    if not stale:
        status_slot.write("Set a scenario in the sidebar and press **Run simulation**.")

with st.expander("About this demo, and what it does not claim"):
    st.markdown(f"""
**Pipeline.** Each eye is rendered and scanned for the target color. The position of the lit
ommatidia gives the light's bearing and their total area gives its distance. The bearing becomes
an input pattern on the FlyWire R7/R8 photoreceptor neurons; the network's descending-neuron
output is read out into a turn command, which sets the left/right leg amplitudes of the walker.

**Tested.** The yellow light from 8 start bearings (0°, ±45°, ±90°, ±135°, 180°) and 6 positions,
one run each: the fly stopped every time. Non-yellow colors were checked for clean detection
(no false positives, correct bearing/distance) but have **not** been run in closed loop across
the whole position grid.

**Limits you should know about.**
- The fly stops at a true distance of about **{STOP_ZONE}**, not exactly the 1.1 it aims for:
  the apparent size stops changing there, so closer distance cannot be resolved from it.
- Runs are single trials; the walker is not perfectly repeatable, so times vary run to run.
- A *moving* light and cluttered scenes were not tested. Only the five listed colors work.
- Search and path integration were verified only through end-to-end results, not tested separately.
- Heading is simulated by rotating the light around the fly (equivalent on this flat arena),
  not by rotating the fly.
""")
