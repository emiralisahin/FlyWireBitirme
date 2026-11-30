"""Drive the real Streamlit app through its test harness: fill the form, submit, wait for the run.

    python scripts/ui_smoke.py <color> <light_x> <light_y> <heading_deg>
Checks: no exception, result rendered, previous result survives a later input edit (no clear),
and replays the run's path through the app's progress formula to show the bar is smooth.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from streamlit.testing.v1 import AppTest

color, lx, ly, hd = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app.py"), default_timeout=900).run()
assert not at.exception, at.exception
print("form inputs:", [w.label for w in at.sidebar.selectbox] + [w.label for w in at.sidebar.number_input]
      + [w.label for w in at.sidebar.slider] + [w.label for w in at.sidebar.select_slider])
at.sidebar.selectbox[0].set_value(color)
at.sidebar.number_input[0].set_value(lx); at.sidebar.number_input[1].set_value(ly)
at.sidebar.slider[0].set_value(hd)
submit = [b for b in at.sidebar.button if "Run" in b.label][0]
at.run(); submit.click().run()
print("exceptions:", [e.value for e in at.exception], "errors:", [e.value for e in at.error])
print("status:", [s.value for s in at.success] + [w.value for w in at.warning])
print("metrics:", [(m.label, m.value) for m in at.metric])
job = Path(at.session_state["job_dir"]); r = json.loads((job / "result.json").read_text())
print("video file:", [p.name for p in (job / "out").glob("run.*")])

# an input edit after a finished run must not clear the stored result
at.sidebar.selectbox[0].set_value("blue" if color != "blue" else "green"); at.run()
print("after editing an input, result replaced by live preview:", not at.metric, "| job still", at.session_state["job_dir"] == str(job))

# replay progress formula
jb = json.loads((job / "job.json").read_text()); L = np.array([jb["light_x"], jb["light_y"]])
path = np.array(r["path"]); d = np.linalg.norm(path - L, axis=1); d0 = d[0]; STOP = 1.2
best, series = 0.0, []
for x in d:
    best = max(best, min(max((d0 - x) / (d0 - STOP), 0.0), 1.0)); series.append(best)
n = len(series); q = [series[int(n * f) - 1] for f in (.1, .25, .5, .75, .9)]
print(f"progress bar replay: {n} updates; at 10/25/50/75/90% of run time -> " + " ".join(f"{v*100:.0f}%" for v in q) + f"; final {series[-1]*100:.0f}%")
