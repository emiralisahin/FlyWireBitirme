"""Static dark disc (no motion) of fixed half-angle at az -45 / +45, el 0, held 1 s after 200 ms of grey; and a
dark disc appearing then held. DNp01 L / R mean rate over the last 500 ms and peak (graded model of DualBrain).
Appends to outputs/dual_brain.txt."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import OUTPUT_DIR
from flysim.dual_brain import DualBrain

db = DualBrain()
lines = ["\n== static dark disc held 1 s (after 200 ms grey): DNp01 L / R mean over last 500 ms (peak) =="]
for az in (-45, 45):
    for r in (5, 10, 20, 30, 40, 50, 60, 70):
        db.reset(); tr = []
        lum = db.luminance(None, (az, 0, r))
        for k in range(200):
            tr.append(db.loom_step(lum)[0])
        tr = np.array(tr)
        lines.append(f"  az {az:+d}, half-angle {r:2d} deg: DNp01L {tr[100:, 0].mean():.2f} ({tr[:, 0].max():.2f}), "
                     f"DNp01R {tr[100:, 1].mean():.2f} ({tr[:, 1].max():.2f})")
print("\n".join(lines))
with open(OUTPUT_DIR / "dual_brain.txt", "a", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
