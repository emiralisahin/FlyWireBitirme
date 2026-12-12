"""Train the MaleCNS ridge decoder (same protocol as the FlyWire one) and report held-out R2.

    FLYSIM_DATA=malecns python scripts/malecns_train_decoder.py
Saves models/decoder_malecns.pkl and outputs/malecns/decoder.txt.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.config import MALECNS, OUTPUT_DIR
from flysim.brain import LIFBrain
from flysim.decoder import RETINO_PATH, TurnDecoder, train_retinotopic
from flysim.retinotopy import Retinotopy

assert MALECNS, "run with FLYSIM_DATA=malecns"
brain = LIFBrain()
retino = Retinotopy(brain)
r2 = {}
orig = TurnDecoder.cross_validate
TurnDecoder.cross_validate = classmethod(lambda cls, *a, **k: r2.setdefault("v", orig.__func__(cls, *a, **k)))
dec = train_retinotopic(brain, retino)
dec.save(RETINO_PATH)
line = (f"MaleCNS (N={brain.N}, {len(brain.out_idx)} DNs), gain {retino.p.gain:g}: decoder held-out-block "
        f"R2={r2['v'][0]:+.3f}, sign correct (|bearing|>15deg)={r2['v'][1]:.2f}  -> {RETINO_PATH.name}")
print(line)
(OUTPUT_DIR / "decoder.txt").write_text(line + "\n", encoding="utf-8")
