"""Score the ridge decoder (60 deg held-out blocks, 360 bearings) for the default model and
for the research preset, and save the research decoder to models/decoder_research.pkl.
The default decoder file is not touched. Writes outputs/research_decoder.txt."""
import numpy as np
import torch

from flysim.brain import LIFBrain
from dataclasses import replace
from flysim.config import MODELS_DIR, OUTPUT_DIR, RESEARCH_GAIN, RetinotopyParams
from flysim.decoder import train_retinotopic
from flysim.retinotopy import Retinotopy

lines = []
for name, research in (("default (current-based)", False), ("research preset", True)):
    b = LIFBrain(research=research)
    import io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        gain = RESEARCH_GAIN if research else 12.0
        dec = train_retinotopic(b, Retinotopy(b, replace(RetinotopyParams(), gain=gain)), verbose=True)
    r2_line = [l for l in buf.getvalue().splitlines() if "R2" in l][0].strip()
    lines.append(f"{name}, gain {gain:g}: {r2_line}")
    print(lines[-1], flush=True)
    if research:
        dec.save(MODELS_DIR / "decoder_research.pkl")
    del b; torch.cuda.empty_cache()
(OUTPUT_DIR / "research_decoder.txt").write_text("\n".join(lines), encoding="utf-8")
