"""Linear (ridge) readout: descending-neuron rates -> signed turn command.

Target is -sin(bearing): smooth, odd, saturating at +-90 deg. Output < 0 => turn left, > 0 => right.

Why ridge and not an MLP: with neighbouring bearings in both train and validation splits an MLP
reports R2~0.98, but held out by 60-degree bearing blocks it is worse than the mean
(R2 ~ -1), i.e. it memorises noise. Ridge holds up (see `cross_validate`).
"""
import os
import pickle
import time

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

from .brain import LIFBrain
from .config import MALECNS, MODELS_DIR, RESEARCH, WARMUP_STEPS
from .retinotopy import Retinotopy

RETINO_PATH = MODELS_DIR / (os.environ.get("FLYSIM_DECODER") or     # opt-in, MaleCNS only: e.g. decoder_malecns_g80.pkl
                            "decoder_malecns.pkl" if MALECNS          # MaleCNS connectome: own file
                            else "decoder_research.pkl" if RESEARCH    # research preset: own file
                            else "decoder_retinotopic_ridge_warmup30.pkl")


class TurnDecoder:
    def __init__(self, model, scaler):
        self.model, self.scaler = model, scaler

    def predict(self, rates) -> float:
        x = self.scaler.transform(np.asarray(rates).reshape(1, -1))
        return float(np.clip(self.model.predict(x)[0], -1.0, 1.0))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"model": self.model, "scaler": self.scaler}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["model"], d["scaler"])

    @staticmethod
    def _make():
        return RidgeCV(alphas=np.logspace(0, 6, 13))

    @classmethod
    def fit(cls, X, y):
        scaler = StandardScaler().fit(X)
        return cls(cls._make().fit(scaler.transform(X), y), scaler)

    @classmethod
    def cross_validate(cls, X, y, groups, verbose=True):
        """Hold out each group (e.g. a 60-degree bearing block) in turn."""
        P = np.zeros_like(y)
        for g in np.unique(groups):
            tr, te = groups != g, groups == g
            dec = cls.fit(X[tr], y[tr])
            P[te] = dec.model.predict(dec.scaler.transform(X[te]))
        r2 = 1 - ((P - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()
        sign_ok = float((np.sign(P) == np.sign(y))[np.abs(y) > 0.25].mean())
        if verbose:
            print(f"  decoder held-out-block R2={r2:+.3f}, sign correct (|bearing|>15deg)={sign_ok:.2f}")
        return r2, sign_ok


def train_retinotopic(brain: LIFBrain, retino: Retinotopy, n_angles=360,
                      verbose=True) -> TurnDecoder:
    """Retinotopic bump at bearing `a` -> target -sin(a), trained in the closed-loop condition
    (fresh LIF state, `WARMUP_STEPS` warm-up steps discarded, then `brain.p.snapshot_steps` steps)."""
    t0 = time.time()
    angs = np.linspace(-np.pi, np.pi, n_angles, endpoint=False)
    X = []
    for i, a in enumerate(angs):
        X.append(brain.snapshot(retino.current(a), warmup=WARMUP_STEPS).cpu().numpy())
        if verbose and (i + 1) % 120 == 0:
            print(f"  {i + 1}/{n_angles} ({time.time() - t0:.0f}s)")
    X, y = np.array(X), -np.sin(angs)
    TurnDecoder.cross_validate(X, y, ((np.rad2deg(angs) + 180) // 60).astype(int), verbose)
    return TurnDecoder.fit(X, y)


def load_or_train(path, trainer, *args, **kw) -> TurnDecoder:
    if path.exists():
        return TurnDecoder.load(path)
    print(f"Decoder {path.name} not found, training...")
    dec = trainer(*args, **kw)
    dec.save(path)
    return dec
