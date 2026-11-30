"""Radial-opponency looming front-end (additive; looming.py is not modified).

Same edge-drive input, same oriented opponent Reichardt flow `_oriented`, same delay / leaky average / threshold as LoomingFrontEnd. The change is the pooling:
for each bank centre c the net outward flow is summed separately over the columns LEFT of c and RIGHT of c, and the centre scores only if BOTH sides move outward
(a "surrounded" centre, LPLC2-style):

    score_c = 2 * min(max(S_left, 0), max(S_right, 0)) / MREF          (x2 so a symmetric expansion scores about like the old m)

A translating object moves outward relative to a centre upstream of it only on ONE side, so it scores ~0; an expanding one drives both sides. Bank centres every
`step_deg` (10) over -90..90. mL / mR in the returned dict are the left / right side flows of the winning centre, m is its score.

Optional robustness options (all off by default): agg="median" (median of the outward flow over the ACTIVE columns of a side instead of the sum), coherence=0.7 (a side counts
only if more than that fraction of its active columns flow outward), tau_ms_override=120 (leaky-average time constant). The returned dict also carries two channels for the
LC4 / LPLC2 split: rate = the leaky-averaged expansion rate (LC4-like, "angular velocity") and cum = a leaky integral of the expansion (LPLC2-like, "angular size" / cumulative expansion).

Limits (see README): an object partly outside the field of view loses one flank; elevation is collapsed before the detector; contrast sensitivity is unchanged.
"""
import numpy as np

from .looming import MREF, NC, TH, LoomingFrontEnd, _oriented, wrap, ring_columns


def _ref_med():
    """Per-active-column outward flow of the reference expansion (the same construct as MREF), the scale of the median variant."""
    en, ed = ring_columns(0.65, 0.0), ring_columns(0.65 - 0.0055 * 10, 0.0); v = _oriented(en, ed, 0.0); es = en + ed; act = (es > 0.2 * es.max()) & (np.sign(wrap(TH)) > 0)
    return float(np.median(v[act])) if act.any() and np.median(v[act]) > 0 else 1.0


MREF_MED = _ref_med()


def make_bank(step_deg=10):
    return np.deg2rad(np.arange(-90, 91, step_deg))


class RadialLoomingFrontEnd(LoomingFrontEnd):
    def __init__(self, dt_ms=5.0, delay_ms=10.0, tau_ms=50.0, step_deg=10, contrast_normalize=False, ref_lum=0.3, eps=0.03, win=2,
                 agg="sum", coherence=None, tau_ms_override=None, tau_size_ms=500.0, act_frac=0.2, act_floor=0.02):
        super().__init__(dt_ms, delay_ms, tau_ms)
        if tau_ms_override: self.alpha = 1.0 - float(np.exp(-dt_ms / tau_ms_override))
        self.agg, self.coherence, self.act_frac, self.act_floor = agg, coherence, act_frac, act_floor
        self.dt_s, self.cum_decay = dt_ms / 1000.0, float(np.exp(-dt_ms / tau_size_ms)); self.cum = 0.0
        self.contrast_normalize, self.ref_lum, self.eps, self.win = contrast_normalize, ref_lum, eps, win
        self.centers = make_bank(step_deg); k = np.arange(NC)
        self.o = np.sign(wrap(TH[None, :] - self.centers[:, None])).astype(int)            # (centres, NC): +1 = column left of the centre, -1 = right
        self.idx = (k[None, :] - self.o) % NC                                              # neighbour one column towards the centre
        self.left, self.right = self.o > 0, self.o < 0

    def bank(self, e_now, e_del):
        v = (e_del[self.idx] * e_now[None, :] - e_del[None, :] * e_now[self.idx]) * (self.o != 0)      # == _oriented for every centre at once
        if self.agg == "sum" and self.coherence is None:
            sl = np.maximum((v * self.left).sum(1), 0.0); sr = np.maximum((v * self.right).sum(1), 0.0); ref = MREF
        else:
            es = e_now + e_del; act = es > max(self.act_floor, self.act_frac * float(es.max())); sl = np.zeros(len(v)); sr = np.zeros(len(v))
            for j in range(len(v)):
                for side, out in ((self.left[j], sl), (self.right[j], sr)):
                    m = side & act
                    if not m.any(): continue
                    vv = v[j][m]
                    if self.coherence is not None and float((vv > 0).mean()) <= self.coherence: continue           # not enough columns agree on outward flow
                    out[j] = max(float(np.median(vv)) if self.agg == "median" else float((v[j] * side).sum()), 0.0)
            ref = MREF_MED if self.agg == "median" else MREF
        score = 2.0 * np.minimum(sl, sr) / ref; j = int(score.argmax())
        return float(score[j]), float(sl[j] / ref), float(sr[j] / ref)

    @property
    def wants_lum(self):
        return self.contrast_normalize

    def normalize(self, e, lum):
        """Weber-style contrast: e * ref_lum / max(local mean luminance, eps), local mean over +-win columns (circular, NaN = outside the field of view ignored), clipped at 1.5."""
        ok = ~np.isnan(lum); w = ok.astype(float); l = np.where(ok, lum, 0.0); k = np.ones(2 * self.win + 1)
        pad = lambda x: np.r_[x[-self.win:], x, x[:self.win]]
        local = np.convolve(pad(l), k, "valid") / np.maximum(np.convolve(pad(w), k, "valid"), 1e-9)
        return np.minimum(e * self.ref_lum / np.maximum(local, self.eps), 1.5)

    def reset(self):
        super().reset(); self.cum = 0.0

    def update(self, e, lum=None):
        if self.contrast_normalize:
            if lum is None:
                raise ValueError("contrast_normalize needs the luminance columns: update(e, lum)")
            e = self.normalize(np.asarray(e, dtype=float), np.asarray(lum, dtype=float))
        self.hist.append(np.asarray(e, dtype=float))
        d = self.hist[0] if len(self.hist) > self.delay_steps else None
        m, mL, mR = self.bank(self.hist[-1], d) if d is not None else (0.0, 0.0, 0.0)
        self.avg += self.alpha * (m - self.avg); self.cum = self.cum * self.cum_decay + m * self.dt_s
        return dict(mL=mL, mR=mR, m=m, avg=self.avg, rate=self.avg, cum=self.cum)


class HybridFreezeTrigger:
    """Freeze trigger with separate detection and release channels (additive; FreezeTrigger in looming.py is unchanged).

    DETECTION: the cumulative channel `cum` (LPLC2-like leaky integral of the expansion, best approach/lateral separation) crossing `theta_cum` upwards.
    RELEASE:   the rate channel `rate` (LC4-like leaky average) falling below `release * theta_rate` for `quiet` s, after at least `min_hold` s, so the freeze ends when the
               expansion stops instead of when the slowly decaying integral has run down.
    RE-ARM:    after a release a new freeze needs `cum` to fall below `rearm * theta_cum` first (otherwise the still-high integral would re-trigger at once and flicker).
               retrigger="rate" relaxes this: after a release the freeze may restart while `cum` is still high if `rate` is above `theta_rate` again (the expansion continues),
               which is the behaviour of a pure rate trigger during a persistent approach but with the earlier first detection of the cumulative channel.
    Thresholds: calibrate each channel separately (margin x its maximum over the baseline clips), see `calibrate_hybrid`."""
    def __init__(self, theta_cum, theta_rate, release=0.7, rearm=0.7, min_hold=0.100, quiet=0.050, retrigger="cum_rearm"):
        self.retrigger = retrigger
        self.th_c, self.th_r, self.rel, self.rearm, self.min_hold, self.quiet = theta_cum, theta_rate, release * theta_rate, rearm * theta_cum, min_hold, quiet
        self.frozen, self.armed, self.t_on, self.quiet_since = False, True, None, None

    def update(self, t, cum, rate):
        if not self.frozen:
            if not self.armed and cum < self.rearm: self.armed = True
            go = cum > self.th_c and (self.armed or (self.retrigger == "rate" and rate > self.th_r))
            if go: self.frozen, self.armed, self.t_on, self.quiet_since = True, False, t, None
        elif rate < self.rel:
            self.quiet_since = t if self.quiet_since is None else self.quiet_since
            if t - self.t_on >= self.min_hold and t - self.quiet_since >= self.quiet: self.frozen = False
        else:
            self.quiet_since = None
        return self.frozen


def calibrate_hybrid(cum_baseline, rate_baseline, margin=1.3):
    """(theta_cum, theta_rate): margin x the maximum of each channel over baseline (no-looming) traces."""
    return margin * float(np.max(cum_baseline)), margin * float(np.max(rate_baseline))


def _selfcheck():
    fe = RadialLoomingFrontEnd(dt_ms=5.0, delay_ms=10.0)
    # vectorised bank == per-centre _oriented
    rng = np.random.default_rng(0); a, b = rng.random(NC), rng.random(NC)
    for j in (0, 9, 18):
        v = _oriented(a, b, fe.centers[j]); assert np.allclose(v, (b[fe.idx[j]] * a - b * a[fe.idx[j]]) * (fe.o[j] != 0))
    # expanding ring scores clearly higher than the same ring translating at the same edge speed
    def run(frames):
        fe.reset(); return max(fe.update(f)["m"] for f in frames)
    exp = run([ring_columns(np.deg2rad(8) + 0.0055 * 5 * i, 0.0) for i in range(40)])
    tr = run([ring_columns(np.deg2rad(20), 0.0055 * 5 * i) for i in range(40)])
    assert exp > 3 * tr, (exp, tr)
    # contrast normalisation: dimming the whole scene x0.5 shrinks the plain response ~4x (signal ~ contrast^2) but leaves the normalised one almost unchanged
    from .camera_replay import edge_drive
    def lum(i, s): return s * (0.3 - 0.2 * (np.abs(wrap(TH)) < np.deg2rad(8) + 0.0055 * 5 * i))
    def resp(s, norm):
        f = RadialLoomingFrontEnd(5.0, 10.0, contrast_normalize=norm); out = 0.0
        for i in range(40):
            l = lum(i, s); out = max(out, f.update(edge_drive(l), l)["m"])
        return out
    plain, normd = resp(0.5, False) / resp(1.0, False), resp(0.5, True) / resp(1.0, True)
    assert plain < 0.4 and normd > 0.8, (plain, normd)
    # hybrid trigger: fires on cum, releases on rate (earlier than cum would), does not re-fire while cum is still high, re-arms after cum has decayed
    htr = HybridFreezeTrigger(theta_cum=1.0, theta_rate=1.0); ts = np.arange(0, 6, 0.01); cum = np.where(ts < 1, 0, np.where(ts < 3, 2.0, 2.0 * np.exp(-(ts - 3) / 0.5)))
    rate = np.where((ts > 1) & (ts < 2), 2.0, 0.0); fz = np.array([htr.update(t_, c_, r_) for t_, c_, r_ in zip(ts, cum, rate)]); on = ts[fz]
    assert fz.any() and abs(on[0] - 1.0) < 0.02 and on[-1] < 2.2 and not fz[ts > 2.5].any(), (on[0], on[-1])
    tr2 = HybridFreezeTrigger(1.0, 1.0); out = [tr2.update(t_, c_, r_) for t_, c_, r_ in zip(ts, np.where((ts > 1) & (ts < 1.5), 3.0, np.where((ts > 4) & (ts < 4.5), 3.0, 0.0)), np.where(((ts > 1) & (ts < 1.5)) | ((ts > 4) & (ts < 4.5)), 3.0, 0.0))]
    assert np.sum(np.diff(np.array(out, int)) == 1) == 2, "two separate loom events must give two freezes (re-armed in between)"
    # retrigger="rate": a second burst of expansion while cum is still high freezes again; the default ignores it until cum has decayed
    cum2 = np.where(ts > 1, 3.0 * np.exp(-np.clip(ts - 3, 0, None) / 0.5), 0.0); rate2 = np.where(((ts > 1) & (ts < 1.4)) | ((ts > 2) & (ts < 2.6)), 3.0, 0.0)
    for mode_, want in (("cum_rearm", 1), ("rate", 2)):
        tr3 = HybridFreezeTrigger(1.0, 1.0, retrigger=mode_); o3 = np.array([tr3.update(t_, c_, r_) for t_, c_, r_ in zip(ts, cum2, rate2)], int); assert int(np.sum(np.diff(o3) == 1)) == want, (mode_, int(np.sum(np.diff(o3) == 1)))
    print("hybrid trigger selfcheck ok")
    print(f"selfcheck ok: expansion {exp:.3f} vs translation {tr:.3f}; half-brightness response ratio plain {plain:.2f} vs normalised {normd:.2f}")


if __name__ == "__main__":
    _selfcheck()
