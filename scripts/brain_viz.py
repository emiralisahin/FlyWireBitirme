"""Physics-free brain visualizer: what the fly's brain does when it sees a synthetic image. The fly never moves.

    python scripts/brain_viz.py                       # live window; keys: L light, B looming disc, S static, Space pause, Q quit
    python scripts/brain_viz.py --record              # headless: saves a GIF + MP4 of each mode to outputs/brain_viz/
    options: --frontend radial|old  --trigger hybrid_b|cum|rate  --tau-ms 120  --hfov 120  --photo-every 3  --seconds 8  --modes LBS

Pipeline per frame (30 fps of simulated time, independent of how fast the window runs):
  synthetic 320x180 image -> Pinhole -> per-neuron luminance of the FlyWire R1-6 / R7-R8 neurons (same maps as camera_replay.py)
  R1-6 -> edge drive -> looming front-end (flysim/looming.py, or the radial one) -> 50 ms leaky average -> freeze trigger
  R7/R8 bright-blob profile -> retinotopic input currents -> LIF connectome -> ridge decoder -> turn      (flysim/camera_replay.Phototaxis logic)
  looming signal -> current into the LC4 + LPLC2 neurons in a second connectome run -> DNp01 firing rate   (readout only; the freeze comes from the front-end)
  arbitration as in sim_hybrid: freeze -> turn 0 and speed 0, otherwise flysim.control.Steering turns the decoder output into leg amplitudes.
"""
import os; os.environ.setdefault("FLYSIM_DATA", "flywire")   # Demos 1-5 stay on FlyWire (PROJECT_STATE 16.37)
import argparse, sys, time
from collections import deque
from pathlib import Path

import matplotlib
if "--record" in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib import patches
from matplotlib import transforms as mtransforms

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
from flysim.brain_map import BrainMap, EscapeState, glow
from flysim.camera_replay import Phototaxis, Pinhole, _bins, columns_from_neurons, edge_drive, neuron_azimuth, neuron_luminance
from flysim.config import Config, DATA_DIR, WARMUP_STEPS
from flysim.control import Steering
from flysim.looming import NC, TH, FreezeTrigger, LoomingFrontEnd
from flysim.looming_radial import HybridFreezeTrigger, RadialLoomingFrontEnd

W, H, FPS, SIGMA, BASE = 320, 180, 30, 0.03, 0.35
LIGHT_MIN = 0.05                      # a light is 'seen' only if some column is this much brighter than the background (noise alone gives ~0.01)
MODES = {"L": "moving light", "B": "looming disc", "S": "static"}
STILL = {"L": "moving_light", "B": "looming", "S": "static"}


# ---------------------------------------------------------------- synthetic scenes
class Scene:
    def __init__(self, cam, seed=0):
        self.cam, self.rng = cam, np.random.default_rng(seed); self.xs, self.ys = np.meshgrid(np.arange(W), np.arange(H))
        self.amp = 0.6 * cam.hfov_deg / 2

    def render(self, mode, t):
        cam, xs, ys = self.cam, self.xs, self.ys; im = np.full((H, W), BASE, np.float32)
        if mode == "L":                                                    # Gaussian spot sweeping left <-> right, 6 s period
            az = np.deg2rad(self.amp * np.sin(2 * np.pi * t / 6.0)); cx = (W - 1) / 2 - cam.f * np.tan(az)
            g = lambda s: np.exp(-0.5 * (((xs - cx) ** 2 + (ys - H / 2) ** 2) / s ** 2)); im = np.clip(0.55 * im + 0.45 * g(7) + 0.25 * g(21), 0, 1)
        elif mode == "B":                                                  # dark disc from the centre: empty, grows 3 -> 40 deg in 1.5 s, holds, vanishes (4 s cycle)
            tc = t % 4.0
            if 0.6 <= tc < 2.6:
                rho = np.deg2rad(3 + 37 * min((tc - 0.6) / 1.5, 1.0)); r = cam.f * np.tan(rho)
                im[((xs - (W - 1) / 2) ** 2 + (ys - (H - 1) / 2) ** 2) < r ** 2] = 0.08; im = cv2.GaussianBlur(im, (0, 0), 1.0)
        return np.clip(im + SIGMA * self.rng.standard_normal(im.shape).astype(np.float32), 0, 1)


# ---------------------------------------------------------------- brain pipeline
class Pipeline:
    def __init__(self, a):
        self.a, self.cfg = a, Config(); cfg = self.cfg
        self.cam = Pinhole(W, H, a.hfov); self.cam.hfov_deg = a.hfov
        self.ids16, self.th16 = neuron_azimuth(["R1-6"]); self.ids78, self.th78 = neuron_azimuth(["R7", "R8"])
        vis = pd.read_csv(DATA_DIR / "visual_neuron_types.csv.gz"); side_of = dict(zip(vis.root_id, vis.side))
        self.mask, self.wgt, self.cnt = {}, {}, {}                                      # (type, eye) -> bool[NC] columns covered by this eye's neurons; -> weight = neurons per column / max over both eyes
        for typ, ids, th in (("16", self.ids16, self.th16), ("78", self.ids78, self.th78)):
            sides = np.array([side_of[r] for r in ids]); cnt = {eye: np.bincount(_bins(th[sides == eye]), minlength=NC).astype(float) for eye in ("left", "right")}
            top = max(c.max() for c in cnt.values())
            for eye in ("left", "right"): self.mask[(typ, eye)] = cnt[eye] > 0; self.wgt[(typ, eye)] = cnt[eye] / top; self.cnt[(typ, eye)] = cnt[eye]
        self.photo = Phototaxis(cfg); self.brain = self.photo.brain
        ct = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz"); prim = dict(zip(ct.root_id, ct.primary_type.astype(str))); cls = self.brain.classification
        dn_types = np.array([prim.get(r, "?") for r in cls.iloc[self.brain.out_idx].root_id.values]); self.p01 = np.where(dn_types == "DNp01")[0]
        root2row = dict(zip(cls.root_id.values, np.arange(len(cls))))
        lc = vis[vis.type.isin(["LC4", "LPLC2"])]; self.lc = torch.tensor([root2row[r] for r in lc.root_id if r in root2row], dtype=torch.long, device=self.brain.dev)
        self.FE = RadialLoomingFrontEnd if a.frontend == "radial" else LoomingFrontEnd
        self.tau_ms = float(getattr(a, "tau_ms", 120.0)); self.trigger_kind = getattr(a, "trigger", None) or "hybrid_b"
        if a.frontend != "radial": self.trigger_kind = "rate"                         # the legacy front-end has no cumulative channel
        self.chan = "cum" if self.trigger_kind in ("hybrid_b", "cum") else "rate"; self.other = "rate" if self.chan == "cum" else "cum"
        self.scene = Scene(self.cam, seed=1); self.theta = self.calibrate(); self.reset()

    # -- front-end helpers
    def new_fe(self): return self.FE(dt_ms=1000.0 / FPS, delay_ms=1000.0 / FPS, tau_ms=self.tau_ms)

    def val(self, f): return f["cum"] if self.chan == "cum" else f["avg"]            # the primary channel (drawn solid, drives the DNp01 readout)

    def make_trigger(self):
        """hybrid_b: detect on the cumulative channel, release on the rate channel, re-trigger while the integral is still high if the rate is above its threshold again."""
        if self.trigger_kind == "hybrid_b": return HybridFreezeTrigger(self.thetas["cum"], self.thetas["rate"], retrigger="rate")
        return FreezeTrigger(self.theta)

    def front(self, fe, img):
        cols = self.cam.columns(img); c16 = columns_from_neurons(neuron_luminance(cols, self.th16), self.th16); c78 = columns_from_neurons(neuron_luminance(cols, self.th78), self.th78)
        e = edge_drive(c16); f = fe.update(e, c16) if getattr(fe, "wants_lum", False) else fe.update(e); return cols, c16, c78, e, f

    def calibrate(self):
        """Motion-inclusive threshold: 1.3 x the largest smoothed signal over 12 s of the moving light plus 3 s of static scene (start-up ignored)."""
        best = {"rate": 0.0, "cum": 0.0}; fe = self.new_fe()
        for mode, dur in (("L", 12.0), ("S", 3.0)):
            fe = self.new_fe()
            for i in range(int(dur * FPS)):
                f = self.front(fe, self.scene.render(mode, i / FPS))[4]
                if i >= 15:
                    best["rate"] = max(best["rate"], f["avg"])
                    if "cum" in f: best["cum"] = max(best["cum"], f["cum"])
        self.thetas = {k: 1.3 * v for k, v in best.items() if v > 0}                  # per channel
        return self.thetas[self.chan]

    def reset(self):
        self.fe, self.trig, self.steer = self.new_fe(), self.make_trigger(), Steering(self.cfg.control); self.k = 0; self.bg_buf = []
        self.held = dict(turn=0.0, dn=0.0, peak=0.0, bearing=0.0, left=self.cfg.control.base_fwd, right=self.cfg.control.base_fwd, speed=self.cfg.control.base_fwd, tcmd=0.0)

    # -- one frame
    def step(self, mode, t):
        img = self.scene.render(mode, t); cols, c16, c78, e, f = self.front(self.fe, img); v_ = self.val(f); frozen = self.trig.update(t, f["cum"], f["avg"]) if self.trigger_kind == "hybrid_b" else self.trig.update(t, v_)
        waiting = bool((not frozen) and f["avg"] > self.thetas["rate"])           # rate says "expanding" but no freeze is active (released, waiting for the trigger to re-fire)
        if len(self.bg_buf) < 10: self.bg_buf.append(float(np.nanmedian(cols)))      # background luminance adapted over the first 10 frames of a scene, then held
        bg = float(np.median(self.bg_buf)); h = self.held; ok16, ok78 = ~np.isnan(c16), ~np.isnan(c78); b78 = np.clip(np.nan_to_num(c78 - bg), 0, None)
        act = {(typ, eye): np.where(self.mask[(typ, eye)] & ok, v * self.wgt[(typ, eye)], np.nan) for typ, ok, v in (("16", ok16, e), ("78", ok78, b78)) for eye in ("left", "right")}
        eye = {}
        for e_ in ("left", "right"):
            tot = 0.0
            for typ, ok, v in (("16", ok16, e), ("78", ok78, b78)):
                c = self.cnt[(typ, e_)] * ok; tot += float((v * c).sum() / max(c.sum(), 1.0))
            eye[e_] = tot
        if self.k % self.a.photo_every == 0:                                # brain update: phototaxis run (+ a DNp01 readout run when the looming signal is high)
            lc_i = float(min(5.0 * v_ / self.theta, 12.0)); turn, dn, peak = self.brain_run(c78, bg, lc_i); h.update(turn=turn, dn=dn, peak=peak)
            if frozen:                                                       # arbitration (as sim_hybrid): freeze -> both amplitudes 0, steering state untouched
                h.update(left=0.0, right=0.0, speed=0.0, tcmd=0.0)
            else:
                band = img[np.abs(self.cam.el) < np.deg2rad(20)].mean(0); bearing = float(self.cam.az[np.argmax(band)]) if peak > LIGHT_MIN else 0.0
                l, r = self.steer.update(h["turn"] if peak > LIGHT_MIN else 0.0, 20.0, bearing)    # far target: cruise speed, no braking; light off-axis slows the fly
                h.update(left=l, right=r, speed=(l + r) / 2, tcmd=(l - r) / 2, bearing=bearing)
        elif frozen:
            h.update(left=0.0, right=0.0, speed=0.0, tcmd=0.0)
        self.k += 1
        o_ = f["avg"] if self.other == "rate" else f.get("cum"); loom2 = float(np.clip(o_ / (2 * self.thetas[self.other]), 0, 1)) if (o_ is not None and self.other in self.thetas) else float("nan")
        return dict(t=t, img=img, act=act, avg=v_, loom=float(np.clip(v_ / (2 * self.theta), 0, 1)), loom2=loom2, frozen=bool(frozen), waiting=waiting, turn_raw=h["turn"], dn=h["dn"], cum=f["cum"], rate=f["avg"], peak=h["peak"],
                    tcmd=h["tcmd"], speed=h["speed"], bearing=h["bearing"], mode=mode, eye=eye,
                    az_true=float(self.scene.amp * np.sin(2 * np.pi * t / 6.0)) if mode == "L" else float("nan"))

    def brain_run(self, c78, bg, lc_i):
        """Two connectome runs per brain update. (1) phototaxis: R7/R8 bump + tonic input only, exactly the condition the ridge decoder was trained in -> turn.
        (2) DNp01 readout: the same input plus a current `lc_i` into the LC4 + LPLC2 neurons, run only when lc_i >= 2 (below that DNp01 is silent, measured 0 Hz up to ~3).
        They must be separate: sharing one run shifted the decoder output by about -0.5 (a looming drive of only 1-3 units made lights on the right read as 'turn left')."""
        ph, br = self.photo, self.brain; b = np.nan_to_num(c78 - bg, nan=0.0).clip(min=0); prof = (ph.blur * b[None, :]).sum(1); ok = ~np.isnan(c78)
        contrast = float(np.max((c78 - bg)[ok])) if ok.any() else 0.0; light = contrast > LIGHT_MIN; peak = float(prof.max()); want_dn = lc_i >= 2.0
        if not light and not want_dn: return 0.0, 0.0, contrast
        I = torch.zeros(br.N, device=br.dev); I[br.inL] = ph.base; I[br.inR] = ph.base
        if light:
            prof = prof / peak
            for ids, th, tgt in ((*ph.retino._L, br.inL), (*ph.retino._R, br.inR)):
                if len(ids):
                    v = np.interp(th, np.concatenate([TH - 2 * np.pi, TH, TH + 2 * np.pi]), np.tile(prof, 3)).astype(np.float32); I[tgt[ids]] = torch.from_numpy(v).to(br.dev) * ph.gain + ph.base
        turn = ph.dec.predict(br.snapshot(I, warmup=WARMUP_STEPS).cpu().numpy()) if light else 0.0
        dn = 0.0
        if want_dn:
            I2 = I.clone(); I2[self.lc] = lc_i; dn = float(br.snapshot(I2, warmup=WARMUP_STEPS).cpu().numpy()[self.p01].mean() * 1000.0 / self.cfg.lif.dt)
        return turn, dn, contrast


# ---------------------------------------------------------------- visualisation
class Viz:
    def __init__(self, pipe, mode="L", figsize=(15.5, 6.5)):
        self.p, self.mode, self.t, self.paused, self.tr = pipe, mode, 0.0, False, deque(maxlen=2 * FPS)
        for k in ("keymap.save", "keymap.quit", "keymap.yscale", "keymap.xscale", "keymap.fullscreen", "keymap.grid", "keymap.home", "keymap.back", "keymap.forward", "keymap.pan", "keymap.zoom"): plt.rcParams[k] = []
        self.fig = plt.figure(figsize=figsize); gs = self.fig.add_gridspec(2, 3, hspace=0.32, wspace=0.16, width_ratios=[1, 1, 1.05], left=0.045, right=0.985, top=0.89, bottom=0.10)
        a1 = self.fig.add_subplot(gs[0, 0]); self.im1 = a1.imshow(np.full((H, W), BASE), cmap="gray", vmin=0, vmax=1, aspect="auto"); a1.set_xticks([]); a1.set_yticks([]); self.t1 = a1.set_title("Camera view (320×180)")
        a1.set_xlabel(f"fly's left ← → right   (hfov {pipe.a.hfov:.0f}°)", fontsize=8)
        sub = gs[0, 1].subgridspec(2, 2, hspace=0.45, wspace=0.12); self.hm, self.hax = {}, {}
        lim = pipe.a.hfov / 2 + 10; azd = np.degrees(TH); self.sel = np.where(np.abs(azd) <= lim)[0][::-1]; ext = (azd[self.sel][0] + 2.5, azd[self.sel][-1] - 2.5, 0, 1)   # +azimuth = left, shown on the left
        cm = plt.get_cmap("viridis").copy(); cm.set_bad("#2b2b2b")
        for r, typ in enumerate(("16", "78")):
            for c, eye in enumerate(("left", "right")):
                ax = self.fig.add_subplot(sub[r, c]); self.hax[(typ, eye)] = ax
                self.hm[(typ, eye)] = ax.imshow(np.full((6, len(self.sel)), np.nan), cmap=cm, vmin=0, vmax=0.45 if typ == "16" else 0.5, extent=ext, aspect="auto")
                ax.set_yticks([]); ax.set_xticks([60, 0, -60] if lim > 60 else [30, 0, -30]); ax.tick_params(labelsize=7); ax.set_ylabel("R1-6" if typ == "16" else "R7/R8", fontsize=8) if c == 0 else None
                ax.set_title(f"{eye.upper()} eye", fontsize=8, pad=2) if r == 0 else None
        self.fig.text(0.47, 0.955, "Retinotopic activity  (azimuth °, + = left; brightness ∝ neurons × activity)", ha="center", fontsize=10)
        self.a3 = self.fig.add_subplot(gs[1, 0]); self.a3b = self.a3.twinx(); self.a3.set_title("Brain output (last 2 s)"); self.a3.set_xlim(-2, 0); self.a3.set_ylim(-1.15, 1.3); self.a3b.set_ylim(0, 1100)
        self.l_turn, = self.a3.plot([], [], color="tab:blue", label="phototaxis turn (ridge decoder over all DNs, −1..1)"); self.l_loom, = self.a3.plot([], [], color="tab:orange", label=("looming: cumulative, LPLC2-like (0..1)" if pipe.chan == "cum" else "looming: rate, LC4-like (0..1)"))
        self.l_frz, = self.a3.plot([], [], color="red", lw=5, label="freeze"); self.l_dn, = self.a3b.plot([], [], color="tab:green", label="DNp01 rate (Hz, LIF readout)")
        self.l_loom2, = self.a3.plot([], [], color="#e9a66a", ls="--", lw=1.1, label=("secondary: rate, LC4-like" if pipe.chan == "cum" else "secondary: cumulative, LPLC2-like")); self.a3.axhline(0.5, color="tab:orange", ls=":", lw=0.8); self.a3.set_xlabel("seconds ago", fontsize=8); self.a3.set_ylabel("turn (−1..1)   looming (0..1)", fontsize=8); self.a3b.set_ylabel("DNp01 (Hz)", color="tab:green", fontsize=8); self.a3.tick_params(labelsize=8); self.a3b.tick_params(labelsize=8)
        hh = self.a3.get_legend_handles_labels()[0] + self.a3b.get_legend_handles_labels()[0]; self.a3.legend(handles=hh, loc="lower left", fontsize=7, ncol=2, framealpha=0.85)
        a4 = self.fig.add_subplot(gs[1, 1]); self.a4 = a4; a4.set_xlim(0, 1.7); a4.set_ylim(0, 1); a4.set_aspect("equal", adjustable="box"); a4.set_xticks([]); a4.set_yticks([]); a4.set_title("Fly decision")
        self.tx_turn = a4.text(0.85, 0.88, "", ha="center", va="center", fontsize=24, fontweight="bold"); self.tx_cmd = a4.text(0.85, 0.77, "", ha="center", fontsize=9)
        a4.text(0.08, 0.655, "SPEED", fontsize=9, va="center"); a4.add_patch(patches.Rectangle((0.3, 0.62), 1.3, 0.07, fill=False, ec="k")); self.bar = a4.add_patch(patches.Rectangle((0.3, 0.62), 0.0, 0.07, fc="tab:blue")); self.tx_spd = a4.text(1.62, 0.655, "", fontsize=8, va="center", ha="left")
        self.tx_frz = a4.text(0.85, 0.50, "", ha="center", va="center", fontsize=28, fontweight="bold")
        self.fly = [a4.add_patch(patches.Ellipse((0, 0), 0.09, 0.19, fc="#8b5a2b")), a4.add_patch(patches.Circle((0, 0.12), 0.042, fc="#5c3a1a")), a4.add_patch(patches.FancyArrow(0, 0.16, 0, 0.09, width=0.011, head_width=0.045, head_length=0.04, fc="k", length_includes_head=True))]
        self.tx_wait = a4.text(0.85, 0.385, "", ha="center", va="center", fontsize=9, color="#c07000"); self.fly_c = (0.85, 0.13); ast = self.fig.add_axes([0, 0, 1, 0.045]); ast.axis("off"); self.tx_mode = ast.text(0.5, 0.35, "", ha="center", va="center", fontsize=9, color="gray", transform=ast.transAxes)
        am = self.fig.add_subplot(gs[:, 2]); am.set_xticks([]); am.set_yticks([]); [sp.set_visible(False) for sp in am.spines.values()]; am.set_title("Brain map: FlyWire cell bodies (2.5D)", fontsize=10)
        self.bmap = BrainMap((560, 520), inset=True); self.esc = EscapeState(); self.label = "SAFE"; self.im_map = am.imshow(np.zeros((520, 560, 3), np.uint8), aspect="equal")
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)

    def enable_blit(self):
        """Live window only: mark every artist that changes per frame as animated so FuncAnimation(blit=True) redraws just those (a full redraw costs ~115 ms; animated artists are skipped by a normal draw, so the GIF/MP4 recorder must not use this)."""
        art = [self.im_map, self.im1, self.t1, self.l_turn, self.l_loom, self.l_loom2, self.l_frz, self.l_dn, self.bar, self.tx_turn, self.tx_cmd, self.tx_spd, self.tx_frz, self.tx_wait, self.tx_mode, *self.fly, *self.hm.values(), *(self.hax[("16", e)].title for e in ("left", "right"))]
        art += [sp for ax in self.hax.values() for sp in ax.spines.values()]
        for a in art: a.set_animated(True)
        self.animated = art

    def show_card(self, title, lines):
        """Full-figure white title card (used by --record --card-seconds); hide_card() removes it again."""
        if not hasattr(self, "card_ax"):
            ax = self.fig.add_axes([0, 0, 1, 1], zorder=50); ax.set_axis_off(); ax.add_patch(patches.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="white", ec="none", zorder=0))
            self.card_title = ax.text(0.5, 0.64, "", ha="center", va="center", fontsize=21, fontweight="bold"); self.card_body = ax.text(0.5, 0.40, "", ha="center", va="center", fontsize=11.5, color="#333333", linespacing=1.5); self.card_ax = ax
        self.card_title.set_text(title); self.card_body.set_text("\n".join(lines)); self.card_ax.set_visible(True)

    def hide_card(self):
        if hasattr(self, "card_ax"): self.card_ax.set_visible(False)

    def set_mode(self, m):
        if m != self.mode: self.mode = m; self.p.reset(); self.esc = EscapeState(); self.t = 0.0                 # fresh front-end / trigger / steering for the new scene

    def on_key(self, ev):
        k = (ev.key or "").lower()
        if k in ("l", "b", "s"): self.set_mode(k.upper())
        elif k == " ": self.paused = not self.paused
        elif k == "q": plt.close(self.fig)

    def advance(self):
        if self.paused: return
        s = self.p.step(self.mode, self.t); self.label = self.esc.update(s["t"], trig_frozen=s["frozen"]); self.t += 1.0 / FPS; self.tr.append(s); self.state = s

    def draw(self, s=None):
        s = s or self.state; self.im1.set_data(s["img"]); self.t1.set_text(f"Camera view (320×180) — {MODES[s['mode']]}")
        tot = s["eye"]; more = None if abs(tot["left"] - tot["right"]) < 0.10 * max(tot.values()) + 1e-4 else max(tot, key=tot.get)     # per-neuron mean activity, >10% difference
        for (typ, eye), im in self.hm.items():
            im.set_data(np.tile(s["act"][(typ, eye)][self.sel][None, :], (6, 1))); ax = self.hax[(typ, eye)]
            for sp in ax.spines.values(): sp.set_edgecolor("#00e000" if eye == more else "k"); sp.set_linewidth(3 if eye == more else 0.8)
            if typ == "16": ax.set_title(f"{eye.upper()} eye  ({tot[eye]:.3f}/neuron)" + (" ★" if eye == more else ""), fontsize=8, pad=2, color="#009000" if eye == more else "k")
        T = np.array([x["t"] for x in self.tr]) - s["t"]; g = lambda key: np.array([x[key] for x in self.tr], float)
        self.l_turn.set_data(T, g("turn_raw")); self.l_loom.set_data(T, g("loom")); self.l_loom2.set_data(T, g("loom2")); self.l_dn.set_data(T, g("dn")); th = self.p.thetas; self.im_map.set_data(cv2.cvtColor(self.bmap.render(s["t"], glow(s["rate"], th["rate"]), glow(s["cum"], th["cum"]) if "cum" in th else 0.0, float(np.clip(s["dn"] / 1000.0, 0, 1)), self.label), cv2.COLOR_BGR2RGB)); self.l_frz.set_data(T, np.where(g("frozen") > 0, 1.2, np.nan))
        tn = float(np.clip(s["tcmd"] / (self.p.cfg.control.turn_max * self.p.cfg.control.turn_gain), -1, 1)); n = int(round(abs(tn) * 4))
        self.tx_turn.set_text("TURN: " + ("·" if n == 0 else ("→" if tn > 0 else "←") * n)); self.tx_cmd.set_text(f"raw decoder {s['turn_raw']:+.2f}  →  command {s['tcmd']:+.2f}" + ("  (suppressed by freeze)" if s["frozen"] else ""))
        self.bar.set_width(1.3 * s["speed"]); self.tx_spd.set_text(f"{s['speed']:.2f}"); jmp = self.label == "JUMP"; self.tx_frz.set_text("JUMP" if jmp else "FREEZE" if s["frozen"] else "GO"); self.tx_frz.set_color("#e07000" if jmp else "red" if s["frozen"] else "green"); self.tx_wait.set_text("rate high - waiting to re-trigger" if s["waiting"] else "")
        tr = mtransforms.Affine2D().rotate_deg(-tn * 35).translate(*self.fly_c) + self.a4.transData
        for p in self.fly: p.set_transform(tr)
        self.tx_mode.set_text(f"mode: {MODES[s['mode']]}   t={s['t']:.1f}s   [{self.p.trigger_kind}] looming {self.p.chan} {s['avg']:.2e} / threshold {self.p.theta:.2e}   [L] light  [B] looming  [S] static  [Space] pause  [Q] quit" + ("   PAUSED" if self.paused else ""))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--record", action="store_true"); ap.add_argument("--frontend", choices=("old", "radial"), default="radial"); ap.add_argument("--trigger", choices=("hybrid_b", "cum", "rate"), default="hybrid_b", help="freeze trigger (radial front-end): hybrid_b = detect on the cumulative channel, release on the rate channel, re-trigger when the rate confirms; cum / rate = plain trigger on that channel"); ap.add_argument("--tau-ms", type=float, default=120.0, help="leaky-average time constant of the rate channel")
    ap.add_argument("--hfov", type=float, default=120.0); ap.add_argument("--photo-every", type=int, default=3); ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--modes", default="LBS"); ap.add_argument("--out", default="outputs/brain_viz"); ap.add_argument("--formats", default="gif,mp4"); ap.add_argument("--out-fps", type=int, default=15)
    ap.add_argument("--names", default="", help="output file stems per mode, e.g. B=01a_looming,L=01b_phototaxis,S=01c_static"); ap.add_argument("--card-seconds", type=float, default=0.0, help="length of a title card before each recorded clip")
    a = ap.parse_args(); t0 = time.time(); pipe = Pipeline(a)
    print(f"pipeline ready in {time.time() - t0:.0f} s on {pipe.brain.dev}: front-end {a.frontend} ({pipe.trigger_kind} trigger, primary channel {pipe.chan}, rate tau {a.tau_ms:.0f} ms), hfov {a.hfov:.0f}, freeze threshold {pipe.theta:.2e} (1.3 x max over moving light + static), "
          f"DNp01 neurons {len(pipe.p01)}, LC4+LPLC2 drive neurons {len(pipe.lc)}, brain update every {a.photo_every} frames")
    if not a.record:
        v = Viz(pipe, a.modes[0]); v.advance(); v.draw(); v.enable_blit()
        from matplotlib.animation import FuncAnimation
        def tick(_):
            v.advance(); v.draw(); return v.animated
        ani = FuncAnimation(v.fig, tick, interval=1000 // FPS, blit=True, cache_frame_data=False); plt.show(); return
    import imageio_ffmpeg
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    from matplotlib.animation import FFMpegWriter, PillowWriter
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for m in a.modes.upper():
        nm_ = dict(kv.split("=") for kv in a.names.split(",") if kv).get(m, STILL[m]); v = Viz(pipe, m); v.p.reset(); v.t = 0.0; n = int(a.seconds * FPS); step = max(1, FPS // a.out_fps); stats = []; writers = []; saved = False
        if "gif" in a.formats: writers.append((PillowWriter(fps=a.out_fps), out / f"{nm_}.gif"))
        if "mp4" in a.formats: writers.append((FFMpegWriter(fps=a.out_fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-crf", "23"]), out / f"{nm_}.mp4"))
        ctx = [w.saving(v.fig, str(p), dpi=64) for w, p in writers]; [c.__enter__() for c in ctx]; t1 = time.time()
        if a.card_seconds > 0:                                                          # title card, then the clip
            trig_label = {"hybrid_b": "hybrid B trigger", "cum": "cumulative trigger", "rate": "rate trigger"}.get(pipe.trigger_kind, "trigger") if a.frontend == "radial" else "legacy front-end"
            expect = {"B": ["A dark disc expands from the centre of the view.", "Expected: FREEZE as the looming signal crosses its threshold, DNp01 fires, the turn command is suppressed."],
                      "L": ["A bright spot sweeps left and right.", "Expected: the fly turns toward the light (phototaxis), no freeze."],
                      "S": ["A uniform scene with sensor noise only.", "Expected: no turn, no freeze (cruise)."]}[m]
            v.show_card(f"Synthetic {MODES[m]} - {trig_label}", expect + ["", f"{a.seconds:.0f} s clip; the fly does not move (brain visualizer, no physics)."])
            for _ in range(int(a.card_seconds * a.out_fps)):
                for w, p_ in writers: w.grab_frame()
            v.hide_card()
        for i in range(n):
            v.advance(); s = v.state; stats.append((s["avg"], s["frozen"], s["dn"], s["turn_raw"], s["tcmd"], s["speed"], s["az_true"]))
            if i % step == 0:
                v.draw(s)
                for w, p in writers: w.grab_frame()
            if (m == "B" and s["loom"] > 0.9 and not saved) or (m != "B" and i == int(n * 0.45)): v.draw(s); v.fig.savefig(out / f"{nm_}_still.png", dpi=80); saved = True
        [c.__exit__(None, None, None) for c in ctx]; S = np.array(stats, float)
        print(f"[{m}] {MODES[m]:14s} {time.time() - t1:4.0f} s | looming avg max {S[:, 0].max():.2e} ({S[:, 0].max() / pipe.theta:.1f}x threshold) | frozen {S[:, 1].mean():.0%} of frames | DNp01 max {S[:, 2].max():.0f} Hz | "
              f"phototaxis turn {S[:, 3].min():+.2f}..{S[:, 3].max():+.2f} | command {S[:, 4].min():+.2f}..{S[:, 4].max():+.2f} | speed {S[:, 5].min():.2f}..{S[:, 5].max():.2f}", flush=True)
        if m == "L":
            ex = -np.sin(np.deg2rad(S[:, 6])); big = np.abs(S[:, 6]) > 5; print(f"    light truth check: corr(turn, -sin(true bearing)) = {np.corrcoef(S[:, 3], ex)[0, 1]:+.2f}, sign correct for |bearing| > 5 deg: {(np.sign(S[big, 3]) == np.sign(ex[big])).mean():.0%}", flush=True)
        plt.close(v.fig)


if __name__ == "__main__":
    main()
