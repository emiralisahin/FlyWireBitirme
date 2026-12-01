"""Unified 2.5D brain map used by all four demos (replaces the earlier telemetry panels). Additive: no frozen module is modified (the escape timings are only read from sim_hybrid).

BrainMap(size)      draws a FlyWire cell-body point cloud (data/coordinates.csv.gz; positions are single points per neuron, probably the cell-body supervoxel, NOT arbors) as a 2.5D frontal view:
                    dorsal up, fly's left on the image left, slow yaw wobble + depth shading, silhouette from 40,000 neurons and 5,000 dots. LC4 (all 104, purple rings, large glow),
                    LPLC2 (all 210, magenta filled dots, small glow) and DNp01 (both, red) are drawn on top and glow with their activity. Optional zoom inset magnifies the left LC4 / LPLC2 cluster.
EscapeState         the hybrid arbitration of flysim.sim_hybrid.run_hybrid (escape='jump', also copied in scripts/make_flygym_demo.py): the first trigger starts FREEZE for ESC_FREEZE_S (100 ms),
                    then JUMP for JUMP_S (100 ms), then normal arbitration (FREEZE again only while the trigger is still latched). Labels: SAFE, FREEZE, JUMP, RECOVER (the RECOVER_S = 1 s after a jump
                    while nothing is frozen). `update(t, trig_frozen=...)` reproduces the timing from the trigger latch; `update(t, frozen=..., jumping=...)` takes the flags of a real simulation loop.
                    Unlike the simulator (one escape per run) it re-arms when the state is back to SAFE, so the live demos can repeat.
BrainReadout        LIF readout of DNp01 (current proportional to the looming signal into the LC4 + LPLC2 neurons, as scripts/brain_viz.py does).
glow(x, th)         common activity -> glow mapping: log10(1 + x / threshold) / log10(21), clipped to 0..1 (threshold -> 0.23, 20x threshold -> 1).

Honesty: the looming channels are the Python front-end (LPLC2-like cumulative, LC4-like rate), the freeze / jump decision is made by the front-end trigger, DNp01 is a readout (saturates at the 1000 Hz
simulation cap) and the jump itself is a physics shortcut in FlyGym; the map shows the intent (BANC: DNp01 reaches the jump motor neuron TTMn and PSI directly, 28 synapses, not simulated). All neurons of a type
glow together (no retinotopic modulation).
"""
import cv2
import numpy as np
import pandas as pd

from .config import DATA_DIR
from .sim_hybrid import ESC_FREEZE_S, JUMP_S

FONT = cv2.FONT_HERSHEY_SIMPLEX; RECOVER_S = 1.0
STATE_COL = {"SAFE": (90, 220, 90), "FREEZE": (0, 230, 255), "JUMP": (60, 60, 255), "RECOVER": (255, 160, 70), "CALIB": (170, 170, 170)}      # BGR
STATE_SUB = {"SAFE": "normal phototaxis / idle", "FREEZE": "startle (100 ms)", "JUMP": "escape intent: DNp01 -> TTMn / PSI", "RECOVER": "returning to normal", "CALIB": "calibrating"}
COL = dict(LC4=(230, 70, 130), LPLC2=(200, 50, 255), DNp01=(40, 40, 255))                                                                      # BGR: purple, magenta, red


def glow(x, th):
    return float(np.clip(np.log10(1.0 + max(float(x), 0.0) / max(float(th), 1e-12)) / np.log10(21.0), 0.0, 1.0))


class EscapeState:
    def __init__(self):
        self.t0, self.done, self.t_jump_end, self.jumped = None, False, -1e9, False; self.label = "SAFE"

    def update(self, t, trig_frozen=None, frozen=None, jumping=None):
        if frozen is None:                                                   # derive the flags from the trigger latch exactly like sim_hybrid / make_flygym_demo
            frozen, jumping = bool(trig_frozen), False
            if self.t0 is None and frozen and not self.done: self.t0 = t
            if self.t0 is not None:
                te = t - self.t0
                if te < ESC_FREEZE_S: frozen = True
                elif te < ESC_FREEZE_S + JUMP_S: frozen, jumping = False, True
                else: self.t0, self.done = None, True
        if jumping: self.jumped = True
        elif self.jumped: self.t_jump_end, self.jumped = t, False
        self.label = "JUMP" if jumping else "FREEZE" if frozen else "RECOVER" if t - self.t_jump_end < RECOVER_S else "SAFE"
        if self.label == "SAFE" and not frozen: self.done = False          # re-arm for the next event (the simulator runs one escape per run)
        return self.label


class BrainReadout:
    """DNp01 readout from the LIF brain. `brain` = flysim.brain.LIFBrain."""
    def __init__(self, brain, dt_ms=1.0):
        import torch
        self.brain, self.dt = brain, float(dt_ms); ct = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz"); prim = dict(zip(ct.root_id, ct.primary_type.astype(str)))
        cls = brain.classification; types = np.array([prim.get(r, "?") for r in cls.iloc[brain.out_idx].root_id.values]); self.p01 = np.where(types == "DNp01")[0]
        vis = pd.read_csv(DATA_DIR / "visual_neuron_types.csv.gz"); root2row = dict(zip(cls.root_id.values, np.arange(len(cls)))); lc = vis[vis.type.isin(["LC4", "LPLC2"])]
        self.lc = torch.tensor([root2row[r] for r in lc.root_id if r in root2row], dtype=torch.long, device=brain.dev)

    def dnp01(self, I, lc_i, warmup):
        """DNp01 Hz from a LIF run with current `lc_i` into LC4 + LPLC2 on top of the input vector `I`; 0 when lc_i < 2 (DNp01 is silent below that, measured in scripts/brain_viz.py)."""
        if lc_i < 2.0: return 0.0
        I2 = I.clone(); I2[self.lc] = float(lc_i); r = self.brain.snapshot(I2, warmup=warmup).cpu().numpy(); return float(r[self.p01].mean() * 1000.0 / self.dt)


def _load():
    c = pd.read_csv(DATA_DIR / "coordinates.csv.gz"); c[["x", "y", "z"]] = np.array([[float(v) for v in s.strip("[]").split()] for s in c.position])
    g = c.groupby("root_id")[["x", "y", "z"]].mean()                         # 238,909 rows for 139,255 neurons: average the supervoxels of one neuron
    cl = pd.read_csv(DATA_DIR / "classification.csv.gz").set_index("root_id"); ct = pd.read_csv(DATA_DIR / "consolidated_cell_types.csv.gz"); prim = dict(zip(ct.root_id, ct.primary_type.astype(str)))
    vis = pd.read_csv(DATA_DIR / "visual_neuron_types.csv.gz"); d = g.join(cl, how="left")
    key = {"LC4": g.loc[vis[vis.type == "LC4"].root_id.values].values, "LPLC2": g.loc[vis[vis.type == "LPLC2"].root_id.values].values, "DNp01": g.loc[[r for r, t in prim.items() if t == "DNp01" and r in g.index]].values}
    optic = d[(d.super_class == "optic") & (d["class"] != "visual")].index.values; rest = d[d.super_class != "optic"].index.values; rng = np.random.default_rng(0)
    bg = g.loc[np.r_[rng.choice(optic, 2500, replace=False), rng.choice(rest, 2500, replace=False)]].values
    return bg, key, g.values, g.values[rng.choice(len(g), 40000, replace=False)]


_DATA = {}


def put(img, s, org, scale=0.5, col=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA); cv2.putText(img, s, org, FONT, scale, col, thick, cv2.LINE_AA)


class BrainMap:
    def __init__(self, size=(640, 480), n_yaw=24, yaw_deg=14.0, period_s=8.0, inset=False):
        if not _DATA: _DATA["d"] = _load()
        bg, key, allxyz, dens = _DATA["d"]; self.W, self.H = size; self.n_yaw, self.period, self.inset = n_yaw, period_s, inset; W, H = self.W, self.H; self.s = H / 480.0
        self.c0 = np.median(allxyz, axis=0); ext = np.ptp(allxyz[:, [0, 1]], axis=0); self.scale = min(0.94 * W / ext[0], 0.60 * H / ext[1]); self.cx, self.cy = W / 2, H * 0.42
        self.zspan = float(np.ptp(allxyz[:, 2])); self.key_xyz = key; self.bg_xyz = bg
        kl = np.r_[key["LC4"], key["LPLC2"]]; kl = kl[kl[:, 0] < self.c0[0]]; self.cl = kl.mean(axis=0); span = np.ptp(kl[:, [0, 1]], axis=0); self.IS = int(0.36 * H); self.sc_i = 0.9 * self.IS / max(float(span.max()), 1.0)
        self.base, self.pk, self.pi_bg, self.pi_key = [], [], [], []
        for k in range(n_yaw):
            yaw = np.deg2rad(yaw_deg) * np.sin(2 * np.pi * k / n_yaw); canvas = np.zeros((H, W, 3), np.float32)
            pdn, _ = self._proj(dens, yaw); hist = np.histogram2d(pdn[:, 1], pdn[:, 0], bins=[H, W], range=[[0, H], [0, W]])[0].astype(np.float32); hb = cv2.GaussianBlur(hist, (0, 0), 7 * self.s * 0.7); hb /= np.percentile(hb[hb > 0], 99) + 1e-9
            canvas += (np.clip(hb, 0, 1) ** 0.7)[..., None] * np.array([0.34, 0.24, 0.17], np.float32); sil = (hb > 0.05).astype(np.uint8)
            px, zr = self._proj(bg, yaw); depth = np.clip(0.55 + 0.45 * (-zr / self.zspan + 0.5), 0.25, 1.0); ix = np.clip(px[:, 0].astype(int), 0, W - 1); iy = np.clip(px[:, 1].astype(int), 0, H - 1)
            for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)): np.add.at(canvas, (np.clip(iy + dy, 0, H - 1), np.clip(ix + dx, 0, W - 1)), depth[:, None] * np.array([105.0, 95.0, 85.0])[None, :] / 255.0 * 0.55)
            img = np.clip(canvas * 255, 0, 255).astype(np.uint8); cnt, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(img, cnt, -1, (120, 100, 85), 1, cv2.LINE_AA)
            self.base.append(img); self.pk.append({n: self._proj(P, yaw)[0] for n, P in key.items()})
            if inset: self.pi_bg.append(self._proj(bg, yaw, self.sc_i, self.IS / 2, self.IS / 2, self.cl)[0]); self.pi_key.append({n: self._proj(key[n], yaw, self.sc_i, self.IS / 2, self.IS / 2, self.cl)[0] for n in ("LC4", "LPLC2")})

    def _proj(self, P, yaw, sc=None, ox=None, oy=None, cen=None):
        sc = self.scale if sc is None else sc; ox = self.cx if ox is None else ox; oy = self.cy if oy is None else oy; Q = P - (self.c0 if cen is None else cen)
        xr = Q[:, 0] * np.cos(yaw) + Q[:, 2] * np.sin(yaw); zr = -Q[:, 0] * np.sin(yaw) + Q[:, 2] * np.cos(yaw)
        return np.c_[ox + xr * sc, oy + Q[:, 1] * sc].astype(np.float32), zr

    def render(self, t, lc4=0.0, lplc2=0.0, dnp01=0.0, state="SAFE", note=None):
        """lc4 / lplc2 / dnp01: activity 0..1 (use glow()); state: SAFE / FREEZE / JUMP / RECOVER (EscapeState.label). Returns a BGR uint8 image of the configured size."""
        W, H, s = self.W, self.H, self.s; k = int(((t / self.period) % 1.0) * self.n_yaw) % self.n_yaw; canvas = self.base[k].astype(np.float32) / 255.0; layer = np.zeros_like(canvas); g = dict(LC4=lc4, LPLC2=lplc2, DNp01=dnp01)
        for n in ("LC4", "LPLC2", "DNp01"):
            col = np.array(COL[n], np.float32) / 255.0; gl = g[n]; rc, rg = {"LC4": (max(3, round(3.2 * s)), max(4, round(6 * s))), "LPLC2": (max(1, round(1.6 * s)), max(2, round(2.5 * s))), "DNp01": (max(4, round(5 * s)), max(6, round(7.5 * s)))}[n]
            for (x, y) in self.pk[k][n]:
                cv2.circle(canvas, (int(x), int(y)), rc, tuple(float(v) * (0.55 + 0.45 * gl) for v in col), 1 if n == "LC4" else -1, cv2.LINE_AA); cv2.circle(layer, (int(x), int(y)), rg, tuple(float(v) * gl for v in col), -1, cv2.LINE_AA)
        canvas += cv2.GaussianBlur(layer, (0, 0), 9 * s) * 1.1 + cv2.GaussianBlur(layer, (0, 0), 3 * s) * 0.35; img = np.clip(canvas * 255, 0, 255).astype(np.uint8); fs = 0.5 * s; sc = STATE_COL.get(state, (200, 200, 200))
        put(img, "FlyWire brain map (2.5D)", (8, int(20 * s)), 0.55 * s, (255, 255, 255), 1); put(img, "frontal view, cell-body positions, dorsal up", (8, int(36 * s)), 0.36 * s, (180, 180, 180))
        for i, (n, lab) in enumerate((("LC4", "LC4 (rate)"), ("LPLC2", "LPLC2 (cum)"), ("DNp01", "DNp01"))):
            y = H - int((64 - 20 * i) * s); cv2.circle(img, (int(14 * s), y - int(4 * s)), max(3, int(5 * s)), COL[n], 1 if n == "LC4" else -1, cv2.LINE_AA); put(img, lab, (int(26 * s), y), 0.4 * s)
            x0, x1 = int(112 * s), int(112 * s) + int(0.28 * W); cv2.rectangle(img, (x0, y - int(9 * s)), (x1, y + int(2 * s)), (90, 90, 90), 1); cv2.rectangle(img, (x0 + 1, y - int(8 * s)), (x0 + 1 + int((x1 - x0 - 2) * g[n]), y + int(1 * s)), COL[n], -1)
        if self.inset:
            IS = self.IS; ins = np.zeros((IS, IS, 3), np.float32)
            for (x, y) in self.pi_bg[k]:
                if 2 <= x < IS - 2 and 2 <= y < IS - 2: cv2.circle(ins, (int(x), int(y)), 1, (0.32, 0.28, 0.24), -1)
            lay2 = np.zeros_like(ins)
            for n in ("LC4", "LPLC2"):
                col = np.array(COL[n], np.float32) / 255.0
                for (x, y) in self.pi_key[k][n]: cv2.circle(ins, (int(x), int(y)), int((5 if n == "LC4" else 3) * s), tuple(float(v) * (0.6 + 0.4 * g[n]) for v in col), 1 if n == "LC4" else -1, cv2.LINE_AA); cv2.circle(lay2, (int(x), int(y)), int(4 * s), tuple(float(v) * g[n] for v in col), -1, cv2.LINE_AA)
            ins += cv2.GaussianBlur(lay2, (0, 0), 5 * s) * 0.9; i8 = np.clip(ins * 255, 0, 255).astype(np.uint8); cv2.rectangle(i8, (0, 0), (IS - 1, IS - 1), (110, 110, 110), 1); x0 = W - IS - 8; y0 = H - IS - 22
            img[y0:y0 + IS, x0:x0 + IS] = i8; put(img, "zoom: left LC4 / LPLC2", (x0, y0 - 6), 0.34 * s, (200, 200, 200))
        if note: put(img, note, (8, H - 6), 0.33 * s, (170, 170, 170))
        return self.stamp_state(img, state, clear=False)

    def stamp_state(self, img, state, clear=True):
        """Cheap (about 1 ms): draw the state badge, its sub-label and the coloured border onto a map image. The heavy part of render() can be produced by a background thread at a lower rate; stamping the
        CURRENT state on its latest image every frame keeps a 100 ms JUMP visible even when the scene render is slower than that."""
        img = img.copy() if clear else img; W, H, s = self.W, self.H, self.s; sc = STATE_COL.get(state, (200, 200, 200))
        if clear: img[0:int(56 * s), W - int(275 * s):W] = 0; cv2.rectangle(img, (0, 0), (W - 1, H - 1), (0, 0, 0), 8)
        put(img, state, (W - int(150 * s), int(30 * s)), 0.95 * s, sc, 2); put(img, STATE_SUB.get(state, ""), (W - int(250 * s), int(48 * s)), 0.36 * s, sc)
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), sc, 6 if state == "JUMP" else 3)
        return img
