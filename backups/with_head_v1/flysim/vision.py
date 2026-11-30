"""Compound-eye vision: find the colored target in each eye and estimate its bearing.

Each eye is rendered at retina resolution and reduced to one "yellowness" value per ommatidium
(min(R, G) - B - 1.5|R - G|). Sky (white), floor (gray / brown stripes) and the fly's own body (red / tan)
all score low; the target sphere scores ~200. The centroid column of the lit ommatidia is mapped
to a bearing with a lookup table built once at startup by sweeping the target around the fly
(the two eyes are mirror images, so one table serves both).
"""
import mujoco
import numpy as np
from flygym_gymnasium.vision import Retina

from .config import COLORS, Config
from .world import World

LEFT_EYE_CAM = "fly0/LEye_cam"    # anatomical left eye (sees the +y side of the fly)
RIGHT_EYE_CAM = "fly0/REye_cam"


class Eyes:
    def __init__(self, world: World, cfg: Config):
        self.world, self.vp = world, cfg.vision
        self._on = list(COLORS[cfg.sim.light_color][1])                       # target's lit channels
        self._off = [c for c in range(3) if c not in self._on]
        self.retina = Retina()
        id_map = self.retina.ommatidia_id_map
        self._ids = id_map.ravel().astype(np.int64)
        self._n = int(id_map.max()) + 1                     # index 0 = no ommatidium
        self._counts = np.maximum(np.bincount(self._ids, minlength=self._n), 1)
        cols = np.broadcast_to(np.arange(id_map.shape[1]), id_map.shape).ravel()
        self._omm_col = np.bincount(self._ids, weights=cols, minlength=self._n) / self._counts

        self.cams = {n: cid for cid in range(world.mj_m.ncam)
                     if (n := world.mj_m.camera(cid).name) in (LEFT_EYE_CAM, RIGHT_EYE_CAM)}
        self.renderers = {n: mujoco.Renderer(world.mj_m, height=self.retina.nrows,
                                             width=self.retina.ncols) for n in self.cams}
        self._cal_col = self._cal_bearing = None
        self._area = {}
        self.calibrate_bearing_table()
        self.calibrate_distance_table()

    # -- perception -----------------------------------------------------------
    def _lit_ommatidia(self, cam_name: str) -> np.ndarray:
        r = self.renderers[cam_name]
        r.update_scene(self.world.mj_d, camera=self.cams[cam_name])
        img = r.render().astype(np.int32)
        # Color match: lowest "on" channel minus highest "off" channel, minus a penalty for
        # imbalance among the on channels. For yellow (on=R,G off=B) this is exactly
        # min(R,G) - B - 1.5|R-G|: the fly's amber legs have G << R and are rejected.
        on, off = img[:, :, self._on], img[:, :, self._off]
        yellow = (on.min(-1) - off.max(-1) - 1.5 * (on.max(-1) - on.min(-1))).ravel()
        mean = np.bincount(self._ids, weights=yellow, minlength=self._n) / self._counts
        lit = mean > self.vp.yellow_threshold
        lit[0] = False
        self._area[cam_name] = int((yellow > self.vp.yellow_threshold).sum())
        return lit

    def observe(self) -> dict[str, tuple[int, float | None]]:
        """{eye: (n_lit_ommatidia, centroid_column or None)}"""
        out = {}
        for name in self.cams:
            lit = self._lit_ommatidia(name)
            n = int(lit.sum())
            out[name] = (n, float(self._omm_col[lit].mean()) if n else None)
        return out

    def bearing(self) -> tuple[float | None, int]:
        """(bearing rad, total lit ommatidia). Bearing > 0 = light on the left; None = not seen."""
        obs = self.observe()
        est, wts = [], []
        for name, sign in ((LEFT_EYE_CAM, 1.0), (RIGHT_EYE_CAM, -1.0)):
            n, col = obs.get(name, (0, None))
            if n >= self.vp.min_lit:
                est.append(sign * self._col_to_bearing(col if sign > 0 else self.retina.ncols - col))
                wts.append(n)
        total = sum(n for n, _ in obs.values())
        if not est:
            return None, total
        return float(np.average(est, weights=wts)), total

    # -- calibration ------------------------------------------------------------
    def _col_to_bearing(self, col: float) -> float:
        return float(np.interp(col, self._cal_col, self._cal_bearing))

    def calibrate_bearing_table(self):
        """Sweep the light around the fly (left eye only; right eye is its mirror image)."""
        w, vp = self.world, self.vp
        origin, heading, saved = w.fly_pos(), w.heading(), w.light_pos.copy()
        cols, bearings = [], []
        for b in np.deg2rad(np.arange(-150, 151, 3)):
            ang = heading + b
            w.set_light([origin[0] + vp.calib_dist * np.cos(ang),
                         origin[1] + vp.calib_dist * np.sin(ang), saved[2]])
            lit = self._lit_ommatidia(LEFT_EYE_CAM)
            if lit.sum() >= vp.min_lit:
                cols.append(self._omm_col[lit].mean()); bearings.append(b)
        w.set_light(saved)
        order = np.argsort(cols)
        self._cal_col = np.array(cols)[order]
        self._cal_bearing = np.array(bearings)[order]
        mono = np.all(np.diff(self._cal_bearing) <= 0) or np.all(np.diff(self._cal_bearing) >= 0)
        print(f"  [vision] bearing table: {len(cols)} points, left eye sees "
              f"{np.rad2deg(min(bearings)):.0f}..{np.rad2deg(max(bearings)):.0f} deg, "
              f"monotonic={mono}")

    # -- distance from apparent size ---------------------------------------------
    def distance(self, bearing: float | None) -> float | None:
        """Distance from the yellow pixel area (both eyes) of the last observe()/bearing() call.

        Apparent size depends on bearing (off-axis the sphere is foreshortened by the eye
        geometry), so the area->distance map is interpolated between per-bearing curves (log-log).
        Valid from `dist_min` outward: closer than that the sphere fills the view and the
        area stops changing, so the estimate is clamped there.  None if nothing is seen.
        """
        area = sum(self._area.values())
        if bearing is None or area < self.vp.min_area:
            return None
        ab = abs(bearing)
        curve = np.array([np.interp(ab, self._dist_bearings, self._dist_areas[:, i])
                          for i in range(len(self._dist_grid))])      # area at each grid distance
        # Apparent area ~ 1/d^2, so interpolate in log-log (smooth, near-linear); areas fall
        # monotonically with distance, so reverse for ascending x.
        la = np.log(np.maximum(curve[::-1], 1.0))
        return float(np.exp(np.interp(np.log(area), la, np.log(self._dist_grid[::-1]))))

    def calibrate_distance_table(self):
        w, vp = self.world, self.vp
        origin, heading, saved = w.fly_pos(), w.heading(), w.light_pos.copy()
        self._dist_grid = np.concatenate([np.arange(vp.dist_min, 3.0, 0.2), np.arange(3.0, 12.01, 0.5)])
        self._dist_bearings = np.deg2rad(np.arange(0, 151, 15))
        tab = np.zeros((len(self._dist_bearings), len(self._dist_grid)))
        for i, b in enumerate(self._dist_bearings):
            for j, d in enumerate(self._dist_grid):
                ang = heading + b   # left side; the eyes are mirror images
                w.set_light([origin[0] + d * np.cos(ang), origin[1] + d * np.sin(ang), saved[2]])
                for name in self.cams:
                    self._lit_ommatidia(name)
                tab[i, j] = sum(self._area.values())
            # enforce monotone decrease with distance (removes render noise)
            tab[i] = np.minimum.accumulate(tab[i] + 1e-6 * np.arange(len(tab[i]))[::-1])
        w.set_light(saved)
        self._dist_areas = tab
        print(f"  [vision] distance table: d={self._dist_grid[0]:.1f}..{self._dist_grid[-1]:.0f}, "
              f"area at 0deg: {tab[0, 0]:.0f} -> {tab[0, -1]:.0f}")

    def close(self):
        for r in self.renderers.values():
            r.close()
