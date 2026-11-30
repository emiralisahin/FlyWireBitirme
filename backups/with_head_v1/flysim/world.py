"""FlyGym/MuJoCo world: arena with a light target, fly, controller, state accessors."""
import numpy as np
import mujoco

from .config import COLORS
from flygym_gymnasium import Fly, preprogrammed
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController


class ArenaWithLight(FlatTerrain):
    def __init__(self, light_pos, radius=0.6, rgba=(1.0, 1.0, 0.2, 1.0)):
        super().__init__()
        body = self.root_element.worldbody.add("body", name="light_target", pos=list(light_pos))
        body.add("geom", name="light_geom", type="sphere", size=[radius],
                 rgba=list(rgba), contype=0, conaffinity=0, mass=0)
        body.add("light", name="light_source", pos=[0, 0, 0], directional=False,
                 diffuse=[1, 1, 1], specular=[1, 1, 1], castshadow=False, cutoff=180)


def _contact_placements():
    contact = list(preprogrammed.all_tarsi_links)
    contact += [f"{leg}Tibia" for leg in ("LF", "LM", "LH", "RF", "RM", "RH")]
    return contact


def _unwrap(x):
    return x.ptr if hasattr(x, "ptr") else x


class World:
    """Owns the FlyGym controller and exposes raw MuJoCo model/data plus pose helpers."""

    def __init__(self, light_pos, radius=0.6, enable_vision=False, cpg_freq=12.0,
                 color="yellow", head=None):
        self.light_pos = np.asarray(light_pos, dtype=float)
        fly = Fly(name="fly0", enable_vision=enable_vision, render_raw_vision=enable_vision,
                  contact_sensor_placements=_contact_placements())
        arena = ArenaWithLight(self.light_pos, radius, COLORS[color][0])
        self.controller = HybridTurningController(fly=fly, cameras=[], arena=arena,
                                                  intrinsic_freqs=np.ones(6) * cpg_freq)
        self.controller.reset()

        ph = self.controller.physics
        self.mj_m, self.mj_d = _unwrap(ph.model), _unwrap(ph.data)
        self._light_body = mujoco.mj_name2id(self.mj_m, mujoco.mjtObj.mjOBJ_BODY, "light_target")
        self._thorax = next((i for i in range(self.mj_m.nbody)
                             if "thorax" in self.mj_m.body(i).name.lower()), 0)

        # Neck yaw: the joint is a passive spring, so the commanded yaw is its rest angle.
        self._head_q = self._head_max = None
        if head is not None and head.enabled:
            # The model's names are swapped: "joint_Head_yaw" spins about the body's x axis (it
            # tilts the head sideways), and "joint_Head_roll" has the vertical z axis. Pick by axis.
            jid = next(i for i in range(self.mj_m.njnt)
                       if "joint_Head" in self.mj_m.joint(i).name
                       and abs(self.mj_m.jnt_axis[i][2]) > 0.99)
            self._head_q = int(self.mj_m.jnt_qposadr[jid])
            self.mj_m.jnt_stiffness[jid] = head.stiffness
            self.mj_m.dof_damping[self.mj_m.jnt_dofadr[jid]] = head.damping
            self._head_max = np.deg2rad(head.max_yaw_deg)

    # -- pose ---------------------------------------------------------------
    def fly_pos(self) -> np.ndarray:
        return self.mj_d.xpos[self._thorax].copy()

    def heading(self) -> float:
        """Yaw (rad) of the thorax; 0 = facing +x, counter-clockwise positive (left = +y)."""
        w, x, y, z = self.mj_d.xquat[self._thorax]
        return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def bearing_to_light(self) -> float:
        """Light bearing relative to heading, wrapped to [-pi, pi]. Positive = light on the left."""
        p = self.fly_pos()[:2]
        ang = np.arctan2(self.light_pos[1] - p[1], self.light_pos[0] - p[0])
        return float((ang - self.heading() + np.pi) % (2 * np.pi) - np.pi)

    def dist_to_light(self) -> float:
        return float(np.linalg.norm(self.fly_pos()[:2] - self.light_pos[:2]))

    def head_yaw(self) -> float:
        """Actual neck yaw (rad) relative to the thorax; 0 if the head is not actuated."""
        return 0.0 if self._head_q is None else float(self.mj_d.qpos[self._head_q])

    def set_head_yaw(self, target: float) -> float:
        """Command the neck yaw (rad, clipped to the limit); returns the clipped target."""
        if self._head_q is None:
            return 0.0
        target = float(np.clip(target, -self._head_max, self._head_max))
        self.mj_m.qpos_spring[self._head_q] = target
        return target

    def set_light(self, pos):
        """Move the target (used for vision calibration; also valid mid-simulation)."""
        self.light_pos = np.asarray(pos, dtype=float)
        self.mj_m.body_pos[self._light_body] = self.light_pos
        mujoco.mj_forward(self.mj_m, self.mj_d)

    # -- stepping -----------------------------------------------------------
    def step(self, left_amp: float, right_amp: float):
        self.controller.step(np.array([[left_amp], [right_amp]]))

    def close(self):
        try:
            self.controller.close()
        except Exception:
            pass


class TopDownCamera:
    def __init__(self, world: World, width=640, height=480, distance=3.5):
        self.world = world
        self.renderer = mujoco.Renderer(world.mj_m, height=height, width=width)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.azimuth, self.cam.elevation = distance, 90, -90

    def frame(self) -> np.ndarray:
        self.cam.lookat[:] = self.world.fly_pos()
        self.renderer.update_scene(self.world.mj_d, camera=self.cam)
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()
