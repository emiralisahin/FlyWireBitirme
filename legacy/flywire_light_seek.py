# flywire_light_seek.py — v8 (sentetik mod, vision kapalı)
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import torch
import scipy.sparse as sp
import pandas as pd
import os, gc
import mujoco
import imageio.v2 as imageio
from flygym_gymnasium import Fly, preprogrammed
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {dev}")

LIGHT_POS = np.array([5.0, 4.0, 0.8])
print(f"Light position: {LIGHT_POS}")

SCALE_FWD = 200.0
SCALE_TURN = 300.0

class ArenaWithLight(FlatTerrain):
    def __init__(self, light_pos):
        super().__init__()
        body = self.root_element.worldbody.add('body', name='light_target', pos=light_pos.tolist())
        body.add('geom', name='light_geom', type='sphere', size=[0.4],
                 rgba=[1.0, 1.0, 0.2, 1.0], contype=0, conaffinity=0, mass=0)
        body.add('light', name='light_source', pos=[0, 0, 0],
                 directional=False, diffuse=[1, 1, 0.5],
                 specular=[1, 1, 1], castshadow=False, cutoff=180)

# [1] FlyWire LIF
print("[1] FlyWire LIF...")
W = sp.load_npz("data/W.npz")
io = np.load("data/io_idx.npz")
in_left, in_right, out_idx = io["in_left"], io["in_right"], io["out_idx"]
N = W.shape[0]

WT = torch.sparse_csr_tensor(
    torch.from_numpy(W.T.tocsr().indptr).long(),
    torch.from_numpy(W.T.tocsr().indices).long(),
    torch.from_numpy(W.T.tocsr().data).float(),
    size=W.shape).to(dev)
outT = torch.from_numpy(out_idx).long().to(dev)
inL = torch.from_numpy(in_left).long().to(dev)
inR = torch.from_numpy(in_right).long().to(dev)

V_REST, V_RESET, THR = -52.0, -52.0, -45.0
TAU, DT = 20.0, 1.0
W_SYN = 0.10   # sentetik modda biraz artırıldı

v_brain = torch.full((N,), V_REST, device=dev)
s_brain = torch.zeros((N,), device=dev)

# [2] İnen nöron lateralizasyonu
print("\n[2] İnen nöron lateralizasyonu...")
cls = pd.read_csv("data/classification.csv.gz")
cls.columns = [c.strip().lower().replace(" ", "_") for c in cls.columns]
out_sides = cls.iloc[out_idx]["side"].values
out_left  = np.where(out_sides == "left")[0]
out_right = np.where(out_sides == "right")[0]
print(f"  İnen sol: {len(out_left)}, sağ: {len(out_right)}")

# [3] Fly + Arena + Controller
print("\n[3] Fly + Arena + Controller...")
contact = list(preprogrammed.all_tarsi_links)
for leg in ['LF', 'LM', 'LH', 'RF', 'RM', 'RH']:
    contact.append(f'{leg}Tibia')

fly = Fly(name="fly0", contact_sensor_placements=contact)
arena = ArenaWithLight(LIGHT_POS)
controller = HybridTurningController(fly=fly, cameras=[], arena=arena)
obs = controller.reset()
print("  Controller OK")

ph = controller.physics
mj_m = ph.model.ptr if hasattr(ph.model, 'ptr') else ph.model
mj_d = ph.data.ptr if hasattr(ph.data, 'ptr') else ph.data
print(f"  nbody={mj_m.nbody}, ncam={mj_m.ncam}")

# [4] Ana döngü
print("\n[4] Ana döngü (30000 adım)...")
renderer = mujoco.Renderer(mj_m, height=480, width=640)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance = 3.5
cam.azimuth = 90
cam.elevation = -90

os.makedirs("frames", exist_ok=True)
frames = []
trajectory = []

def get_fly_pos():
    for i in range(mj_m.nbody):
        n = mj_m.body(i).name.lower()
        if 'c_thorax' in n or 'thorax' in n:
            return mj_d.xpos[i].copy()
    return mj_d.xpos[0].copy()

def get_heading():
    for i in range(mj_m.nbody):
        n = mj_m.body(i).name.lower()
        if 'c_thorax' in n or 'thorax' in n:
            w, x, y, z = mj_d.xquat[i]
            return float(np.arctan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)))
    return 0.0

left_rate = 0.0
right_rate = 0.0
alpha = 0.1

for step in range(30000):
    if step % 10 == 0:
        # ★ Sentetik ışık açısı
        fly_pos = get_fly_pos()[:2]
        heading = get_heading()
        light_ang = np.arctan2(LIGHT_POS[1] - fly_pos[1], LIGHT_POS[0] - fly_pos[0])
        rel_ang = (light_ang - heading + np.pi) % (2*np.pi) - np.pi

        # rel_ang > 0 → ışık solda → sol retina daha fazla
        # rel_ang < 0 → ışık sağda → sağ retina daha fazla
        I_ext = torch.zeros(N, device=dev)
        base = 2.0
        I_ext[inL] = base + max(0.0, rel_ang) * 5.0
        I_ext[inR] = base + max(0.0, -rel_ang) * 5.0

        if step == 0:
            print(f"  [DIAG] rel_ang={rel_ang:+.2f} rad, sol_I={I_ext[inL].mean().item():.2f}, sağ_I={I_ext[inR].mean().item():.2f}")

    # LIF her 10 adımda
    if step % 10 == 0:
        v_brain = v_brain + DT/TAU*(V_REST - v_brain) + W_SYN*(WT @ s_brain) + I_ext
        s_brain = (v_brain >= THR).float()
        v_brain = torch.where(s_brain > 0, torch.full_like(v_brain, V_RESET), v_brain)

        l_inst = float(s_brain[outT[out_left]].mean().item()) if len(out_left) else 0.0
        r_inst = float(s_brain[outT[out_right]].mean().item()) if len(out_right) else 0.0
        left_rate = (1 - alpha) * left_rate + alpha * l_inst
        right_rate = (1 - alpha) * right_rate + alpha * r_inst

    forward = float(np.clip((left_rate + right_rate) * SCALE_FWD, 0.0, 1.0))
    turn = float(np.clip((right_rate - left_rate) * SCALE_TURN, -1.0, 1.0))
    left_amp = float(np.clip(forward + turn, 0.0, 1.0))
    right_amp = float(np.clip(forward - turn, 0.0, 1.0))

    try:
        controller.step(np.array([[left_amp], [right_amp]]))
    except Exception as e:
        if step <= 2:
            print(f"  step error: {e}")
        if step > 5:
            break

    if step % 200 == 0:
        pos = get_fly_pos()
        trajectory.append(pos.copy())
        cam.lookat[:] = pos
        renderer.update_scene(mj_d, camera=cam)
        frames.append(renderer.render().copy())

    if step % 2000 == 0:
        heading = get_heading()
        dist = float(np.linalg.norm(get_fly_pos()[:2] - LIGHT_POS[:2]))
        print(f"  step {step:5d}: pos=({get_fly_pos()[0]:.2f},{get_fly_pos()[1]:.2f}) "
              f"h={heading:+.2f} dist={dist:.2f} "
              f"fwd={forward:.2f} turn={turn:+.2f} L={left_rate:.5f} R={right_rate:.5f}")

renderer.close()

# [5] Video + yörünge
if len(frames) > 1:
    try:
        imageio.mimsave("flywire_light_seek.mp4", frames, fps=20)
        print("  ✅ flywire_light_seek.mp4")
    except Exception:
        imageio.mimsave("flywire_light_seek.gif", frames, fps=20)
        print("  ✅ flywire_light_seek.gif")

if len(trajectory) > 1:
    traj = np.array(trajectory)
    np.savetxt("trajectory.csv", traj, delimiter=",", header="x,y,z", comments="")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(traj[:, 0], traj[:, 1], "b-", lw=1.5, label="Sinek")
        ax.plot(traj[0, 0], traj[0, 1], "go", ms=12, label="Başlangıç")
        ax.plot(traj[-1, 0], traj[-1, 1], "rs", ms=12, label="Bitiş")
        ax.plot(LIGHT_POS[0], LIGHT_POS[1], "y*", ms=30, label="Işık")
        all_x = np.concatenate([traj[:,0], [LIGHT_POS[0]]])
        all_y = np.concatenate([traj[:,1], [LIGHT_POS[1]]])
        margin = 0.5
        ax.set_xlim(all_x.min()-margin, all_x.max()+margin)
        ax.set_ylim(all_y.min()-margin, all_y.max()+margin)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_aspect("equal"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title("Sentetik ışık takibi")
        plt.savefig("trajectory.png", dpi=100, bbox_inches="tight")
        plt.close()
        print("  ✅ trajectory.png")
    except Exception as e:
        print(f"  trajectory plot: {e}")

try:
    controller.close()
except Exception:
    pass
gc.collect()
print("\nBitti.")