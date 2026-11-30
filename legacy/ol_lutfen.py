# flywire_natural_walk.py — FlyWire + HybridTurningController + GPU render
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import torch
import scipy.sparse as sp
import pandas as pd
import os
import gc
import mujoco
import imageio.v2 as imageio
from flygym_gymnasium import Fly, preprogrammed
from flygym_gymnasium.examples.locomotion import HybridTurningController

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {dev}")

# ============================================================
# [1] FlyWire LIF
# ============================================================
print("[1] FlyWire LIF...")
W  = sp.load_npz("data/W.npz")
io = np.load("data/io_idx.npz")
in_left  = io["in_left"]
in_right = io["in_right"]
out_idx  = io["out_idx"]
N = W.shape[0]
print(f"  N={N}, in_L={len(in_left)}, in_R={len(in_right)}, out={len(out_idx)}")

WT = torch.sparse_csr_tensor(
    torch.from_numpy(W.T.tocsr().indptr).long(),
    torch.from_numpy(W.T.tocsr().indices).long(),
    torch.from_numpy(W.T.tocsr().data).float(),
    size=W.shape).to(dev)
outT = torch.from_numpy(out_idx).long().to(dev)
inL  = torch.from_numpy(in_left).long().to(dev)
inR  = torch.from_numpy(in_right).long().to(dev)

V_REST, V_RESET, THR = -52.0, -52.0, -45.0
TAU, DT, W_SYN = 20.0, 1.0, 0.05   # FlyWire'da 0.05 çalışmıştı

v_brain = torch.full((N,), V_REST, device=dev)
s_brain = torch.zeros((N,), device=dev)

def lif_step(I_ext):
    global v_brain, s_brain
    v_brain = v_brain + DT/TAU*(V_REST - v_brain) + W_SYN*(WT @ s_brain) + I_ext
    s_brain = (v_brain >= THR).float()
    v_brain = torch.where(s_brain > 0, torch.full_like(v_brain, V_RESET), v_brain)
    return s_brain

# ============================================================
# [2] İnen nöronları sol/sağ gruplara ayır
# ============================================================
print("[2] İnen nöron grupları...")
cls = pd.read_csv("data/classification.csv.gz")
cls.columns = [c.strip().lower().replace(" ", "_") for c in cls.columns]
print(f"  classification sütunları: {list(cls.columns)}")

# out_idx'in root_id'lerini bul (io_idx'de indeks var, root_id classification'daki sırayla aynı mı?)
# FlyWire W matrisi nöronları classification sırasıyla kurulduysa, indeks = satır no
descending = cls[cls["super_class"] == "descending"].reset_index(drop=True)
print(f"  descending nöron sayısı: {len(descending)}")

# side sütunu var mı?
if "side" in descending.columns:
    sides = descending["side"].fillna("unknown")
    print(f"  side dağılımı: {sides.value_counts().to_dict()}")
    left_mask  = (sides == "left").values
    right_mask = (sides == "right").values
else:
    print("  ⚠ side sütunu yok, inen nöronları ikiye bölüyorum")
    left_mask  = np.arange(len(descending)) < len(descending) // 2
    right_mask = ~left_mask

# out_idx içindeki local indeksler (sol/sağ)
out_left  = np.where(left_mask)[0]
out_right = np.where(right_mask)[0]
print(f"  sol inen: {len(out_left)}, sağ inen: {len(out_right)}")

# ============================================================
# [3] Fly + Controller
# ============================================================
print("\n[3] Fly + HybridTurningController...")
gc.collect()

contact_sensors = list(preprogrammed.all_tarsi_links)
for leg in ['LF', 'LM', 'LH', 'RF', 'RM', 'RH']:
    contact_sensors.append(f'{leg}Tibia')
print(f"  Contact sensör: {len(contact_sensors)}")

fly = Fly(name="fly0", contact_sensor_placements=contact_sensors)
controller = HybridTurningController(fly=fly, cameras=[])
print(f"  Controller OK: {type(controller).__name__}")
obs = controller.reset()
print("  reset OK")

# ============================================================
# [4] mj_model / mj_data
# ============================================================
mj_model = mj_data = None
if hasattr(controller, 'physics'):
    ph = controller.physics
    if hasattr(ph, 'model'): mj_model = ph.model.ptr if hasattr(ph.model, 'ptr') else ph.model
    if hasattr(ph, 'data'):  mj_data  = ph.data.ptr  if hasattr(ph.data,  'ptr') else ph.data
if mj_model is None or mj_data is None:
    print("  ❌ mj_model/mj_data bulunamadı")
    exit(1)
print(f"  mj_model OK (nbody={mj_model.nbody})")

# ============================================================
# [5] Kamera — top-down
# ============================================================
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance = 2.5
cam.azimuth = 90
cam.elevation = -90

renderer = mujoco.Renderer(mj_model, height=480, width=640)
os.makedirs("frames", exist_ok=True)

def get_fly_pos():
    for i in range(mj_model.nbody):
        n = mj_model.body(i).name.lower()
        if 'c_thorax' in n or 'thorax' in n:
            return mj_data.xpos[i].copy()
    return mj_data.xpos[0].copy()

print(f"  Başlangıç poz: {get_fly_pos()}")

# ============================================================
# [6] Ana döngü
# ============================================================
print("\n[6] Ana döngü: 20000 adım")
I_ext = torch.zeros(N, device=dev)
I_ext[inL] = 3.0
I_ext[inR] = 1.5
v_brain.fill_(V_REST); s_brain.zero_()

left_rate = 0.0
right_rate = 0.0
alpha = 0.1
frames = []
SCALE_FWD = 20.0
SCALE_TURN = 40.0

for step in range(20000):
    if step % 10 == 0:
        s = lif_step(I_ext)
        l_inst = float(s[outT[out_left]].mean().item())
        r_inst = float(s[outT[out_right]].mean().item())
        left_rate  = (1 - alpha) * left_rate  + alpha * l_inst
        right_rate = (1 - alpha) * right_rate + alpha * r_inst

    forward = float(np.clip((left_rate + right_rate) * SCALE_FWD, 0.0, 1.0))
    turn    = float(np.clip((right_rate - left_rate) * SCALE_TURN, -1.0, 1.0))
    # action[0]=sol bacak genliği, action[1]=sağ bacak genliği
    left_amp  = float(np.clip(forward + turn, 0.0, 1.0))
    right_amp = float(np.clip(forward - turn, 0.0, 1.0))
    action_cmd = np.array([[left_amp], [right_amp]])

    try:
        result = controller.step(action_cmd)
    except Exception as e:
        print(f"  step hatası: {type(e).__name__}: {e}")
        break

    if isinstance(result, tuple):
        if len(result) == 5:
            obs, reward, terminated, truncated, info = result
        elif len(result) == 4:
            obs, reward, done, info = result
            terminated, truncated = done, False
        else:
            terminated = truncated = False
    else:
        terminated = truncated = False

    if terminated or truncated:
        print(f"  Episode bitti step {step}")
        break

    if step % 100 == 0:
        pos = get_fly_pos()
        cam.lookat[:] = pos
        renderer.update_scene(mj_data, camera=cam)
        frames.append(renderer.render().copy())
        if step % 2000 == 0:
            print(f"  step {step:5d}: pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) | "
                  f"fwd={forward:.3f} turn={turn:+.3f} | L={left_rate:.4f} R={right_rate:.4f}")

renderer.close()

# ============================================================
# [7] Video
# ============================================================
if len(frames) > 1:
    try:
        imageio.mimsave("walk_flywire.mp4", frames, fps=20)
        print("  ✅ walk_flywire.mp4")
    except Exception:
        imageio.mimsave("walk_flywire.gif", frames, fps=20)
        print("  ✅ walk_flywire.gif")

# ============================================================
# [8] Temizlik
# ============================================================
try:
    controller.close()
    print("  controller.close() OK")
except Exception:
    pass
gc.collect()
print("\nBitti.")