# flywire_snapshot_decoder.py — v3 (mesafe-duyarlı hız + güçlendirilmiş turn)
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import torch
import scipy.sparse as sp
import pandas as pd
import os, gc, pickle, time
import mujoco
import imageio.v2 as imageio
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from flygym_gymnasium import Fly, preprogrammed
from flygym_gymnasium.arena import FlatTerrain
from flygym_gymnasium.examples.locomotion import HybridTurningController

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {dev}")

LIGHT_POS = np.array([5.0, 4.0, 0.8])
DECODER_PATH = "decoder_snapshot.pkl"
SNAPSHOT_STEPS = 50

# ============================================================
# [1] LIF
# ============================================================
print("[1] FlyWire LIF...")
W = sp.load_npz("data/W.npz")
io = np.load("data/io_idx.npz")
in_left, in_right, out_idx = io["in_left"], io["in_right"], io["out_idx"]
N = W.shape[0]
print(f"  N={N}, in_L={len(in_left)}, in_R={len(in_right)}, out={len(out_idx)}")

WT = torch.sparse_csr_tensor(
    torch.from_numpy(W.T.tocsr().indptr).long(),
    torch.from_numpy(W.T.tocsr().indices).long(),
    torch.from_numpy(W.T.tocsr().data).float(),
    size=W.shape).to(dev)
outT = torch.from_numpy(out_idx).long().to(dev)
inL = torch.from_numpy(in_left).long().to(dev)
inR = torch.from_numpy(in_right).long().to(dev)

V_REST, V_RESET, THR = -52.0, -52.0, -45.0
TAU, DT, W_SYN = 20.0, 1.0, 0.10

v_brain = torch.full((N,), V_REST, device=dev)
s_brain = torch.zeros((N,), device=dev)

def lif_step(I_ext):
    global v_brain, s_brain
    v_brain = v_brain + DT/TAU*(V_REST - v_brain) + W_SYN*(WT @ s_brain) + I_ext
    s_brain = (v_brain >= THR).float()
    v_brain = torch.where(s_brain > 0, torch.full_like(v_brain, V_RESET), v_brain)
    return s_brain

def reset_lif():
    v_brain.fill_(V_REST); s_brain.zero_()

def snapshot_pattern(I_ext, n_steps=SNAPSHOT_STEPS):
    reset_lif()
    rates = torch.zeros(len(out_idx), device=dev)
    for _ in range(n_steps):
        s = lif_step(I_ext)
        rates += s[outT]
    return (rates / n_steps).cpu().numpy()

def make_I(rel_ang):
    I = torch.zeros(N, device=dev)
    I[inL] = 2.0 + max(0.0, rel_ang) * 5.0
    I[inR] = 2.0 + max(0.0, -rel_ang) * 5.0
    return I

# ============================================================
# [2] Lateralization
# ============================================================
print("\n[2] Lateralization...")
cls = pd.read_csv("data/classification.csv.gz")
cls.columns = [c.strip().lower().replace(" ", "_") for c in cls.columns]
out_sides = cls.iloc[out_idx]["side"].values
out_left  = np.where(out_sides == "left")[0]
out_right = np.where(out_sides == "right")[0]
print(f"  sol={len(out_left)}, sağ={len(out_right)}")

# ============================================================
# [3] Decoder eğitimi
# ============================================================
if not os.path.exists(DECODER_PATH):
    print("\n[3] Snapshot decoder eğitimi...")
    t0 = time.time()
    rel_angs = np.linspace(-np.pi, np.pi, 145)
    X_list, y_list = [], []
    for i, rel_ang in enumerate(rel_angs):
        I = make_I(rel_ang)
        rates = snapshot_pattern(I)
        X_list.append(rates)
        y_list.append(-rel_ang / np.pi)
        if (i+1) % 30 == 0:
            print(f"  {i+1}/{len(rel_angs)} ({time.time()-t0:.0f}s)")

    X = np.array(X_list); y = np.array(y_list)
    print(f"  X: {X.shape}, y: {y.shape}")

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, random_state=42)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_val_s = scaler.transform(X_val)

    model = MLPRegressor(hidden_layer_sizes=(256, 128, 64), max_iter=5000,
                         random_state=0, early_stopping=True, validation_fraction=0.1,
                         learning_rate_init=0.0005, n_iter_no_change=50, alpha=0.0001)
    model.fit(X_tr_s, y_tr)
    print(f"  Train R²: {model.score(X_tr_s, y_tr):.4f}")
    print(f"  Val R²:   {model.score(X_val_s, y_val):.4f}")

    with open(DECODER_PATH, 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler, 'steps': SNAPSHOT_STEPS}, f)
    print(f"  ✅ {DECODER_PATH}")

print("\n[3b] Yükleniyor...")
with open(DECODER_PATH, 'rb') as f:
    d = pickle.load(f)
model, scaler = d['model'], d['scaler']

# ============================================================
# [4] Fly + Controller
# ============================================================
print("\n[4] Fly + Controller...")
class ArenaWithLight(FlatTerrain):
    def __init__(self, light_pos):
        super().__init__()
        body = self.root_element.worldbody.add('body', name='light_target', pos=light_pos.tolist())
        body.add('geom', name='light_geom', type='sphere', size=[0.4],
                 rgba=[1.0, 1.0, 0.2, 1.0], contype=0, conaffinity=0, mass=0)

contact = list(preprogrammed.all_tarsi_links)
for leg in ['LF', 'LM', 'LH', 'RF', 'RM', 'RH']:
    contact.append(f'{leg}Tibia')

fly = Fly(name="fly0", contact_sensor_placements=contact)
arena = ArenaWithLight(LIGHT_POS)
controller = HybridTurningController(fly=fly, cameras=[], arena=arena)
controller.reset()
print("  OK")

ph = controller.physics
mj_m = ph.model.ptr if hasattr(ph.model, 'ptr') else ph.model
mj_d = ph.data.ptr if hasattr(ph.data, 'ptr') else ph.data

# ============================================================
# [5] Kamera
# ============================================================
renderer = mujoco.Renderer(mj_m, height=480, width=640)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.distance = 3.5
cam.azimuth = 90
cam.elevation = -90

os.makedirs("frames", exist_ok=True)
frames, trajectory = [], []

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

# ============================================================
# [6] Kapalı döngü
# ============================================================
print("\n[6] Kapalı döngü (30000 adım)...")
turn_ema = 0.0
EMA_TURN = 0.3
TURN_MAX = 0.6
BASE_FWD = 0.75        # ★ 0.55 → 0.75
AMP_MIN = 0.0
STOP_DIST = 1.0        # ★ 0.8 → 1.0
SLOW_START = 6.0       # artık kullanılmıyor

left_amp, right_amp = BASE_FWD, BASE_FWD
snapshot_count = 0
final_dist = None
stop_step = None

for step in range(30000):
    if step % 10 == 0:
        fly_pos = get_fly_pos()[:2]
        heading = get_heading()
        light_ang = np.arctan2(LIGHT_POS[1] - fly_pos[1], LIGHT_POS[0] - fly_pos[0])
        rel_ang = (light_ang - heading + np.pi) % (2*np.pi) - np.pi
        dist_now = float(np.linalg.norm(fly_pos - LIGHT_POS[:2]))

        I = make_I(rel_ang)
        rates = snapshot_pattern(I)
        raw_turn = float(model.predict(scaler.transform(rates.reshape(1, -1)))[0])

        turn_ema = (1 - EMA_TURN) * turn_ema + EMA_TURN * raw_turn
        turn_ema = float(np.clip(turn_ema, -TURN_MAX, TURN_MAX))

        # ★ YENİ: hız = mesafe * 0.15, turn 1.5×
        if dist_now < STOP_DIST:
            left_amp, right_amp = 0.0, 0.0
            if stop_step is None:
                stop_step = step
                print(f"  ★ DURDU: step={step}, dist={dist_now:.3f}")
        else:
            speed = min(BASE_FWD, dist_now * 0.15)
            turn_use = turn_ema * 1.5
            left_amp  = float(np.clip(speed + turn_use, 0.0, 1.0))
            right_amp = float(np.clip(speed - turn_use, 0.0, 1.0))

        snapshot_count += 1
        final_dist = dist_now

        if step % 2000 == 0:
            print(f"  step {step:5d}: pos=({fly_pos[0]:.2f},{fly_pos[1]:.2f}) "
                  f"dist={dist_now:.2f} rel={np.rad2deg(rel_ang):+.0f}° "
                  f"raw={raw_turn:+.2f} ema={turn_ema:+.2f} "
                  f"L={left_amp:.2f} R={right_amp:.2f}")

    try:
        controller.step(np.array([[left_amp], [right_amp]]))
    except Exception as e:
        if step <= 5: print(f"  error: {e}")
        if step > 10: break

    if step % 200 == 0:
        pos = get_fly_pos()
        trajectory.append(pos.copy())
        cam.lookat[:] = pos
        renderer.update_scene(mj_d, camera=cam)
        frames.append(renderer.render().copy())

print(f"\n  Toplam snapshot: {snapshot_count}")
if stop_step is not None:
    print(f"  ★ Durma adımı: {stop_step} ({stop_step*0.0001:.2f}s sim)")
    print(f"  ★ Durma mesafesi: {final_dist:.3f} m")
else:
    print(f"  ⚠ DURMADI, son dist={final_dist:.3f} m")
renderer.close()

# ============================================================
# [7] Video + yörünge
# ============================================================
if len(frames) > 1:
    try:
        imageio.mimsave("flywire_snapshot_walk.mp4", frames, fps=20)
        print("  ✅ flywire_snapshot_walk.mp4")
    except Exception:
        imageio.mimsave("flywire_snapshot_walk.gif", frames, fps=20)
        print("  ✅ flywire_snapshot_walk.gif")

if len(trajectory) > 1:
    traj = np.array(trajectory)
    np.savetxt("trajectory_snapshot.csv", traj, delimiter=",", header="x,y,z", comments="")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(traj[:, 0], traj[:, 1], "b-", lw=1.5, label="Sinek")
        ax.plot(traj[0, 0], traj[0, 1], "go", ms=12, label="Başlangıç")
        ax.plot(traj[-1, 0], traj[-1, 1], "rs", ms=12, label="Bitiş")
        ax.plot(LIGHT_POS[0], LIGHT_POS[1], "y*", ms=30, label="Işık")
        # STOP_DIST çemberi
        theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(LIGHT_POS[0] + STOP_DIST*np.cos(theta),
                LIGHT_POS[1] + STOP_DIST*np.sin(theta),
                'g--', lw=1, alpha=0.5, label=f'STOP_DIST={STOP_DIST}m')
        all_x = np.concatenate([traj[:,0], [LIGHT_POS[0]]])
        all_y = np.concatenate([traj[:,1], [LIGHT_POS[1]]])
        ax.set_xlim(all_x.min()-0.5, all_x.max()+0.5)
        ax.set_ylim(all_y.min()-0.5, all_y.max()+0.5)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_aspect("equal"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title("FlyWire snapshot + ML decoder → ışık takibi")
        plt.savefig("trajectory_snapshot.png", dpi=100, bbox_inches="tight")
        plt.close()
        print("  ✅ trajectory_snapshot.png")
    except Exception as e:
        print(f"  plot: {e}")

    dist_start = np.linalg.norm(traj[0, :2] - LIGHT_POS[:2])
    dist_end = np.linalg.norm(traj[-1, :2] - LIGHT_POS[:2])
    print(f"\n  Başlangıç: {dist_start:.2f} m")
    print(f"  Bitiş:     {dist_end:.2f} m")
    print(f"  Yaklaşma:  {(1 - dist_end/dist_start)*100:.1f}%")

try:
    controller.close()
except Exception:
    pass
gc.collect()
print("\nBitti.")