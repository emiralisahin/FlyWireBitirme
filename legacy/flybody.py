# flywire_retinotopic_ml.py — v4 (sabit sigma/gain + 360 açı + küçük model)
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
DECODER_PATH = "decoder_retinopic_v4.pkl"
SNAPSHOT_STEPS = 50

# Sabit parametreler (eğitim + closed-loop aynı)
SIGMA_FIXED = np.pi/4
GAIN_FIXED = 5.0

# ============================================================
# [1] FlyWire LIF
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

# ============================================================
# [2] Retinotopi
# ============================================================
print("\n[2] Retinotopi...")
cls = pd.read_csv("data/classification.csv.gz")
cls.columns = [c.strip().lower().replace(" ", "_") for c in cls.columns]
vis = pd.read_csv("data/visual_neuron_types.csv.gz")
coords = pd.read_csv("data/coordinates.csv.gz")

def parse_pos(s):
    return [int(x) for x in s.strip('[]').split()]

coords['xyz'] = coords['position'].apply(parse_pos)
coords['x'] = coords['xyz'].apply(lambda v: v[0])
coords['y'] = coords['xyz'].apply(lambda v: v[1])
coords['z'] = coords['xyz'].apply(lambda v: v[2])

r78 = vis[vis['type'].isin(['R7', 'R8'])].copy()
r78 = r78.merge(coords[['root_id', 'x', 'y', 'z']], on='root_id')
print(f"  R7/R8: {len(r78)}")

left_eye_center = np.array([224232, 289964, 175560])
right_eye_center = np.array([819630, 287316, 134520])

r78['theta_visual'] = 0.0
for side in ['left', 'right']:
    mask = r78['side'] == side
    eye_c = left_eye_center if side == 'left' else right_eye_center
    dx = r78.loc[mask, 'x'] - eye_c[0]
    dy = r78.loc[mask, 'y'] - eye_c[1]
    theta = np.arctan2(dy, -dx) if side == 'left' else np.arctan2(dy, dx)
    r78.loc[mask, 'theta_visual'] = theta

r78_root_to_theta = dict(zip(r78['root_id'], r78['theta_visual']))

inL_roots = cls.iloc[in_left]["root_id"].values
inR_roots = cls.iloc[in_right]["root_id"].values
inL_pairs = [(i, r78_root_to_theta[r]) for i, r in enumerate(inL_roots) if r in r78_root_to_theta]
inR_pairs = [(i, r78_root_to_theta[r]) for i, r in enumerate(inR_roots) if r in r78_root_to_theta]
print(f"  inL: {len(inL_pairs)}, inR: {len(inR_pairs)}")

inL_local = np.array([p[0] for p in inL_pairs], dtype=int)
inL_theta = np.array([p[1] for p in inL_pairs], dtype=np.float32)
inR_local = np.array([p[0] for p in inR_pairs], dtype=int)
inR_theta = np.array([p[1] for p in inR_pairs], dtype=np.float32)

inL_local_t = torch.from_numpy(inL_local).long().to(dev)
inR_local_t = torch.from_numpy(inR_local).long().to(dev)

def make_I_retinotopic(rel_ang, sigma=SIGMA_FIXED, base=2.0, gain=GAIN_FIXED):
    I = torch.zeros(N, device=dev)
    I[inL] = base
    I[inR] = base
    if len(inL_local) > 0:
        diff_L = rel_ang - inL_theta
        diff_L = np.arctan2(np.sin(diff_L), np.cos(diff_L))
        w_L = np.exp(-0.5 * (diff_L / sigma) ** 2).astype(np.float32)
        I[inL[inL_local_t]] = torch.from_numpy(w_L).to(dev) * gain + base
    if len(inR_local) > 0:
        diff_R = rel_ang - inR_theta
        diff_R = np.arctan2(np.sin(diff_R), np.cos(diff_R))
        w_R = np.exp(-0.5 * (diff_R / sigma) ** 2).astype(np.float32)
        I[inR[inR_local_t]] = torch.from_numpy(w_R).to(dev) * gain + base
    return I

# ============================================================
# [3] Decoder eğitimi — sabit sigma/gain + 360 açı + 4 warmup
# ============================================================
if not os.path.exists(DECODER_PATH):
    print("\n[3] Decoder eğitimi (sabit sigma/gain + geniş açı + warmup)...")
    t0 = time.time()

    warmups = [0, 30, 100, 200]
    rel_angs = np.linspace(-np.pi, np.pi, 360)
    total = len(rel_angs) * len(warmups)
    print(f"  Toplam örnek: {total} (sigma={SIGMA_FIXED:.3f}, gain={GAIN_FIXED})")

    X_list, y_list = [], []
    count = 0

    for rel_ang in rel_angs:
        for warmup in warmups:
            I = make_I_retinotopic(rel_ang)
            reset_lif()
            if warmup > 0:
                for _ in range(warmup):
                    lif_step(I)
            rates = torch.zeros(len(out_idx), device=dev)
            for _ in range(SNAPSHOT_STEPS):
                s = lif_step(I)
                rates += s[outT]
            rates = (rates / SNAPSHOT_STEPS).cpu().numpy()
            X_list.append(rates)
            y_list.append(-rel_ang / np.pi)
            count += 1
            if count % 300 == 0:
                print(f"  {count}/{total} ({time.time()-t0:.0f}s)")

    X = np.array(X_list); y = np.array(y_list)
    print(f"  X: {X.shape}, y: {y.shape}")

    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.15, random_state=42)
    scaler = StandardScaler().fit(X_tr)
    X_tr_s = scaler.transform(X_tr)
    X_val_s = scaler.transform(X_val)

    # Küçük model + güçlü L2
    model = MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=5000,
                         random_state=0, early_stopping=True, validation_fraction=0.15,
                         learning_rate_init=0.001, n_iter_no_change=100, alpha=0.05)
    model.fit(X_tr_s, y_tr)
    print(f"  Train R²: {model.score(X_tr_s, y_tr):.4f}")
    print(f"  Val R²:   {model.score(X_val_s, y_val):.4f}")

    # Doğrusallık testi
    print("\n  Doğrusallık testi (sigma=π/4, gain=5.0):")
    for deg in [-90, -45, 0, 45, 90]:
        I = make_I_retinotopic(np.deg2rad(deg))
        reset_lif()
        rates = torch.zeros(len(out_idx), device=dev)
        for _ in range(SNAPSHOT_STEPS):
            s = lif_step(I)
            rates += s[outT]
        rates = (rates / SNAPSHOT_STEPS).cpu().numpy()
        pred = model.predict(scaler.transform(rates.reshape(1, -1)))[0]
        ideal = -deg / 180.0
        print(f"    rel={deg:+3d}° → pred={pred:+.3f} (ideal {ideal:+.3f})")

    with open(DECODER_PATH, 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler, 'steps': SNAPSHOT_STEPS,
                     'sigma': SIGMA_FIXED, 'gain': GAIN_FIXED}, f)
    print(f"  ✅ {DECODER_PATH}")

print("\n[3b] Decoder yükleniyor...")
with open(DECODER_PATH, 'rb') as f:
    d = pickle.load(f)
model, scaler = d['model'], d['scaler']
print(f"  ✅ yüklendi")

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
BASE_FWD = 0.75
STOP_DIST = 1.0

left_amp, right_amp = BASE_FWD, BASE_FWD
stop_step = None
final_dist = None

for step in range(30000):
    if step % 10 == 0:
        fly_pos = get_fly_pos()[:2]
        heading = get_heading()
        light_ang = np.arctan2(LIGHT_POS[1] - fly_pos[1], LIGHT_POS[0] - fly_pos[0])
        rel_ang = (light_ang - heading + np.pi) % (2*np.pi) - np.pi
        dist_now = float(np.linalg.norm(fly_pos - LIGHT_POS[:2]))

        I_ext = make_I_retinotopic(rel_ang)

        reset_lif()
        rates = torch.zeros(len(out_idx), device=dev)
        for _ in range(SNAPSHOT_STEPS):
            s = lif_step(I_ext)
            rates += s[outT]
        rates = (rates / SNAPSHOT_STEPS).cpu().numpy()

        raw_turn = float(model.predict(scaler.transform(rates.reshape(1, -1)))[0])
        turn_ema = (1 - EMA_TURN) * turn_ema + EMA_TURN * raw_turn
        turn_ema = float(np.clip(turn_ema, -TURN_MAX, TURN_MAX))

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

        final_dist = dist_now

        if step % 2000 == 0:
            print(f"  step {step:5d}: pos=({fly_pos[0]:.2f},{fly_pos[1]:.2f}) "
                  f"dist={dist_now:.2f} turn={turn_ema:+.2f} "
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

if stop_step is not None:
    print(f"\n  ★ Durdu: step={stop_step}, dist={final_dist:.3f}")
else:
    print(f"\n  ⚠ DURMADI, son dist={final_dist:.3f}")

renderer.close()

# ============================================================
# [7] Video + yörünge
# ============================================================
if len(frames) > 1:
    try:
        imageio.mimsave("flywire_retinotopic_ml_v4.mp4", frames, fps=20)
        print("  ✅ flywire_retinotopic_ml_v4.mp4")
    except Exception:
        imageio.mimsave("flywire_retinotopic_ml_v4.gif", frames, fps=20)
        print("  ✅ flywire_retinotopic_ml_v4.gif")

if len(trajectory) > 1:
    traj = np.array(trajectory)
    np.savetxt("trajectory_retinotopic_ml_v4.csv", traj, delimiter=",", header="x,y,z", comments="")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(traj[:, 0], traj[:, 1], "b-", lw=1.5, label="Sinek")
        ax.plot(traj[0, 0], traj[0, 1], "go", ms=12, label="Başlangıç")
        ax.plot(traj[-1, 0], traj[-1, 1], "rs", ms=12, label="Bitiş")
        ax.plot(LIGHT_POS[0], LIGHT_POS[1], "y*", ms=30, label="Işık")
        theta = np.linspace(0, 2*np.pi, 100)
        ax.plot(LIGHT_POS[0] + STOP_DIST*np.cos(theta),
                LIGHT_POS[1] + STOP_DIST*np.sin(theta),
                'g--', lw=1, alpha=0.5, label=f'STOP={STOP_DIST}m')
        all_x = np.concatenate([traj[:,0], [LIGHT_POS[0]]])
        all_y = np.concatenate([traj[:,1], [LIGHT_POS[1]]])
        ax.set_xlim(all_x.min()-0.5, all_x.max()+0.5)
        ax.set_ylim(all_y.min()-0.5, all_y.max()+0.5)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
        ax.set_aspect("equal"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title("Retinotopik decoder v4 → ışık takibi")
        plt.savefig("trajectory_retinotopic_ml_v4.png", dpi=100, bbox_inches="tight")
        plt.close()
        print("  ✅ trajectory_retinotopic_ml_v4.png")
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