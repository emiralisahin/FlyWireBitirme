# flywire_real_retina.py — v2 (küçük ışık + adaptive speed)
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
from flygym_gymnasium.vision import Retina

dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Cihaz: {dev}")

LIGHT_POS = np.array([4.0, 3.0, 0.8])   # ★ yakın
FAR_POS = np.array([1000.0, 1000.0, 1000.0])
SNAPSHOT_STEPS = 50

# Sabitler
SIGNAL_THRESHOLD = 5.0
SIGNAL_SCALE = 0.02
BASE_I = 2.0
EMA_TURN = 0.15          # ★ 0.3 → 0.15
TURN_MAX = 0.6
TURN_SCALE = 80.0        # ★ 200 → 80
BASE_FWD = 0.75
STOP_DIST = 0.7          # ★ 1.0 → 0.7
SIG_NEAR_THRESHOLD = 40.0  # ★ adaptif hız eşiği

# ============================================================
# [1] FlyWire LIF
# ============================================================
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
# [2] Lateralization
# ============================================================
print("\n[2] Lateralization...")
cls = pd.read_csv("data/classification.csv.gz")
cls.columns = [c.strip().lower().replace(" ", "_") for c in cls.columns]
out_sides = cls.iloc[out_idx]["side"].values
out_left = np.where(out_sides == "left")[0]
out_right = np.where(out_sides == "right")[0]
print(f"  İnen sol={len(out_left)}, sağ={len(out_right)}")

# ============================================================
# [3] Retina
# ============================================================
print("\n[3] Retina + masks...")
retina = Retina()
n_ommatidia = int(retina.ommatidia_id_map.max())
ommatidia_masks = [retina.ommatidia_id_map == i for i in range(1, n_ommatidia + 1)]
print(f"  {n_ommatidia} ommatidia")

def extract_intensities(raw):
    source = raw[:, :, 0].astype(np.float32)
    out = np.zeros(n_ommatidia, dtype=np.float32)
    for i, m in enumerate(ommatidia_masks):
        if m.sum() > 0:
            out[i] = source[m].max()
    return out

# ============================================================
# [4] Arena — KÜÇÜK IŞIK
# ============================================================
class ArenaWithLight(FlatTerrain):
    def __init__(self, light_pos):
        super().__init__()
        body = self.root_element.worldbody.add('body', name='light_target', pos=list(light_pos))
        body.add('geom', name='light_geom', type='sphere', size=[0.6],   # ★ 2.0 → 0.6
                 rgba=[1.0, 1.0, 0.2, 1.0], contype=0, conaffinity=0, mass=0)
        body.add('light', name='light_source', pos=[0, 0, 0],
                 directional=False, diffuse=[1, 1, 1],
                 specular=[1, 1, 1], castshadow=False, cutoff=180)

contact = list(preprogrammed.all_tarsi_links)
for leg in ['LF', 'LM', 'LH', 'RF', 'RM', 'RH']:
    contact.append(f'{leg}Tibia')

# ============================================================
# [5] Kalibrasyon (baseline)
# ============================================================
print("\n[5] Kalibrasyon...")
fly_cal = Fly(name="fly0", enable_vision=True, render_raw_vision=True,
              contact_sensor_placements=contact)
arena_cal = ArenaWithLight(FAR_POS)
ctrl_cal = HybridTurningController(fly=fly_cal, cameras=[], arena=arena_cal)
ctrl_cal.reset()

ph_cal = ctrl_cal.physics
mj_m_cal = ph_cal.model.ptr if hasattr(ph_cal.model, 'ptr') else ph_cal.model
mj_d_cal = ph_cal.data.ptr if hasattr(ph_cal.data, 'ptr') else ph_cal.data

baselines = {}
for cid in range(mj_m_cal.ncam):
    cname = mj_m_cal.camera(cid).name
    if "eye" not in cname.lower():
        continue
    r = mujoco.Renderer(mj_m_cal, height=retina.nrows, width=retina.ncols)
    r.update_scene(mj_d_cal, camera=cid)
    baselines[cname] = extract_intensities(r.render())
    r.close()
    print(f"  {cname}: baseline mean={baselines[cname].mean():.1f}")

ctrl_cal.close()
gc.collect()

# ============================================================
# [6] Ana faz
# ============================================================
print("\n[6] Ana faz...")
fly = Fly(name="fly0", enable_vision=True, render_raw_vision=True,
          contact_sensor_placements=contact)
arena = ArenaWithLight(LIGHT_POS)
controller = HybridTurningController(fly=fly, cameras=[], arena=arena)
controller.reset()

ph = controller.physics
mj_m = ph.model.ptr if hasattr(ph.model, 'ptr') else ph.model
mj_d = ph.data.ptr if hasattr(ph.data, 'ptr') else ph.data

eye_cam_info = []
for cid in range(mj_m.ncam):
    cname = mj_m.camera(cid).name
    if "eye" not in cname.lower():
        continue
    is_right_eye = "LEye" in cname
    eye_cam_info.append((cid, cname, is_right_eye))
    print(f"  {cname} → {'right' if is_right_eye else 'left'} eye")

eye_renderers = {cid: mujoco.Renderer(mj_m, height=retina.nrows, width=retina.ncols)
                 for cid, _, _ in eye_cam_info}

viz_renderer = mujoco.Renderer(mj_m, height=480, width=640)
viz_cam = mujoco.MjvCamera()
viz_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
viz_cam.distance = 3.5
viz_cam.azimuth = 90
viz_cam.elevation = -90

os.makedirs("frames", exist_ok=True)
frames, trajectory = [], []

def get_fly_pos():
    for i in range(mj_m.nbody):
        n = mj_m.body(i).name.lower()
        if 'c_thorax' in n or 'thorax' in n:
            return mj_d.xpos[i].copy()
    return mj_d.xpos[0].copy()

# ============================================================
# [7] Kapalı döngü
# ============================================================
print("\n[7] Kapalı döngü (30000 adım)...")
turn_ema = 0.0
left_amp, right_amp = BASE_FWD, BASE_FWD
stop_step = None
final_dist = None

for step in range(30000):
    if step % 50 == 0:
        fly_pos = get_fly_pos()[:2]
        dist_now = float(np.linalg.norm(fly_pos - LIGHT_POS[:2]))

        # Eye render + sinyal
        sig_by_cam = {}
        for cid, cname, _ in eye_cam_info:
            eye_renderers[cid].update_scene(mj_d, camera=cid)
            raw = eye_renderers[cid].render()
            intensity = extract_intensities(raw)
            diff = np.clip(intensity - baselines[cname], 0, None)
            sig_by_cam[cname] = float(diff[diff > SIGNAL_THRESHOLD].sum())

        sig_right_eye = sig_by_cam.get("fly0/LEye_cam", 0.0)
        sig_left_eye = sig_by_cam.get("fly0/REye_cam", 0.0)
        sig_total = sig_left_eye + sig_right_eye

        # I_ext
        I_ext = torch.zeros(N, device=dev)
        I_ext[inL] = BASE_I + min(sig_left_eye * SIGNAL_SCALE, 6.0)
        I_ext[inR] = BASE_I + min(sig_right_eye * SIGNAL_SCALE, 6.0)

        # LIF snapshot
        reset_lif()
        rates = torch.zeros(len(out_idx), device=dev)
        for _ in range(SNAPSHOT_STEPS):
            s = lif_step(I_ext)
            rates += s[outT]
        rates = rates / SNAPSHOT_STEPS

        l_rate = float(rates[out_left].mean()) if len(out_left) else 0.0
        r_rate = float(rates[out_right].mean()) if len(out_right) else 0.0

        # ★ Daha az hassas turn
        raw_turn = float(np.clip((r_rate - l_rate) * TURN_SCALE, -1.0, 1.0))
        turn_ema = (1 - EMA_TURN) * turn_ema + EMA_TURN * raw_turn
        turn_ema = float(np.clip(turn_ema, -TURN_MAX, TURN_MAX))

        # ★ Adaptive hız — yakınsa yavaşla
        if sig_total > SIG_NEAR_THRESHOLD:
            speed_scale = 0.4
        elif sig_total > SIG_NEAR_THRESHOLD * 0.5:
            speed_scale = 0.7
        else:
            speed_scale = 1.0

        if dist_now < STOP_DIST:
            left_amp, right_amp = 0.0, 0.0
            if stop_step is None:
                stop_step = step
                print(f"  ★ DURDU: step={step}, dist={dist_now:.3f}")
        else:
            speed = min(BASE_FWD, dist_now * 0.15) * speed_scale
            turn_use = turn_ema * 1.5
            left_amp = float(np.clip(speed + turn_use, 0.0, 1.0))
            right_amp = float(np.clip(speed - turn_use, 0.0, 1.0))

        final_dist = dist_now

        if step % 2000 == 0:
            print(f"  step {step:5d}: pos=({fly_pos[0]:.2f},{fly_pos[1]:.2f}) "
                  f"dist={dist_now:.2f} sigL={sig_left_eye:.0f} "
                  f"sigR={sig_right_eye:.0f} spd_scale={speed_scale:.1f} "
                  f"turn={turn_ema:+.2f}")

    try:
        controller.step(np.array([[left_amp], [right_amp]]))
    except Exception as e:
        if step <= 5: print(f"  error: {e}")
        if step > 10: break

    if step % 200 == 0:
        pos = get_fly_pos()
        trajectory.append(pos.copy())
        viz_cam.lookat[:] = pos
        viz_renderer.update_scene(mj_d, camera=viz_cam)
        frames.append(viz_renderer.render().copy())

if stop_step is not None:
    print(f"\n  ★ Durdu: step={stop_step}, dist={final_dist:.3f}")
else:
    print(f"\n  ⚠ DURMADI, son dist={final_dist:.3f}")

viz_renderer.close()
for r in eye_renderers.values():
    r.close()

# ============================================================
# [8] Video + yörünge
# ============================================================
if len(frames) > 1:
    try:
        imageio.mimsave("flywire_real_retina_v2.mp4", frames, fps=20)
        print("  ✅ flywire_real_retina_v2.mp4")
    except Exception:
        imageio.mimsave("flywire_real_retina_v2.gif", frames, fps=20)
        print("  ✅ flywire_real_retina_v2.gif")

if len(trajectory) > 1:
    traj = np.array(trajectory)
    np.savetxt("trajectory_real_retina_v2.csv", traj, delimiter=",", header="x,y,z", comments="")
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
        ax.set_title("FlyWire gerçek retina v2 → ışık takibi")
        plt.savefig("trajectory_real_retina_v2.png", dpi=100, bbox_inches="tight")
        plt.close()
        print("  ✅ trajectory_real_retina_v2.png")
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