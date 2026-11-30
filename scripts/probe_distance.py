"""Lit-ommatidia count (both eyes) vs true distance, at several bearings."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import flysim
from flysim.config import Config
from flysim.vision import Eyes, LEFT_EYE_CAM, RIGHT_EYE_CAM
from flysim.world import World
cfg = Config()
w = World(cfg.sim.light_pos, cfg.sim.light_radius, enable_vision=True)
e = Eyes(w, cfg)
o, h = w.fly_pos(), w.heading()
print("dist  " + "".join(f"{b:>7d}" for b in (-60,-30,-10,0,10,30,60)))
for d in (0.7,0.9,1.2,1.6,2,2.5,3,4,5,6,8):
    row=[]
    for b in (-60,-30,-10,0,10,30,60):
        a=h+np.deg2rad(b); w.set_light([o[0]+d*np.cos(a),o[1]+d*np.sin(a),0.8])
        obs=e.observe(); row.append(sum(n for n,_ in obs.values()))
    print(f"{d:4.1f}  "+"".join(f"{n:7d}" for n in row))
print("\nyellow PIXEL area (both eyes) vs dist")
def area():
    t=0
    for n in e.cams:
        r=e.renderers[n]; r.update_scene(w.mj_d,camera=e.cams[n]); im=r.render().astype(int)
        y=np.minimum(im[:,:,0],im[:,:,1])-im[:,:,2]-1.5*np.abs(im[:,:,0]-im[:,:,1]); t+=int((y>60).sum())
    return t
print("dist  " + "".join(f"{b:>8d}" for b in (-30,-10,0,10,30)))
for d in (0.7,0.8,0.9,1.0,1.2,1.6,2,3,4,6):
    row=[]
    for b in (-30,-10,0,10,30):
        a=h+np.deg2rad(b); w.set_light([o[0]+d*np.cos(a),o[1]+d*np.sin(a),0.8]); row.append(area())
    print(f"{d:4.1f}  "+"".join(f"{n:8d}" for n in row))
