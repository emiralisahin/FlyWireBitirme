import numpy as np
from flysim.calibration import read_real
from flysim.camera_replay import Pinhole, edge_drive, synth_clip
def stats(fr,name):
    cam=Pinhole(fr[0].shape[1],fr[0].shape[0],60.0); E=np.array([edge_drive(cam.columns(f)) for f in fr]); ok=~np.all(E==0,0)
    print(f"{name:18s} peak edge drive {E.max():.3f} | p99 {np.percentile(E[:,ok],99):.3f} | columns with signal {ok.sum()}/72 (FOV covers ~{ok.sum()*5} deg)")
R="outputs/camera_real/raw/"
for k in ("B_slow","B_med","B_fast","H","A"): stats(read_real(R+k+".mp4")[0],k)
stats(synth_clip("B",8.0,31),"synthetic B")
