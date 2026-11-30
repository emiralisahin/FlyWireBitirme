import numpy as np
from flysim.calibration import *
from flysim.camera_replay import neuron_azimuth, replay, synth_clip
i16,t16=neuron_azimuth(["R1-6"]); i78,t78=neuron_azimuth(["R7","R8"]); maps=(i16,t16,i78,t78)
th_static=9.54e-5
# one continuous stream: 24 s moving-light (other seed) then clip A (seed 21) then B, then static
stream = motion_baseline_clip(24.0,202)+synth_clip("A",8.0,21)+synth_clip("B",8.0,31)
s=replay(stream,None,maps)
for skip in (False,True):
    fz,th=run_trigger(s.t.values,s.M_avg.values,th_static,AdaptiveThreshold(th_static,skip_frozen=skip))
    for name,(a,b) in {"warmup 0-10s":(0,10),"moving 10-24s":(10,24),"clip A 24-32s":(24,32),"clip B 32-40s":(32,40)}.items():
        m=(s.t>=a)&(s.t<b); print(skip,name,"episodes",episodes(s.t.values[m],fz[m]),"theta %.2e..%.2e"%(th[m].min(),th[m].max()))
