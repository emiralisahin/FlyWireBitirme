from functools import partial
import numpy as np
from flysim.calibration import read_real, SKIP_S
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming_radial import RadialLoomingFrontEnd
i16,t16=neuron_azimuth(["R1-6"]); i78,t78=neuron_azimuth(["R7","R8"]); maps=(i16,t16,i78,t78)
FE={"plain":RadialLoomingFrontEnd,**{f"{e:.2f}":partial(RadialLoomingFrontEnd,contrast_normalize=True,eps=e) for e in (0.01,0.03,0.05,0.10)}}
print("take: first lens-covered frame (frame mean lum < 0.06) | per front-end: [max signal BEFORE covering / max signal WHILE covered / time of overall max]")
for k in ("B_slow","B_med","B_fast"):
    fr,ts,nm=read_real("outputs/camera_real/raw_paper/%s.mp4"%k); mean=np.array([f.mean() for f in fr]); cov=mean<0.06; j0=int(np.argmax(cov)) if cov.any() else len(fr)
    out=[]
    for fe,F in FE.items():
        a=replay(fr,None,maps,60.0,fps=nm,frontend=F); m=a.M_avg.values; t=a.t.values; sk=int(SKIP_S*30)
        before=m[sk:j0].max(); during=m[j0:].max() if j0<len(m) else float("nan"); out.append(f"{fe}: {before:.1e}/{during:.1e}/t={t[sk:][m[sk:].argmax()]:.2f}s")
    print(f"{k}: covered from t={j0/nm:.2f}s ({cov.sum()} frames) | "+" | ".join(out))
