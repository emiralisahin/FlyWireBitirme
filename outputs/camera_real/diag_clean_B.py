import numpy as np, cv2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from flysim.calibration import read_real
from flysim.camera_replay import neuron_azimuth, replay
i16,t16=neuron_azimuth(["R1-6"]); i78,t78=neuron_azimuth(["R7","R8"]); maps=(i16,t16,i78,t78)
R="outputs/camera_real/raw/"; names=["B_slow","B_med","B_fast","H"]; fig,ax=plt.subplots(len(names),2,figsize=(13,10)); rows=[]
for r,k in enumerate(names):
    fr,ts,nom=read_real(R+k+".mp4"); L=replay(fr,None,maps,60.0,fps=nom); t=L.t.values; a=L.M_avg.values
    mean=np.array([f.mean() for f in fr]); dark=np.array([(f<0.5*np.median(fr[0])).mean() for f in fr])
    # hand size proxy: fraction of pixels differing from first frames by > 0.08
    ref=np.median(np.array(fr[:20]),0); chg=np.array([(np.abs(f-ref)>0.08).mean() for f in fr])
    j=int(a[15:].argmax())+15
    print(f"{k}: n={len(fr)} dur={t[-1]:.1f}s | M_avg max {a[15:].max():.2e} at t={t[j]:.2f}s | mean lum {mean[:20].mean():.3f}->{mean[-10:].mean():.3f} (min {mean.min():.3f}, max {mean.max():.3f}) | frame-changed fraction start {chg[:20].mean():.2f} end {chg[-10:].mean():.2f} | max pixel {max(f.max() for f in fr):.2f}")
    ax[r,0].semilogy(t,a+1e-9); ax[r,0].set_ylabel(k); ax[r,0].axhline(5.16e-3,color="g",ls="--"); ax[r,0].axhline(9.05e-3,color="orange",ls="--"); ax[r,0].axhline(1.6e-2,color="r",ls="--")
    ax[r,1].plot(t,mean,label="mean lum"); ax[r,1].plot(t,chg,label="changed frac"); ax[r,1].legend()
    if k!="H":
        js=[0,len(fr)//3,2*len(fr)//3,len(fr)-1]; cv2.imwrite(f"outputs/camera_real/diag_{k}_frames.png",np.hstack([cv2.resize((fr[i]*255).astype(np.uint8),(320,180)) for i in js]))
fig.tight_layout(); fig.savefig("outputs/camera_real/clean_B_signals.png",dpi=75)
