import numpy as np, cv2, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from flysim.calibration import read_real
from flysim.camera_replay import neuron_azimuth, replay
i16,t16=neuron_azimuth(["R1-6"]); i78,t78=neuron_azimuth(["R7","R8"]); maps=(i16,t16,i78,t78)
R="outputs/camera_real/raw/"; fig,ax=plt.subplots(4,2,figsize=(14,11)); res={}
for r,k in enumerate("MABC"):
    fr,ts,nom=read_real(R+k+".mp4"); L=replay(fr,None,maps,60.0,fps=nom); t=L.t.values
    mean=np.array([f.mean() for f in fr]); mx=np.array([f.max() for f in fr])
    res[k]=(fr,L,mean,mx)
    i=int(L.M_avg.values[15:].argmax())+15
    print(k,"n",len(fr),"M_avg max %.2e at t=%.2fs | median %.2e p95 %.2e | mean-lum range %.3f..%.3f | max-lum range %.2f..%.2f"%(L.M_avg.max(),t[i],L.M_avg.median(),L.M_avg.quantile(.95),mean.min(),mean.max(),mx.min(),mx.max()))
    ax[r,0].semilogy(t,L.M_avg+1e-9); ax[r,0].set_ylabel(k+" M_avg"); ax[r,0].axhline(1.597e-2,color="r",ls="--")
    ax[r,1].plot(t,mean,label="mean lum"); ax[r,1].plot(t,mx,label="max lum"); ax[r,1].legend()
    # top-5 spikes
    a=L.M_avg.values; idx=[j for j in np.argsort(a)[::-1]]; pk=[]
    for j in idx:
        if all(abs(j-p)>20 for p in pk) and j>15: pk.append(j)
        if len(pk)==3: break
    print("   peaks (t, M_avg):",[(round(t[j],2),float("%.2e"%a[j])) for j in pk])
fig.tight_layout(); fig.savefig("outputs/camera_real/real_signals.png",dpi=80)
# frames at peaks for M and B
def tile(k,js): 
    fr,L,_,_=res[k]; return np.hstack([cv2.resize((fr[j]*255).astype(np.uint8),(320,180)) for j in js])
for k in "MB":
    a=res[k][1].M_avg.values; j=int(a[15:].argmax())+15; js=[max(j-20,0),max(j-8,0),j,min(j+10,len(a)-1)]
    cv2.imwrite(f"outputs/camera_real/diag_{k}_peak.png",tile(k,js)); print(k,"peak frames",js)
