import numpy as np, pandas as pd
from flysim.calibration import read_real
from flysim.camera_replay import Pinhole, neuron_azimuth, replay
fr,ts,nom=read_real("outputs/camera_real/raw/A.mp4"); L=pd.read_csv("outputs/camera_real/A_log.csv"); cam=Pinhole(fr[0].shape[1],fr[0].shape[0],60.0)
cen=[]
for f in fr:
    m=f>=0.98; band=m[np.abs(cam.el)<np.deg2rad(20)].any(0)
    cen.append(np.degrees(cam.az[band]).mean() if band.any() else np.nan)
cen=np.array(cen); ok=~np.isnan(cen)&(L.t.values>1.5); exp=-np.sin(np.deg2rad(cen[ok])); tr=L.turn_raw.values[ok]
print("A: light centroid az range %.0f..%.0f deg; corr(turn,-sin az) %.2f; sign-correct (|az|>5deg) %.2f"%(np.nanmin(cen),np.nanmax(cen),np.corrcoef(exp,tr)[0,1],(np.sign(tr[np.abs(cen[ok])>5])==np.sign(exp[np.abs(cen[ok])>5])).mean()))
for a,b in ((1.5,3),(3,5),(5,7),(7,8)):
    m=(L.t>=a)&(L.t<b)&~np.isnan(cen); print(f"  t {a}-{b}s: light az {np.nanmean(cen[m]):+.0f} deg, mean turn {L.turn_raw[m].mean():+.2f}")
i16,t16=neuron_azimuth(["R1-6"]); i78,t78=neuron_azimuth(["R7","R8"])
fr,ts,nom=read_real("outputs/camera_real/raw/M.mp4"); M=replay(fr,None,(i16,t16,i78,t78),60.0,fps=nom).M_avg.values[15:]
Bm=pd.read_csv("outputs/camera_real/B_log.csv").M_avg.max()
print("M: max %.2e p99 %.2e  | B peak %.2e | 1.3*max %.2e 1.3*p99 %.2e"%(M.max(),np.percentile(M,99),Bm,1.3*M.max(),1.3*np.percentile(M,99)))
