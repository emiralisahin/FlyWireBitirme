import numpy as np
from flysim.calibration import read_real
from flysim.camera_replay import neuron_azimuth, replay
from flysim.looming_radial import RadialLoomingFrontEnd
i16,t16=neuron_azimuth(["R1-6"]); i78,t78=neuron_azimuth(["R7","R8"]); maps=(i16,t16,i78,t78)
fr,ts,nom=read_real("outputs/camera_real/raw_paper/H.mp4"); L=replay(fr,None,maps,60.0,fps=nom,frontend=RadialLoomingFrontEnd); t=L.t.values; a=L.M_avg.values
area=np.array([(f[:, :230]<0.10).mean() for f in fr]); width=np.array([(f[:, :230]<0.10).any(0).sum() for f in fr]) # paper area / width (head at the right edge excluded)
from scipy.ndimage import uniform_filter1d
s=uniform_filter1d(area,9); g=np.gradient(s)*30   # area growth rate per s
print("H paper dark-area fraction: median %.3f, p5 %.3f, p95 %.3f, max/min(p5..p95) %.2f"%(np.median(area),np.percentile(area,5),np.percentile(area,95),np.percentile(area,95)/max(np.percentile(area,5),1e-3)))
pk=np.argsort(a)[::-1]; top=[j for j in pk if j>15][:1]
for j in top: print("radial H peak at t=%.2fs M_avg %.2e | paper area growth rate at the peak %.3f /s (std of rate %.3f) | area %.3f"%(t[j],a[j],g[max(j-3,0)],g.std(),s[j]))
w=slice(15,None); print("corr(radial M_avg, area growth rate) on H: %.2f ; corr with |rate|: %.2f"%(np.corrcoef(a[w],g[w])[0,1],np.corrcoef(a[w],np.abs(g[w]))[0,1]))
print("fraction of H frames with area growing > 0.05/s: %.2f"%((g>0.05).mean()))
