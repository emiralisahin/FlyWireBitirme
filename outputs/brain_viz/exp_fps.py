"""Timing: one connectome snapshot (230 LIF steps) and the live visualizer loop (advance + animated artists + blit, headless Agg emulation of what FuncAnimation(blit=True) does).
Run: PYTHONPATH=. python outputs/brain_viz/exp_fps.py"""
import sys, time
from types import SimpleNamespace
import matplotlib; matplotlib.use("Agg")
import numpy as np, torch
sys.path.insert(0, "scripts")
import brain_viz as bv
p = bv.Pipeline(SimpleNamespace(frontend="radial", trigger="hybrid_b", tau_ms=120.0, hfov=120.0, photo_every=3)); br = p.brain
I = torch.zeros(br.N, device=br.dev); I[br.inL] = 2.0; I[br.inR] = 2.0; br.snapshot(I, warmup=30); ts = []
for _ in range(20):
    t0 = time.perf_counter(); br.snapshot(I, warmup=30); torch.cuda.synchronize() if br.dev == "cuda" else None; ts.append(time.perf_counter() - t0)
print(f"brain snapshot (30 warm-up + 200 steps) on {br.dev}: mean {np.mean(ts) * 1000:.0f} ms, p95 {np.percentile(ts, 95) * 1000:.0f} ms")
v = bv.Viz(p, "L"); v.advance(); v.draw(); v.enable_blit(); fig = v.fig; fig.canvas.draw(); bg = fig.canvas.copy_from_bbox(fig.bbox); ts = []
for _ in range(90):
    t0 = time.perf_counter(); v.advance(); v.draw(); fig.canvas.restore_region(bg)
    for x in v.animated: x.axes.draw_artist(x)
    fig.canvas.blit(fig.bbox); ts.append(time.perf_counter() - t0)
ts = np.array(ts); print(f"visualizer loop (blit, headless): mean {ts.mean() * 1000:.0f} ms per frame, p95 {np.percentile(ts, 95) * 1000:.0f} ms -> {1 / ts.mean():.0f} fps")
