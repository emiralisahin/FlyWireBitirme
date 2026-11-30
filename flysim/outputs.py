"""Video, trajectory CSV/PNG."""
import numpy as np
import imageio.v2 as imageio


def save_video(frames, path_stem, fps=20):
    if len(frames) < 2:
        return None
    try:
        p = f"{path_stem}.mp4"
        imageio.mimsave(p, frames, fps=fps)
    except Exception:
        p = f"{path_stem}.gif"
        imageio.mimsave(p, frames, fps=fps)
    return p


def save_trajectory(traj, light_pos, stop_dist, path_stem, title=""):
    traj = np.asarray(traj)
    np.savetxt(f"{path_stem}.csv", traj, delimiter=",", header="x,y,z", comments="")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.plot(traj[:, 0], traj[:, 1], "b-", lw=1.5, label="Fly")
    ax.plot(*traj[0, :2], "go", ms=12, label="Start")
    ax.plot(*traj[-1, :2], "rs", ms=12, label="End")
    ax.plot(light_pos[0], light_pos[1], "y*", ms=30, label="Light")
    th = np.linspace(0, 2 * np.pi, 100)
    ax.plot(light_pos[0] + stop_dist * np.cos(th), light_pos[1] + stop_dist * np.sin(th),
            "g--", lw=1, alpha=0.5, label=f"stop={stop_dist}")
    ax.set_aspect("equal"); ax.grid(alpha=0.3); ax.legend(); ax.set_title(title)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.savefig(f"{path_stem}.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
