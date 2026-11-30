"""Entry point.  python run.py --mode vision|geometric [--light X Y] [--steps N] [--no-record]"""
import argparse
from dataclasses import replace

from flysim.config import Config


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["geometric", "vision"], default="vision")
    ap.add_argument("--light", nargs=2, type=float, metavar=("X", "Y"))
    ap.add_argument("--steps", type=int)
    ap.add_argument("--tag")
    ap.add_argument("--no-record", action="store_true")
    a = ap.parse_args()

    cfg = Config()
    sim = cfg.sim
    if a.light:
        sim = replace(sim, light_pos=(a.light[0], a.light[1], sim.light_pos[2]))
    if a.steps:
        sim = replace(sim, n_steps=a.steps)
    cfg = replace(cfg, sim=sim)

    from flysim.sim import run
    run(a.mode, cfg, tag=a.tag, record=not a.no_record)


if __name__ == "__main__":
    main()
