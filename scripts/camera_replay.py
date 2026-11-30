"""Thin wrapper: the implementation lives in flysim/camera_replay.py.   python scripts/camera_replay.py --synth"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from flysim.camera_replay import main

if __name__ == "__main__":
    main()
