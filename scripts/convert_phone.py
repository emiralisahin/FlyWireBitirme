"""Convert iPhone .MOV clips (HEVC 10-bit HLG HDR, rotation flag) to analysis mp4s: stored orientation, HLG tone-mapped to BT.709, 30 fps, 640x360, no audio.

    python scripts/convert_phone.py [--src outputs/camera_real/raw_paper_phone/orig] [--dst outputs/camera_real/raw_paper_phone] [--force]

Skips clips whose mp4 already exists (unless --force). After each conversion it checks the output: 640x360, 30 fps, no rotation tag, not blank.
Uses the ffmpeg bundled with imageio_ffmpeg (no install needed).
"""
import argparse, subprocess, sys
from pathlib import Path

import cv2
import imageio_ffmpeg

VF = ("fps=30,zscale=transfer=linear:npl=100,format=gbrpf32le,zscale=primaries=bt709,tonemap=tonemap=hable:desat=0,"
      "zscale=transfer=bt709:matrix=bt709:range=tv,scale=640:360:flags=area,format=yuv420p")


def convert(ff, src, dst):
    r = subprocess.run([ff, "-hide_banner", "-loglevel", "error", "-y", "-display_rotation", "0", "-i", str(src), "-an", "-vf", VF,
                        "-c:v", "libx264", "-crf", "18", "-preset", "medium", "-movflags", "+faststart", str(dst)], capture_output=True, text=True)
    if r.returncode:
        return f"FAILED: {r.stderr.strip()[:200]}"
    cap = cv2.VideoCapture(str(dst)); ok, f = cap.read(); fps = cap.get(cv2.CAP_PROP_FPS); n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    if not ok:
        return "FAILED: output unreadable"
    problems = [p for p, bad in (("not 640x360 (rotation tag kept?)", f.shape[:2] != (360, 640)), ("not 30 fps", abs(fps - 30) > 0.5), ("blank frame", f.mean() < 2)) if bad]
    return f"{n} frames, {n / fps:.1f} s, mean luminance {f.mean() / 255:.2f}" + (f"  WARNING: {', '.join(problems)}" if problems else "  OK")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--src", default="outputs/camera_real/raw_paper_phone/orig"); ap.add_argument("--dst", default="outputs/camera_real/raw_paper_phone"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args(); src, dst = Path(a.src), Path(a.dst); dst.mkdir(parents=True, exist_ok=True); ff = imageio_ffmpeg.get_ffmpeg_exe()
    movs = sorted(p for p in src.iterdir() if p.suffix.lower() in (".mov", ".mp4", ".m4v"))
    if not movs:
        raise SystemExit(f"no clips in {src}")
    for p in movs:
        out = dst / (p.stem + ".mp4")
        if out.exists() and not a.force:
            print(f"{p.name}: skipped (already converted; --force to redo)"); continue
        print(f"{p.name} -> {out.name}: {convert(ff, p, out)}", flush=True)


if __name__ == "__main__":
    main()
