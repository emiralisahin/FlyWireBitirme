"""Interactive webcam recorder for the real-footage test (webcam index 0, MSMF). Run it in a normal terminal (it waits for ENTER):

    python scripts/record_clips.py [--out outputs/camera_real/raw] [--seconds 8] [--mbase 25] [--clips CABM]

Clips: C = static scene, A = light moving left->right, B = hand approaching, M = motion baseline (~25 s).
Writes <name>.mp4 at the MEASURED fps and <name>.capture.json (fps, dropped-frame gaps). Stored locally only.
"""
import argparse, json, time
from pathlib import Path

import cv2
import numpy as np

# name -> (Turkish title, Turkish instruction, English instruction)
CLIPS = {
    "C": ("STATIK ODA", "Hicbir sey yapma. Sadece bekle. Sahnede hicbir sey hareket etmesin.",
          "STATIC SCENE: do nothing, nothing in view may move."),
    "A": ("ISIK SOLDAN SAGA", "Parlak bir el feneri / telefon ekranini kameranin SOLUNDAN SAGINA dogru, yavas ve sabit hareket ettir (klip boyunca).",
          "LIGHT LEFT->RIGHT: sweep a bright flashlight / phone screen slowly and steadily from the camera's LEFT to its RIGHT over the whole clip."),
    "B": ("EL YAKLASIYOR", "Ilk ~2 saniye hareketsiz dur, sonra elini lense dogru sabit hizla yaklastir (lensi neredeyse kapatana kadar).",
          "HAND APPROACHING: stay still for ~2 s, then move your hand steadily toward the lens until it nearly covers it."),
    "M": ("HAREKET TABANI", "Isigi surekli hareket ettir: yavas ve orta hizda, saga-sola, ileri-geri. El YAKLASTIRMA.",
          "MOTION BASELINE: keep moving the light around (slow and medium speeds, left/right, back and forth) for the whole clip. NO hand approach."),
}


def pump(cap, seconds):
    """Keep reading frames for `seconds` (keeps the camera buffer fresh and auto-exposure adapting)."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        cap.read()


def record(cap, seconds, path, on_frame=None):
    """on_frame(frame, elapsed_s) -> True stops the clip early (what was recorded is saved; < 5 frames -> returns None)."""
    frames, ts = [], []; t0 = time.perf_counter(); shown = -1
    while (el := time.perf_counter() - t0) < seconds:
        ok, f = cap.read(); ts.append(time.perf_counter() - t0)
        if not ok:
            raise SystemExit("kamera okunamadi / camera read failed")
        frames.append(f)
        if on_frame is not None and on_frame(f, el):
            break
        if int(el) > shown:
            shown = int(el); n = int(round(seconds)); bar = "#" * (shown + 1) + "-" * (n - shown - 1)
            print(f"Kayit / Recording: [{bar}] {shown + 1}/{n} saniye", flush=True)
    if len(frames) < 5:
        return None
    ts = np.array(ts); d = np.diff(ts); med = float(np.median(d)); fps = (len(ts) - 1) / (ts[-1] - ts[0])
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frames[0].shape[1], frames[0].shape[0]))
    for f in frames:
        vw.write(f)
    vw.release()
    gaps = d[d > 1.5 * med]
    info = dict(frames=len(frames), fps=round(fps, 2), median_dt_ms=round(med * 1e3, 1), worst_gap_ms=round(float(d.max() * 1e3), 1),
                dropped=int(sum(round(g / med) - 1 for g in gaps)), size=list(frames[0].shape[:2]))
    json.dump(info, open(path.with_suffix(".capture.json"), "w"), indent=1); return info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs/camera_real/raw"); ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--mbase", type=float, default=25.0); ap.add_argument("--clips", default="CABM")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise SystemExit("Webcam acilamadi / webcam not available")
    print("\n\nKamera hazir / camera ready. Her klip icin ENTER'a basacaksin.\n\n")
    pump(cap, 1.0)
    for i, k in enumerate(a.clips):
        title, tr, en = CLIPS[k]; dur = a.mbase if k == "M" else a.seconds; line = "=" * 60
        print(f"\n\n{line}\nKLIP {k}: {title} ({dur:.0f} saniye)\n{tr}\n\nCLIP {k} ({dur:.0f} s): {en}\n{line}\n")
        input("Baslamak icin ENTER'a bas... / Press ENTER to start... ")
        print()
        for s in (3, 2, 1):
            print(f"{s}...", flush=True); pump(cap, 1.0)
        print("\nBASLA! / GO!\n", flush=True)
        info = record(cap, dur, out / f"{k}.mp4")
        print(f"\n\nBITTI. / DONE.  {info}\n", flush=True)
        if i < len(a.clips) - 1:
            print("3 saniye bekleniyor... / pausing 3 s ...", flush=True); pump(cap, 3.0)
            input("\nSonraki klip icin ENTER'a bas... / Press ENTER for the next clip... ")
    cap.release()
    print(f"\n\nTum klipler kaydedildi. Dosyalar: {out}/\nAll clips recorded.\n\n"
          f"Simdi su komutu calistir / now run:\n  python -m flysim.calibration --real {out}/\n")


if __name__ == "__main__":
    main()
