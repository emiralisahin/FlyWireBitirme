"""Interactive recorder for the clean looming takes: B_slow, B_med, B_fast (hand approaching) and H (hand moving laterally, no approach).
Dark room, no light source in view, hand only. Run in a normal terminal (it waits for ENTER):

    python scripts/record_bh.py [--out outputs/camera_real/raw] [--clips B_slow B_med B_fast H]

Reuses the capture code of scripts/record_clips.py; writes <name>.mp4 + <name>.capture.json.
"""
import argparse, sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_clips import pump, record

# name -> (total seconds, Turkish title, Turkish instruction, English instruction)
CLIPS = {
    "B_slow": (10, "EL YAVAS YAKLASIYOR", "Ilk 2 saniye hareketsiz dur. Sonra elini lense dogru YAVASCA yaklastir: yaklasma yaklasik 5 saniye surmeli, klibin sonunda lensi neredeyse kapat. Isik kaynagi OLMASIN.",
               "HAND APPROACHES SLOWLY: stay still for the first 2 s, then bring your hand toward the lens SLOWLY over about 5 s, nearly covering it by the end. NO light source in view."),
    "B_med": (8, "EL ORTA HIZDA YAKLASIYOR", "Ilk 2 saniye hareketsiz dur. Sonra elini lense dogru ORTA hizda yaklastir: yaklasma yaklasik 3 saniye surmeli, lensi neredeyse kapat.",
              "HAND APPROACHES AT MEDIUM SPEED: stay still for the first 2 s, then bring your hand toward the lens at MEDIUM speed over about 3 s, nearly covering it."),
    "B_fast": (6, "EL HIZLI YAKLASIYOR", "Ilk 2 saniye hareketsiz dur. Sonra elini lense dogru HIZLICA yaklastir: yaklasma 1-2 saniye surmeli, lensi neredeyse kapat.",
               "HAND APPROACHES FAST: stay still for the first 2 s, then bring your hand toward the lens FAST, in 1-2 s, nearly covering it."),
    "H": (25, "EL YANA DOGRU HAREKET EDIYOR", "25 saniye boyunca elini kameranin onunde SOLDAN SAGA, SAGDAN SOLA hareket ettir. Lense YAKLASTIRMA, mesafe sabit kalsin. Isik kaynagi OLMASIN.",
          "HAND MOVES LATERALLY: for 25 s move your hand left-right and right-left in front of the camera. Do NOT approach the lens; keep the distance constant. NO light source."),
}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs/camera_real/raw"); ap.add_argument("--clips", nargs="+", default=list(CLIPS))
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise SystemExit("Webcam acilamadi / webcam not available")
    print("\n\nKamera hazir / camera ready. Karanlik oda, isik kaynagi yok, sadece el.\nDark room, no light source, hand only. Her klip icin ENTER'a basacaksin.\n\n")
    pump(cap, 1.0)
    for i, k in enumerate(a.clips):
        dur, title, tr, en = CLIPS[k]; line = "=" * 60
        print(f"\n\n{line}\nKLIP {k}: {title} ({dur} saniye)\n{tr}\n\nCLIP {k} ({dur} s): {en}\n{line}\n")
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
    print(f"\n\nTum klipler kaydedildi. Dosyalar: {out}/\nAll clips recorded.\n\nSimdi Claude'a 'kayit tamam' de / tell Claude 'recording done'.\n"
          f"(Komut / command: python -m flysim.calibration --real {out}/)\n")


if __name__ == "__main__":
    main()
