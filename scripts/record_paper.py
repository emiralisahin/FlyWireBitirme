"""Interactive recorder for the black-paper takes: B_slow, B_med, B_fast (paper approaches the lens) and H (paper moves left-right at constant distance); also the repeat takes B_*_2, B_*_3 and H_clean (default set).
Same flat black paper, same size, centred, plain wall behind. Run in a normal terminal (it waits for ENTER):

    python scripts/record_paper.py [--out outputs/camera_real/raw_paper] [--clips B_slow B_med B_fast H]

Flow per clip: header (TR + EN), ENTER, 3-2-1, record, BITTI, 3 s pause, ENTER. Existing files are skipped unless --overwrite. Reuses the capture code of scripts/record_clips.py; writes <name>.mp4 + <name>.capture.json.
"""
import argparse, sys, time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from record_clips import pump, record

# name -> (total seconds, Turkish title, Turkish instruction, English instruction)
CLIPS = {
    "B_slow": (10, "KAGIT YAVAS YAKLASIYOR", "Kagidi ~50 cm uzakta tut, ilk 2 saniye HAREKETSIZ bekle. Sonra lense dogru, tam eksen uzerinde, YAVASCA yaklastir: yaklasma ~5 saniye surmeli, sonunda lensi neredeyse kapat.",
               "PAPER APPROACHES SLOWLY: hold it ~50 cm away, perfectly still for the first 2 s. Then bring it toward the lens along the optical axis SLOWLY over ~5 s, nearly covering the lens at the end."),
    "B_med": (8, "KAGIT ORTA HIZDA YAKLASIYOR", "Kagidi ~50 cm uzakta tut, ilk 2 saniye HAREKETSIZ bekle. Sonra ORTA hizda yaklastir: yaklasma ~3 saniye surmeli, lensi neredeyse kapat.",
              "PAPER APPROACHES AT MEDIUM SPEED: ~50 cm away, still for 2 s, then approach at MEDIUM speed over ~3 s, nearly covering the lens."),
    "B_fast": (6, "KAGIT HIZLI YAKLASIYOR", "Kagidi ~50 cm uzakta tut, ilk 2 saniye HAREKETSIZ bekle. Sonra HIZLICA yaklastir: yaklasma 1-2 saniye surmeli, lensi neredeyse kapat.",
               "PAPER APPROACHES FAST: ~50 cm away, still for 2 s, then approach FAST in 1-2 s, nearly covering the lens."),
    "H": (25, "KAGIT YANA DOGRU HAREKET EDIYOR", "25 saniye boyunca kagidi ~40 cm mesafede SOLDAN SAGA, SAGDAN SOLA hareket ettir. Mesafe SABIT kalsin, lense YAKLASTIRMA. Ayni kagit, ayni boyut.",
          "PAPER MOVES LATERALLY: for 25 s move the paper left-right and right-left at a constant ~40 cm. Do NOT approach the lens. Same sheet, same size."),
}

# repeat takes (same protocol) and the clean lateral control
for _base in ("B_slow", "B_med", "B_fast"):
    for _n in (2, 3):
        _d, _t, _tr, _en = CLIPS[_base]; CLIPS[f"{_base}_{_n}"] = (_d, f"{_t} (TEKRAR {_n} / TAKE {_n})", _tr, _en)
CLIPS["H_clean"] = (25, "TEMIZ YANAL HAREKET (kagit hep kadrajda, mesafe sabit)",
                    "25 saniye boyunca AYNI siyah kagidi ~40 cm mesafede SOLDAN SAGA, SAGDAN SOLA gezdir. Kagit HER ANDA TAMAMEN kadrajda kalsin: kenara ~5 cm kala geri don (genlik yaklasik +-10 cm). Mesafe SABIT: dirsegini masaya yasla, kagit kameraya dik kalsin, yaklastirma/uzaklastirma YOK.",
                    "CLEAN LATERAL: for 25 s sweep the SAME black paper left-right at a constant ~40 cm. The paper must stay FULLY inside the frame at all times: turn back ~5 cm before the edge (amplitude about +-10 cm). Constant depth: rest your elbow on the table, keep the paper facing the camera, NO approach or retreat.")
DEFAULT_CLIPS = ["H_clean", "B_slow_2", "B_slow_3", "B_med_2", "B_med_3", "B_fast_2", "B_fast_3"]


FONT = cv2.FONT_HERSHEY_SIMPLEX


def overlay(frame, text, guides):
    """Copy of the frame with text, a 90% safe-zone rectangle (yellow) and, for approach takes, a centre cross (green). The saved video never gets the overlay."""
    v = frame.copy(); h, w = v.shape[:2]; mx, my = int(w * 0.05), int(h * 0.05)
    cv2.rectangle(v, (mx, my), (w - 1 - mx, h - 1 - my), (0, 255, 255), 1)
    if guides:
        cv2.line(v, (w // 2, 0), (w // 2, h - 1), (0, 255, 0), 1); cv2.line(v, (0, h // 2), (w - 1, h // 2), (0, 255, 0), 1)
    cv2.putText(v, text, (10, 28), FONT, 0.7, (0, 0, 0), 4); cv2.putText(v, text, (10, 28), FONT, 0.7, (0, 255, 255), 2)
    return v


def show_for(cap, seconds, win, name, guides, label):
    """Live preview without recording (the 3-2-1 countdown), so the paper can be positioned before the clip starts."""
    t0 = time.perf_counter()
    while (el := time.perf_counter() - t0) < seconds:
        ok, f = cap.read()
        if ok:
            cv2.imshow(win, overlay(f, f"{name}: {label} {max(seconds - el, 0):.0f}", guides)); cv2.waitKey(1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="outputs/camera_real/raw_paper"); ap.add_argument("--clips", nargs="+", default=DEFAULT_CLIPS, choices=list(CLIPS)); ap.add_argument("--list", action="store_true", help="print the recording order and exit (no camera)"); ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(); out = Path(a.out)
    if a.list:
        for i, k in enumerate(a.clips, 1):
            print(f"{i}. {k:9s} {CLIPS[k][0]:>2d} s  {'(VAR - atlanir / exists - skipped)' if (out / (k + '.mp4')).exists() else '(yeni / new)'}")
        return
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(0, cv2.CAP_MSMF)
    if not cap.isOpened():
        raise SystemExit("Webcam acilamadi / webcam not available")
    print("\n\nKamera hazir / camera ready. Karanlik oda, siyah kagit, duz duvar.\nDark room, black paper, plain wall.\n\n")
    pump(cap, 1.0)
    for i, k in enumerate(a.clips):
        dur, title, tr, en = CLIPS[k]; line = "=" * 60
        print(f"\n\n{line}\nKLIP {k}: {title} ({dur} saniye)\n{tr}\n\nCLIP {k} ({dur} s): {en}\n{line}\n")
        if (out / f"{k}.mp4").exists() and not a.overwrite:
            print(f"Atlandi / skipped: {k}.mp4 zaten var / already exists (--overwrite ile uzerine yaz / to replace)."); continue
        input("Baslamak icin ENTER'a bas... / Press ENTER to start... ")
        print()
        win, guides = f"{k}  (q = durdur / stop)", k.startswith("B"); cv2.namedWindow(win)
        for n in (3, 2, 1):
            print(f"{n}...", flush=True); show_for(cap, 1.0, win, k, guides, "HAZIRLAN / get ready")
        print("\nBASLA! / GO!\n", flush=True)
        stopped = []

        def on_frame(f, el):
            cv2.imshow(win, overlay(f, f"{k}: {max(dur - el, 0):.0f}s left", guides))
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                stopped.append(el); return True
            return False
        info = record(cap, dur, out / f"{k}.mp4", on_frame=on_frame)
        cv2.destroyWindow(win); cv2.waitKey(1)
        if info is None:
            print(f"\n\nCok kisa, kaydedilmedi / too short, not saved: {k}\n", flush=True)
        else:
            note = f"  (erken durduruldu {stopped[0]:.1f} s / stopped early)" if stopped else ""
            print(f"\n\nBITTI. / DONE.{note}  {info}\n", flush=True)
        if i < len(a.clips) - 1:
            print("3 saniye bekleniyor... / pausing 3 s ...", flush=True); pump(cap, 3.0)
            input("\nSonraki klip icin ENTER'a bas... / Press ENTER for the next clip... ")
    cap.release()
    print(f"\n\nTum klipler kaydedildi. Dosyalar: {out}/\nAll clips recorded.\n\nSimdi Claude'a 'kayit tamam' de / tell Claude 'recording done'.\n")


if __name__ == "__main__":
    main()
