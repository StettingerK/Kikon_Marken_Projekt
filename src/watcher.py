import json
import os
import time
from pathlib import Path
import cv2
import numpy as np

# Zeigt automatisch auf Kikon_Marken_Projekt/temp_scans:
PROJEKT_BASIS = Path(__file__).resolve().parent.parent
TEMP_SCANS_DIR = PROJEKT_BASIS / "temp_scans"
INPUT_DIR = TEMP_SCANS_DIR / "input"
OUTPUT_DIR = TEMP_SCANS_DIR / "output"

KLASSEN = ["Volkswagen", "Mercedes-Benz", "BMW", "Audi", "Seat", "Opel", "kein Logo"]


def klassifiziere_bild(img_bgr: np.ndarray) -> tuple[str, float]:
    # Auf 512x512 skalieren (passend zu eurem BrandHunter-Dataset)
    img_resized = cv2.resize(img_bgr, (512, 512))

    # --- HIER SPÄTER EUER MODELL EINBINDEN ---
    # probs = model.predict(preprocessed_img)[0]
    # idx = int(np.argmax(probs))
    # return KLASSEN[idx], round(float(probs[idx]), 4)

    # Dummy-Wert zum Testen der Pipeline:
    return "Audi", 0.86


def verarbeite_datei(bild_pfad: Path) -> None:
    # Extrahiert die ID vor dem Unterstrich ("10" aus "10_scan.jpg")
    scan_id_str = bild_pfad.stem.split("_")[0]
    if not scan_id_str.isdigit():
        return

    # Kurz warten, bis der OneDrive-Client das Schreiben der Datei abgeschlossen hat
    time.sleep(0.5)
# Umgeht das OpenCV-Umlaut-Problem ("Nürnberg") unter Windows:
    daten = np.fromfile(str(bild_pfad), dtype=np.uint8)
    img = cv2.imdecode(daten, cv2.IMREAD_COLOR)
    if img is None:
        return

    marke, konfidenz = klassifiziere_bild(img)

    ergebnis = {
        "id": int(scan_id_str),
        "marke": marke,
        "konfidenz": konfidenz,
        "status": "Fertig",
    }

    # Atomar schreiben (.tmp -> .json), damit OneDrive keine halbfertige Datei hochlädt
    tmp_pfad = OUTPUT_DIR / f"{scan_id_str}_result.tmp"
    ziel_pfad = OUTPUT_DIR / f"{scan_id_str}_result.json"

    tmp_pfad.write_text(json.dumps(ergebnis, ensure_ascii=False), encoding="utf-8")
    tmp_pfad.replace(ziel_pfad)

    # Verarbeitetes Eingabebild entfernen, damit es nicht doppelt läuft
    bild_pfad.unlink(missing_ok=True)
    print(f"[OK] Scan {scan_id_str}: {marke} ({konfidenz * 100:.1f} %)")


def main() -> None:
    INPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Überwache {INPUT_DIR} ... (Beenden mit Strg+C)")

    while True:
        for datei in INPUT_DIR.iterdir():
            if datei.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                try:
                    verarbeite_datei(datei)
                except Exception as exc:
                    print(f"[Fehler] {datei.name}: {exc}")
        time.sleep(0.5)


if __name__ == "__main__":
    main()