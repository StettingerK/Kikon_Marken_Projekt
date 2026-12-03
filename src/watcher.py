"""Live-Watcher für die lokale Markenlogo-Erkennung (BrandHunter).

Überwacht ``temp_scans/input/`` auf neue Smartphone-Aufnahmen aus der Power App,
wertet sie mit dem trainierten MobileNetV3-Large-Modell aus und schreibt das
Ergebnis atomar als JSON-Datei nach ``temp_scans/output/``.
"""

import json
import time
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms

try:
    import torch_directml
except ImportError:
    torch_directml = None

# Zeigt automatisch auf Kikon_Marken_Projekt:
PROJEKT_BASIS = Path(__file__).resolve().parent.parent
TEMP_SCANS_DIR = Path("C:\\Users\\Kevin\\Rudolf-Diesel-Fachschule - Nürnberg\\WIV_2527_KiKon - BrandHunter_temp_scans")
INPUT_DIR = TEMP_SCANS_DIR / "input"
OUTPUT_DIR = TEMP_SCANS_DIR / "output"
MODEL_PATH = PROJEKT_BASIS / "models" / "brand_classifier.pt"

# Übersetzt die Ordnernamen aus dem Training in schöne Anzeigenamen für die Power App
ANZEIGE_NAMEN = {
    "audi": "Audi",
    "bmw": "BMW",
    "mercedes": "Mercedes-Benz",
    "opel": "Opel",
    "seat": "Seat",
    "sonstige": "kein Logo",
    "vw": "Volkswagen",
}

NORMALIZE_TF = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_device() -> tuple[torch.device | object, str]:
    """Wählt automatisch die beste verfügbare Recheneinheit (AMD GPU / CUDA / CPU)."""
    if torch_directml is not None and torch_directml.is_available():
        return torch_directml.device(), f"AMD GPU ({torch_directml.device_name(0)})"
    if torch.cuda.is_available():
        return torch.device("cuda"), f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"
    return torch.device("cpu"), "CPU"


def lade_modell(device: torch.device | object) -> tuple[nn.Module, list[str], int]:
    """Lädt das trainierte Modell samt Klassenliste und Bildgröße aus ``MODEL_PATH``."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Modelldatei nicht gefunden: {MODEL_PATH}")

    checkpoint = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    klassen: list[str] = checkpoint["classes"]
    img_size: int = int(checkpoint.get("img_size", 512))

    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, len(klassen))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    return model, klassen, img_size


def resize_with_padding(img_bgr: np.ndarray, target_size: int) -> np.ndarray:
    """Skaliert ein Bild proportional auf ``target_size x target_size`` (identisch zum Training)."""
    h, w = img_bgr.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return canvas


def klassifiziere_bild(
    img_bgr: np.ndarray,
    model: nn.Module,
    klassen: list[str],
    img_size: int,
    device: torch.device | object,
) -> tuple[str, float]:
    """Prüft Gesamtbild und zusätzlich die vergrößerte Bildmitte (für 1–1,5 m Abstand)."""
    def _vorhersage(ausschnitt: np.ndarray) -> tuple[str, float]:
        padded = resize_with_padding(ausschnitt, img_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = NORMALIZE_TF(rgb).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
        idx = int(np.argmax(probs))
        return ANZEIGE_NAMEN.get(klassen[idx], klassen[idx]), round(float(probs[idx]), 4)

    # 1. Gesamtes Foto auswerten
    marke_gesamt, konf_gesamt = _vorhersage(img_bgr)

    # 2. Mittleren 50-%-Bereich ausschneiden (vergrößert kleine Logos am Heck/Grill)
    h, w = img_bgr.shape[:2]
    y1, y2 = int(h * 0.25), int(h * 0.75)
    x1, x2 = int(w * 0.25), int(w * 0.75)
    marke_mitte, konf_mitte = _vorhersage(img_bgr[y1:y2, x1:x2])

    # Wenn der Zoom-Ausschnitt ein konkretes Markenlogo findet, dieses bevorzugen
    if marke_mitte != "kein Logo" and konf_mitte >= 0.65:
        return marke_mitte, konf_mitte

    return marke_gesamt, konf_gesamt

def verarbeite_datei(
    bild_pfad: Path,
    model: nn.Module,
    klassen: list[str],
    img_size: int,
    device: torch.device | object,
) -> None:
    """Liest ein Bild ein, klassifiziert es und schreibt die Antwort-JSON."""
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

    marke, konfidenz = klassifiziere_bild(img, model, klassen, img_size, device)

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

    device, device_name = get_device()
    model, klassen, img_size = lade_modell(device)
    print(f"Modell geladen ({device_name}, Klassen: {klassen})")
    print(f"Überwache {INPUT_DIR} ... (Beenden mit Strg+C)")

    while True:
        for datei in INPUT_DIR.iterdir():
            if datei.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                try:
                    verarbeite_datei(datei, model, klassen, img_size, device)
                except Exception as exc:
                    print(f"[Fehler] {datei.name}: {exc}")
        time.sleep(0.5)


if __name__ == "__main__":
    main()