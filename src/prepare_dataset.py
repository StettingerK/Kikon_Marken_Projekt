"""Aufbereitung und Offline-Augmentierung der Rohdaten nach Drehbuch (BrandHunter).

Erzeugt aus den gesammelten Originalfotos in ``rohdaten/`` die Verzeichnisstruktur
(``dataset/train/`` und ``dataset/test/``) mit einheitlicher Skalierung auf
512x512 px (Letterboxing), 80/20-Aufteilung ohne Data Leakage, 9 technischen
Variationen pro Trainingsbild sowie exakter Namenskonvention
(``_orig_``, ``_aug_``, ``_test_``).
"""

import random
from pathlib import Path
import cv2
import numpy as np

# --- Konfigurationskonstanten ---
ROHDATEN_DIR = Path("C:\\Users\\Kevin\\OneDrive - Rudolf-Diesel-Fachschule - Nürnberg\\Dokumente\\Techniker\\Kikon\\rohdaten_logos")
DATASET_DIR = Path("dataset")
TRAIN_RATIO = 0.8
IMG_SIZE = 512
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def resize_with_padding(img: np.ndarray, target_size: int = IMG_SIZE) -> np.ndarray:
    """Skaliert ein Bild proportional auf ``target_size x target_size`` (Letterboxing)."""
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return canvas


def rotate_image(img: np.ndarray, angle: float) -> np.ndarray:
    """Dreht das Bild um ``angle`` Grad (-15° bis +15°)."""
    h, w = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )


def translate_image(img: np.ndarray, shift_x_ratio: float, shift_y_ratio: float) -> np.ndarray:
    """Verschiebt den Bildausschnitt um 10–20 %, um außermittige Logos zu trainieren."""
    h, w = img.shape[:2]
    matrix = np.float32([[1, 0, int(w * shift_x_ratio)], [0, 1, int(h * shift_y_ratio)]])
    return cv2.warpAffine(
        img,
        matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )


def zoom_in(img: np.ndarray, crop_factor: float = 0.82) -> np.ndarray:
    """Schneidet den mittleren Bereich aus und skaliert zurück (Nahaufnahme)."""
    h, w = img.shape[:2]
    new_h, new_w = int(h * crop_factor), int(w * crop_factor)
    y1, x1 = (h - new_h) // 2, (w - new_w) // 2
    cropped = img[y1 : y1 + new_h, x1 : x1 + new_w]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)


def zoom_out(img: np.ndarray, scale_factor: float = 0.75) -> np.ndarray:
    """Verkleinert das Bild auf grauem Rand (Simulation von 1–1,5 m Abstand)."""
    h, w = img.shape[:2]
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    small = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((h, w, 3), 114, dtype=np.uint8)
    y1, x1 = (h - new_h) // 2, (w - new_w) // 2
    canvas[y1 : y1 + new_h, x1 : x1 + new_w] = small
    return canvas


def adjust_saturation(img: np.ndarray, sat_factor: float) -> np.ndarray:
    """Passt die Farbsättigung im HSV-Farbraum an."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def add_gaussian_noise(img: np.ndarray, sigma: float = 14.0) -> np.ndarray:
    """Fügt Gaußsches Bildrauschen hinzu (Simulation von Dämmerung / Garage)."""
    rng = np.random.default_rng(42)
    noise = rng.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def create_nine_variants(base_img: np.ndarray) -> list[tuple[int, np.ndarray]]:
    """Erzeugt exakt 9 augmentierte Varianten (ohne horizontales Spiegeln)."""
    return [
        (1, rotate_image(base_img, 14.0)),                                                       # Rotation +14°
        (2, rotate_image(base_img, -14.0)),                                                      # Rotation -14°
        (3, translate_image(base_img, -0.15, -0.12)),                                            # Verschiebung links/oben
        (4, translate_image(base_img, 0.15, 0.12)),                                              # Verschiebung rechts/unten
        (5, cv2.convertScaleAbs(base_img, alpha=1.20, beta=25)),                                 # Helligkeit & Kontrast +20 %
        (6, cv2.convertScaleAbs(base_img, alpha=0.80, beta=-25)),                                # Helligkeit & Kontrast -20 %
        (7, zoom_in(adjust_saturation(base_img, 1.30), crop_factor=0.82)),                       # Sättigung + Zoom-In
        (8, zoom_out(base_img, scale_factor=0.55)),                                              # Abstand-Simulation (Zoom-Out)
        (9, add_gaussian_noise(cv2.convertScaleAbs(base_img, alpha=0.85, beta=-10), sigma=15.0)),  # Rauschen
    ]


def clear_old_images(dataset_dir: Path) -> None:
    """Löscht alte ``.jpg``-Dateien in ``dataset/``, lässt Ordner für OneDrive bestehen."""
    if not dataset_dir.exists():
        return

    for alte_datei in dataset_dir.rglob("*.jpg"):
        try:
            alte_datei.unlink()
        except PermissionError:
            print(f"[Hinweis - gesperrt] Konnte alte Datei nicht löschen: {alte_datei}")


def prepare_dataset() -> None:
    """Führt Split (80/20), Skalierung (512x512) und 9x-Augmentierung durch."""
    random.seed(42)
    clear_old_images(DATASET_DIR)

    quell_ordner_liste = sorted([d for d in ROHDATEN_DIR.iterdir() if d.is_dir()])
    if not quell_ordner_liste:
        print("Keine Marken-Ordner in 'rohdaten/' gefunden.")
        return

    for quell_ordner in quell_ordner_liste:
        klasse = quell_ordner.name

        bilder = [
            f for f in quell_ordner.iterdir()
            if f.is_file() and f.suffix.lower() in VALID_EXTS
        ]
        random.shuffle(bilder)

        gueltige_bilder = []
        for bild_pfad in bilder:
            img = cv2.imread(str(bild_pfad))
            if img is not None:
                gueltige_bilder.append(img)
            else:
                print(f"[Übersprungen - defekt] {bild_pfad}")

        # Strikte 80/20-Trennung vor der Augmentierung (verhindert Data Leakage)
        split_idx = int(len(gueltige_bilder) * TRAIN_RATIO)
        train_roh = gueltige_bilder[:split_idx]
        test_roh = gueltige_bilder[split_idx:]

        # 1. Trainingsordner: <klasse>_orig_001.jpg + <klasse>_aug_001_1.jpg .. _9.jpg
        train_ordner = DATASET_DIR / "train" / klasse
        train_ordner.mkdir(parents=True, exist_ok=True)
        train_gesamt = 0

        for idx, img in enumerate(train_roh, start=1):
            base_img = resize_with_padding(img, IMG_SIZE)

            orig_datei = train_ordner / f"{klasse}_orig_{idx:03d}.jpg"
            cv2.imwrite(str(orig_datei), base_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            train_gesamt += 1

            for var_nr, var_img in create_nine_variants(base_img):
                aug_datei = train_ordner / f"{klasse}_aug_{idx:03d}_{var_nr}.jpg"
                cv2.imwrite(str(aug_datei), var_img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                train_gesamt += 1

        # 2. Testordner: <klasse>_test_001.jpg (nur ungesehene Originale)
        test_ordner = DATASET_DIR / "test" / klasse
        test_ordner.mkdir(parents=True, exist_ok=True)

        for idx, img in enumerate(test_roh, start=1):
            base_img = resize_with_padding(img, IMG_SIZE)
            test_datei = test_ordner / f"{klasse}_test_{idx:03d}.jpg"
            cv2.imwrite(str(test_datei), base_img, [cv2.IMWRITE_JPEG_QUALITY, 95])

        print(
            f"{klasse:10s} -> Roh: {len(gueltige_bilder):3d} | "
            f"Train: {train_gesamt:4d} ({len(train_roh)} orig + {len(train_roh) * 9} aug) | "
            f"Test: {len(test_roh):2d}"
        )


if __name__ == "__main__":
    prepare_dataset()