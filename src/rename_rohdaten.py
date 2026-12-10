"""Benennt Bilder in ``rohdaten/<marke>/`` einheitlich und nummeriert um."""

import argparse
from pathlib import Path
from uuid import uuid4


PROJEKT_DIR = Path(__file__).resolve().parent.parent
ROHDATEN_DIR = PROJEKT_DIR / "rohdaten_logos"
BILD_ENDUNGEN = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def rename_images(rohdaten_dir: Path, dry_run: bool = False) -> int:
    """Benennt Bilder je Unterordner um und gibt die Gesamtzahl zurück."""
    if not rohdaten_dir.is_dir():
        raise NotADirectoryError(f"Rohdaten-Ordner nicht gefunden: {rohdaten_dir}")

    marken_ordner = sorted(
        (pfad for pfad in rohdaten_dir.iterdir() if pfad.is_dir()),
        key=lambda pfad: pfad.name.casefold(),
    )
    if not marken_ordner:
        print(f"Keine Unterordner gefunden: {rohdaten_dir}")
        return 0

    gesamt = 0
    for ordner in marken_ordner:
        bilder = sorted(
            (
                pfad
                for pfad in ordner.iterdir()
                if pfad.is_file() and pfad.suffix.lower() in BILD_ENDUNGEN
            ),
            key=lambda pfad: pfad.name.casefold(),
        )
        umbenennungen = [
            (bild, ordner / f"{nummer:03d}_{ordner.name}{bild.suffix}")
            for nummer, bild in enumerate(bilder, start=1)
        ]
        bild_pfade = {bild for bild, _ in umbenennungen}

        for _, ziel in umbenennungen:
            if ziel.exists() and ziel not in bild_pfade:
                raise FileExistsError(f"Zieldatei existiert bereits: {ziel}")

        if dry_run:
            for quelle, ziel in umbenennungen:
                if quelle != ziel:
                    print(f"[Vorschau] {quelle.name} -> {ziel.name}")
        else:
            geaenderte_pfade = [
                (quelle, ziel)
                for quelle, ziel in umbenennungen
                if quelle != ziel
            ]
            zwischen_pfade = [
                (quelle, ziel, ordner / f".umbenennen_{uuid4().hex}.tmp")
                for quelle, ziel in geaenderte_pfade
            ]

            for quelle, _, zwischen in zwischen_pfade:
                quelle.rename(zwischen)
            for _, ziel, zwischen in zwischen_pfade:
                zwischen.rename(ziel)

        gesamt += len(bilder)
        if bilder:
            print(
                f"{ordner.name}: {len(bilder)} Bilder "
                f"(001_{ordner.name}{bilder[0].suffix} bis "
                f"{len(bilder):03d}_{ordner.name}{bilder[-1].suffix})"
            )
        else:
            print(f"{ordner.name}: 0 Bilder")

    aktion = "Vorschau" if dry_run else "Fertig"
    print(f"{aktion}: {gesamt} Bilder insgesamt.")
    return gesamt


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benennt Bilder in rohdaten je Unterordner nummeriert um."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Nur geplante Umbenennungen anzeigen, nichts ändern.",
    )
    args = parser.parse_args()
    rename_images(ROHDATEN_DIR, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
