"""Wertet das trainierte BrandHunter-Modell auf dataset/test/ aus.

Berechnet Accuracy, Precision, Recall und F1-Score pro Marke sowie
Macro- und Weighted-Durchschnitte und gibt alles als Tabelle aus.
"""

from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# --- Pfade ---
DATASET_DIR = Path("dataset/test")
MODEL_PATH = Path("models/brand_classifier.pt")
BATCH_SIZE = 8


def load_model(checkpoint_path: Path, device: torch.device) -> tuple[torch.nn.Module, list[str], int]:
    """Lädt das gespeicherte MobileNetV3-Large inklusive Klassenliste."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    classes: list[str] = checkpoint["classes"]
    img_size: int = checkpoint.get("img_size", 512)

    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[3].in_features
    model.classifier[3] = torch.nn.Linear(in_features, len(classes))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, classes, img_size


def evaluate() -> None:
    if not MODEL_PATH.exists() or not DATASET_DIR.exists():
        print("Fehler: 'models/brand_classifier.pt' oder 'dataset/test/' nicht gefunden.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, img_size = load_model(MODEL_PATH, device)
    num_classes = len(classes)

    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    test_ds = datasets.ImageFolder(DATASET_DIR, transform=tf)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    # Confusion Matrix: Zeilen = echte Klasse, Spalten = Vorhersage
    conf_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images.to(device)).argmax(dim=1).cpu()
            for true_lbl, pred_lbl in zip(labels, preds):
                conf_matrix[true_lbl.item(), pred_lbl.item()] += 1

    # --- Metriken pro Klasse berechnen ---
    rows = []
    for idx, name in enumerate(classes):
        tp = conf_matrix[idx, idx].item()
        fp = conf_matrix[:, idx].sum().item() - tp
        fn = conf_matrix[idx, :].sum().item() - tp
        support = conf_matrix[idx, :].sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        rows.append((name, support, tp, precision, recall, f1))

    total_samples = conf_matrix.sum().item()
    total_correct = conf_matrix.diag().sum().item()
    accuracy = total_correct / max(total_samples, 1)

    macro_p = sum(r[3] for r in rows) / num_classes
    macro_r = sum(r[4] for r in rows) / num_classes
    macro_f1 = sum(r[5] for r in rows) / num_classes

    weighted_p = sum(r[3] * r[1] for r in rows) / max(total_samples, 1)
    weighted_r = sum(r[4] * r[1] for r in rows) / max(total_samples, 1)
    weighted_f1 = sum(r[5] * r[1] for r in rows) / max(total_samples, 1)

    # --- Tabelle ausgeben ---
    sep = "+" + "-" * 18 + "+" + "-" * 8 + "+" + "-" * 9 + "+" + "-" * 11 + "+" + "-" * 11 + "+" + "-" * 11 + "+"
    print("\nBRANDHUNTER MODELL-AUSWERTUNG (dataset/test)")
    print(sep)
    print(f"| {'Klasse':<16} | {'Bilder':>6} | {'Richtig':>7} | {'Precision':>9} | {'Recall':>9} | {'F1-Score':>9} |")
    print(sep)
    for name, support, tp, p, r, f1 in rows:
        print(f"| {name:<16} | {support:>6} | {tp:>7} | {p * 100:>8.1f}% | {r * 100:>8.1f}% | {f1 * 100:>8.1f}% |")
    print(sep)
    print(f"| {'Macro Avg':<16} | {total_samples:>6} | {total_correct:>7} | {macro_p * 100:>8.1f}% | {macro_r * 100:>8.1f}% | {macro_f1 * 100:>8.1f}% |")
    print(f"| {'Weighted Avg':<16} | {total_samples:>6} | {total_correct:>7} | {weighted_p * 100:>8.1f}% | {weighted_r * 100:>8.1f}% | {weighted_f1 * 100:>8.1f}% |")
    print(sep)
    print(f"Gesamt-Accuracy: {accuracy * 100:.2f} % ({total_correct}/{total_samples} Bilder richtig)\n")

    # --- Verwechslungen anzeigen (nur falls Fehler aufgetreten sind) ---
    print("Häufigste Verwechslungen (Echt -> Vorhergesagt):")
    mistakes = []
    for i in range(num_classes):
        for j in range(num_classes):
            if i != j and conf_matrix[i, j].item() > 0:
                mistakes.append((conf_matrix[i, j].item(), classes[i], classes[j]))
    if not mistakes:
        print("  Keine Verwechslungen im Testdatensatz!")
    else:
        for count, true_name, pred_name in sorted(mistakes, reverse=True):
            print(f"  {count}x  {true_name}  ->  fälschlich als '{pred_name}' erkannt")


if __name__ == "__main__":
    evaluate()