"""Lokales Training des BrandHunter-Klassifikators (MobileNetV3-Large).

Lädt die durch ``prepare_dataset.py`` erzeugten Trainings- und Testdaten
aus ``dataset/train/`` und ``dataset/test/``, trainiert ein vortrainiertes
MobileNetV3-Large per Transfer Learning (auf AMD-GPU via DirectML oder CPU)
und speichert den besten Modellstand unter ``models/brand_classifier.pt``.
"""

from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

try:
    import torch_directml
except ImportError:
    torch_directml = None

# --- Konfigurationskonstanten ---
DATASET_DIR = Path("dataset")
MODEL_PATH = Path("models/brand_classifier.pt")
IMG_SIZE = 512
BATCH_SIZE = 8
EPOCHS = 15
LR = 3e-4


def get_device() -> tuple[torch.device | object, str]:
    """Wählt automatisch die schnellste verfügbare Recheneinheit (AMD GPU / CUDA / CPU)."""
    if torch_directml is not None and torch_directml.is_available():
        return torch_directml.device(), f"AMD GPU ({torch_directml.device_name(0)})"
    if torch.cuda.is_available():
        return torch.device("cuda"), f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"
    return torch.device("cpu"), "CPU"


def build_model(num_classes: int) -> nn.Module:
    """Erstellt ein vortrainiertes MobileNetV3-Large mit angepasster Ausgabeschicht."""
    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def train() -> None:
    """Trainiert das Modell auf ``dataset/train/`` und prüft auf ``dataset/test/``."""
    train_dir = DATASET_DIR / "train"
    test_dir = DATASET_DIR / "test"

    if not train_dir.exists() or not test_dir.exists():
        print("Ordner 'dataset/train' oder 'dataset/test' fehlt. Bitte zuerst prepare_dataset.py ausführen.")
        return

    device, device_name = get_device()
    print(f"Training läuft auf: {device_name} ({IMG_SIZE}x{IMG_SIZE} px)")

    # Bilder sind bereits durch prepare_dataset.py auf 512x512 normiert und augmentiert
    data_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=data_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=data_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = build_model(len(train_ds.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_acc = 0.0
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                preds = model(images).argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        test_acc = correct / max(total, 1)
        print(f"Epoche {epoch:02d}/{EPOCHS:02d} -> Test-Genauigkeit: {test_acc * 100:.1f} %")

        if test_acc >= best_acc:
            best_acc = test_acc
            # Gewichte auf CPU verschieben, damit das Modell auf jedem PC ladbar bleibt
            cpu_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model_state": cpu_state_dict,
                    "classes": train_ds.classes,
                    "img_size": IMG_SIZE,
                },
                MODEL_PATH,
            )

    print(f"\nFertig! Bestes Modell ({best_acc * 100:.1f} %) gespeichert unter: {MODEL_PATH}")


if __name__ == "__main__":
    train()