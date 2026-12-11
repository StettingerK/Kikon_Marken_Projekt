"""Lokales Training des BrandHunter-Klassifikators (MobileNetV3-Large).

Lädt die durch ``prepare_dataset.py`` erzeugten Trainings- und Testdaten
aus ``dataset/train/`` und ``dataset/test/``, wählt eine stabile Batch Size
für AMD DirectML / CUDA / CPU, zeigt den Fortschritt im YOLO-Stil an und
speichert den besten Modellstand unter ``models/brand_classifier.pt``.
"""

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import time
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
EPOCHS = 15
LR = 3e-4


def format_duration(seconds: float) -> str:
    """Formatiert Sekunden kompakt als ``MM:SS`` oder ``12.4s``."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours}:{mins:02d}:{secs:02d}"
    return f"{mins}:{secs:02d}"


def get_free_ram_gb() -> float:
    """Liest den aktuell freien Windows-Arbeitsspeicher in GB aus."""
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    stat = MEMORYSTATUSEX()
    stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
    return stat.ullAvailPhys / (1024**3)


def get_used_memory_gb(device: torch.device | object) -> float:
    """Gibt den belegten GPU- bzw. Prozessspeicher in GB zurück (für Anzeige wie '2.4G')."""
    if torch.cuda.is_available() and "cuda" in str(device):
        return torch.cuda.max_memory_allocated(device) / (1024**3)

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("PageFaultCount", wintypes.DWORD),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / (1024**3)


def get_device() -> tuple[torch.device | object, str]:
    """Wählt automatisch die beste verfügbare Recheneinheit (dedizierte GPU vor iGPU)."""
    if torch_directml is not None and torch_directml.is_available():
        best_idx = 0
        for i in range(torch_directml.device_count()):
            name = torch_directml.device_name(i)
            if "RX" in name or "Pro" in name:
                best_idx = i
                break
        return (
            torch_directml.device(best_idx),
            f"AMD GPU [{best_idx}] ({torch_directml.device_name(best_idx)})",
        )

    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(0.85)
        return torch.device("cuda"), f"NVIDIA GPU ({torch.cuda.get_device_name(0)})"

    return torch.device("cpu"), "CPU"


def choose_safe_batch_size(device_name: str) -> int:
    """Bestimmt eine stabile Batch Size inkl. Puffer für parallele Desktop-Tasks."""
    free_ram = get_free_ram_gb()
    if "AMD Radeon(TM) Graphics" in device_name:
        return 8 if free_ram >= 10.0 else 4
    if free_ram >= 12.0:
        return 16
    if free_ram >= 6.0:
        return 12
    return 8


def build_model(num_classes: int) -> nn.Module:
    """Erstellt ein vortrainiertes MobileNetV3-Large mit angepasster Ausgabeschicht."""
    model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def render_bar(step: int, total_steps: int, width: int = 24) -> str:
    """Erzeugt einen glatten Fortschrittsbalken im YOLO-Stil (━━━)."""
    ratio = step / max(total_steps, 1)
    filled = int(width * ratio)
    return "━" * filled + "─" * (width - filled)


def compute_macro_metrics(conf_matrix: torch.Tensor) -> tuple[float, float, float, float]:
    """Berechnet Accuracy sowie Macro-Precision, -Recall und -F1 aus der Confusion Matrix."""
    num_classes = conf_matrix.size(0)
    precisions, recalls, f1s = [], [], []

    for idx in range(num_classes):
        tp = conf_matrix[idx, idx].item()
        fp = conf_matrix[:, idx].sum().item() - tp
        fn = conf_matrix[idx, :].sum().item() - tp

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0

        precisions.append(p)
        recalls.append(r)
        f1s.append(f1)

    acc = conf_matrix.diag().sum().item() / max(conf_matrix.sum().item(), 1)
    return (
        acc,
        sum(precisions) / num_classes,
        sum(recalls) / num_classes,
        sum(f1s) / num_classes,
    )


def train() -> None:
    """Trainiert das Modell auf ``dataset/train/`` und prüft auf ``dataset/test/``."""
    train_dir = DATASET_DIR / "train"
    test_dir = DATASET_DIR / "test"

    if not train_dir.exists() or not test_dir.exists():
        print("Ordner 'dataset/train' oder 'dataset/test' fehlt. Bitte zuerst prepare_dataset.py ausführen.")
        return

    device, device_name = get_device()
    batch_size = choose_safe_batch_size(device_name)

    data_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=data_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=data_tf)
    num_classes = len(train_ds.classes)

    print(f"Hardware   : {device_name}")
    print(f"Datensatz  : {len(train_ds)} Train-Bilder | {len(test_ds)} Test-Bilder | {num_classes} Klassen")
    print(f"Batch Size : {batch_size} (Freier RAM: {get_free_ram_gb():.1f} GB)\n")

    workers = min(4, os.cpu_count() or 1)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        persistent_workers=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        persistent_workers=True,
    )

    model = build_model(num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    best_acc = 0.0
    best_f1 = 0.0
    best_epoch = 1
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    total_train_steps = len(train_loader)
    total_val_steps = len(test_loader)
    total_start_time = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        epoch_start_time = time.perf_counter()

        # --- Trainingsphase mit Live-Balken ---
        print(f"{'Epoch':>8} {'GPU_mem':>9} {'cls_loss':>10} {'Batch':>7} {'Size':>6}")
        model.train()
        running_loss = 0.0

        for step, (images, labels) in enumerate(train_loader, start=1):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            avg_loss = running_loss / step
            elapsed = time.perf_counter() - epoch_start_time
            speed = step / max(elapsed, 1e-6)
            eta = (total_train_steps - step) / max(speed, 1e-6)
            mem_gb = get_used_memory_gb(device)
            pct = int(step * 100 / total_train_steps)
            bar = render_bar(step, total_train_steps)

            time_info = (
                f"{format_duration(elapsed)}"
                if step == total_train_steps
                else f"{format_duration(elapsed)}<{format_duration(eta)}"
            )
            print(
                f"\r{f'{epoch}/{EPOCHS}':>8} {f'{mem_gb:.2f}G':>9} {avg_loss:>10.4f} "
                f"{images.size(0):>7} {IMG_SIZE:>6}: {pct:>3}% {bar} "
                f"{step}/{total_train_steps} {speed:.1f}it/s {time_info}   ",
                end="",
                flush=True,
            )
        print()

        # --- Validierungsphase auf dataset/test ---
        print(f"{'':>8} {'Class':>9} {'Images':>10} {'Prec(P)':>9} {'Recall(R)':>10} {'F1-Score':>10} {'Accuracy':>10}")
        val_start_time = time.perf_counter()
        model.eval()
        conf_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

        with torch.no_grad():
            for step, (images, labels) in enumerate(test_loader, start=1):
                preds = model(images.to(device)).argmax(dim=1).cpu()
                for t_lbl, p_lbl in zip(labels, preds):
                    conf_matrix[t_lbl.item(), p_lbl.item()] += 1

                val_elapsed = time.perf_counter() - val_start_time
                val_speed = step / max(val_elapsed, 1e-6)
                pct = int(step * 100 / total_val_steps)
                bar = render_bar(step, total_val_steps, width=16)

                acc, macro_p, macro_r, macro_f1 = compute_macro_metrics(conf_matrix)
                print(
                    f"\r{f'{epoch}/{EPOCHS}':>8} {'all':>9} {len(test_ds):>10} "
                    f"{macro_p:>9.3f} {macro_r:>10.3f} {macro_f1:>10.3f} {acc * 100:>9.1f}%: "
                    f"{pct:>3}% {bar} {step}/{total_val_steps} {val_speed:.1f}it/s {format_duration(val_elapsed)}   ",
                    end="",
                    flush=True,
                )
        print()

        epoch_duration = time.perf_counter() - epoch_start_time
        is_best = acc >= best_acc
        if is_best:
            best_acc = acc
            best_f1 = macro_f1
            best_epoch = epoch
            cpu_state_dict = {k: v.cpu() for k, v in model.state_dict().items()}
            torch.save(
                {
                    "model_state": cpu_state_dict,
                    "classes": train_ds.classes,
                    "img_size": IMG_SIZE,
                    "best_epoch": best_epoch,
                    "best_acc": best_acc,
                },
                MODEL_PATH,
            )

        marker = "  <-- NEUES BESTES MODELL GESPEICHERT" if is_best else ""
        print(f"         -> Dauer Epoche {epoch:02d}: {format_duration(epoch_duration)}{marker}\n")

    total_duration = time.perf_counter() - total_start_time
    print("=" * 80)
    print(f"Training abgeschlossen in : {format_duration(total_duration)}")
    print(f"Gespeichertes Modell      : Epoche {best_epoch:02d}/{EPOCHS:02d} (Accuracy: {best_acc * 100:.1f} % | F1: {best_f1:.3f})")
    print(f"Speicherort               : {MODEL_PATH}")
    print("=" * 80)


if __name__ == "__main__":
    train()