"""
EverGreen - YOLOv8 Classification Training
PET Bottles vs Aluminum Cans only
Run in VS Code terminal: python train_evergreen.py
"""

import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

# ─────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".heic", ".avif"}


def script_dir() -> Path:
    return Path(__file__).resolve().parent


def find_images(p: Path) -> list[Path]:
    if p.is_file():
        return [p] if p.suffix.lower() in IMG_EXTS else []
    if p.is_dir():
        return [f for f in p.rglob("*") if f.is_file() and f.suffix.lower() in IMG_EXTS]
    return []


def safe_print_path(label: str, p: Path) -> None:
    print(f"{label}: {p}")


# ─────────────────────────────────────────
# STEP 0 — Install dependencies
# ─────────────────────────────────────────
subprocess.run(
    [sys.executable, "-m", "pip", "install", "ultralytics", "kagglehub", "--quiet"],
    check=True,
)

from ultralytics import YOLO  # noqa: E402
import kagglehub  # noqa: E402

# ─────────────────────────────────────────
# Stable paths
# ─────────────────────────────────────────
HOME = script_dir()
RUN_NAME = "evergreen"

PROJECT_DIR = HOME / "runs" / "classify"
RUN_DIR = PROJECT_DIR / RUN_NAME

print(f"Working directory (script folder): {HOME}")
safe_print_path("Project dir", PROJECT_DIR)
safe_print_path("Run dir", RUN_DIR)

# ─────────────────────────────────────────
# STEP 1 — Download Dataset
# ─────────────────────────────────────────
print("\n[1/5] Downloading dataset...")
dataset_path = kagglehub.dataset_download("arkadiyhacks/drinking-waste-classification")
DATASET_DIR = Path(dataset_path)
safe_print_path("Dataset ready at", DATASET_DIR)

# ─────────────────────────────────────────
# STEP 2 — Prepare Dataset (Aluminum + PET only)
# ─────────────────────────────────────────
print("\n[2/5] Preparing dataset for YOLOv8...")

raw_dir = DATASET_DIR / "Images_of_Waste" / "rawimgs"
if not raw_dir.exists():
    raise FileNotFoundError(
        f"Dataset structure not found.\nExpected: {raw_dir}\n"
        f"Found dataset root: {DATASET_DIR}"
    )

for split in ["train", "valid"]:
    for cls in ["Aluminum", "PET"]:
        folder = DATASET_DIR / split / cls
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True, exist_ok=True)

all_images: list[tuple[Path, str]] = []

for source_class, yolo_class in [("AluCan", "Aluminum"), ("PET", "PET")]:
    class_path = raw_dir / source_class
    if not class_path.exists():
        print(f"  ⚠️ Missing class folder: {class_path} (skipping)")
        continue

    images = list(class_path.glob("*.jpg")) + list(class_path.glob("*.png")) + list(class_path.glob("*.jpeg"))
    print(f"  Found {len(images)} images in {source_class}")
    for img in images:
        all_images.append((img, yolo_class))

if len(all_images) < 10:
    raise RuntimeError(
        f"Not enough images found to train (found {len(all_images)}).\n"
        f"Check dataset download and folder names under: {raw_dir}"
    )

random.shuffle(all_images)
split_idx = int(0.8 * len(all_images))

for i, (img_path, class_name) in enumerate(all_images):
    split = "train" if i < split_idx else "valid"
    dest = DATASET_DIR / split / class_name / img_path.name
    shutil.copy2(img_path, dest)

print("✅ Dataset ready for training!")
print(f"   Train images: {len(find_images(DATASET_DIR / 'train'))}")
print(f"   Valid images: {len(find_images(DATASET_DIR / 'valid'))}")

# ─────────────────────────────────────────
# STEP 3 — Train YOLOv8 Classification Model
# ─────────────────────────────────────────
print("\n[3/5] Training YOLOv8 classification model...")

model = YOLO("yolov8s-cls.pt")

train_results = model.train(
    data=str(DATASET_DIR),
    epochs=100,        # ← increased from 25
    imgsz=224,
    batch=16,
    project=str(PROJECT_DIR),
    name=RUN_NAME,
    exist_ok=True,
    plots=True,
    patience=20,       # ← increased from 5 to avoid stopping too early
)

best_model_path = Path(getattr(model.trainer, "best", RUN_DIR / "weights" / "best.pt"))
safe_print_path("Best model", best_model_path)

if not best_model_path.exists():
    raise FileNotFoundError(
        f"Training finished but best.pt not found.\nExpected: {best_model_path}\n"
        f"Check the run folder: {RUN_DIR}"
    )

print("✅ Training complete.")

# ─────────────────────────────────────────
# STEP 4 — Validate Model
# ─────────────────────────────────────────
print("\n[4/5] Validating model...")

trained_model = YOLO(str(best_model_path))
val_results = trained_model.val(data=str(DATASET_DIR), project=str(PROJECT_DIR), name=RUN_NAME, exist_ok=True)

print("\n" + "=" * 50)
print("EVERGREEN MODEL RESULTS")
print("=" * 50)
print(f"Top-1 Accuracy : {val_results.top1:.2%}")
print(f"Top-5 Accuracy : {val_results.top5:.2%}")
print("=" * 50)

print(f"\nConfusion matrix → {RUN_DIR / 'confusion_matrix.png'}")
print(f"Results plot     → {RUN_DIR / 'results.png'}")

# ─────────────────────────────────────────
# STEP 5 — Run Inference
# ─────────────────────────────────────────
print("\n[5/5] Running predictions...")

test_root = DATASET_DIR / "valid"
test_images = find_images(test_root)

if not test_images:
    print(f"⚠️ No images found for prediction under: {test_root}")
    print("   Skipping prediction step (training/validation already completed).")
    print("\n✅ ALL DONE")
    print(f"Open {RUN_DIR} to see results and charts")
    raise SystemExit(0)

sample_n = min(25, len(test_images))
sample_images = random.sample(test_images, sample_n)

print(f"Predicting on {sample_n} images (sampled from {len(test_images)} total in valid/)...")

predict_results = trained_model.predict(
    source=[str(p) for p in sample_images],
    save=True,
    project=str(RUN_DIR),
    name="predictions",
    exist_ok=True,
)

print("\nSample predictions:")
for r in predict_results[:5]:
    label = trained_model.names[r.probs.top1]
    confidence = float(r.probs.top1conf)
    print(f"  {Path(r.path).name} → {label} ({confidence:.1%})")

print("\n✅ ALL DONE")
print(f"Open {RUN_DIR} to see results and charts")
print(f"Predictions saved under: {RUN_DIR / 'predictions'}")