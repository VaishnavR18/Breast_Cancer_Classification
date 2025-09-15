import os
import shutil
import random
from pathlib import Path

# Paths
DATASET_DIR = r"D:\flutter apps\BreastCancerClassification\all_images"
OUTPUT_DIR = r"D:\flutter apps\BreastCancerClassification"

# Split ratios
train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# Ensure output folders
for folder in ["train", "val", "test"]:
    for cls in ["0", "1"]:
        Path(os.path.join(OUTPUT_DIR, folder, cls)).mkdir(parents=True, exist_ok=True)

# Split images
for cls in ["0", "1"]:
    class_dir = os.path.join(DATASET_DIR, cls)
    images = os.listdir(class_dir)
    random.shuffle(images)

    n_total = len(images)
    n_train = int(train_ratio * n_total)
    n_val = int(val_ratio * n_total)

    train_files = images[:n_train]
    val_files = images[n_train:n_train + n_val]
    test_files = images[n_train + n_val:]

    for fname in train_files:
        shutil.copy(os.path.join(class_dir, fname), os.path.join(OUTPUT_DIR, "train", cls))
    for fname in val_files:
        shutil.copy(os.path.join(class_dir, fname), os.path.join(OUTPUT_DIR, "val", cls))
    for fname in test_files:
        shutil.copy(os.path.join(class_dir, fname), os.path.join(OUTPUT_DIR, "test", cls))

print("✅ Dataset successfully split into train/val/test!")
