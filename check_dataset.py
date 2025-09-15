import os

BASE_DIR = "D:/flutter apps/BreastCancerClassification"

for split in ["train", "val", "test"]:
    split_dir = os.path.join(BASE_DIR, split)
    print(f"\n📂 {split.upper()} dataset:")

    for cls in ["0", "1"]:
        cls_dir = os.path.join(split_dir, cls)
        count = len(os.listdir(cls_dir))
        print(f"   Class {cls}: {count} images")
