"""
Phase 1: Data Pipeline
======================
This script takes the raw MALIMG dataset and converts each malware binary
into a grayscale image, then organizes everything into train/val/test splits.

HOW TO GET THE DATA:
  1. Go to https://www.kaggle.com/datasets/kevinmh/malimg-paper-malware-dataset
  2. Download and unzip it. You should have a folder structure like:
       malimg_paper_dataset_imgs/
         Adialer.C/
           00a3c4eeb18efb05f2b4f80feef9add9.png
           ...
         Agent.FYI/
           ...
         ... (25 families total)
  3. Put that folder in the same directory as this script.

NOTE: MALIMG images are *already* grayscale PNGs of binaries — the dataset
authors did the binary→image conversion for you. This script handles resizing,
splitting, and organizing them for PyTorch.

HOW TO RUN:
  pip install Pillow scikit-learn tqdm
  python 1_prepare_dataset.py
"""

import os
import shutil
import random
from pathlib import Path

from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────

RAW_DIR   = Path("malimg_paper_dataset_imgs")   # where you unzipped the dataset
OUT_DIR   = Path("data")                         # where processed images will go
IMG_SIZE  = (224, 224)                           # ResNet expects 224×224
VAL_FRAC  = 0.15                                 # 15% of data → validation set
TEST_FRAC = 0.15                                 # 15% of data → test set
SEED      = 42

# ── Helpers ───────────────────────────────────────────────────────────────────

def resize_and_save(src_path: Path, dst_path: Path, size: tuple):
    """Open an image, resize it to `size`, convert to RGB (ResNet needs 3 channels
    even though the images look grayscale), and save."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src_path).convert("RGB")   # L → RGB (3-channel grayscale)
    img = img.resize(size, Image.LANCZOS)        # high-quality downscale
    img.save(dst_path)


def collect_samples(raw_dir: Path):
    """Walk the raw dataset folder and return a list of (path, label) tuples."""
    samples = []
    for family_dir in sorted(raw_dir.iterdir()):
        if not family_dir.is_dir():
            continue
        label = family_dir.name   # e.g. "Adialer.C"
        for img_path in family_dir.glob("*.png"):
            samples.append((img_path, label))
    return samples


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=== Phase 1: Dataset Preparation ===\n")

    # 1. Collect all (path, label) pairs
    samples = collect_samples(RAW_DIR)
    print(f"Found {len(samples)} images across {len(set(l for _, l in samples))} families.")

    # 2. Split into train / val / test
    #    We do a stratified split so every family is proportionally represented
    #    in each split — important when some families have far fewer samples.
    paths  = [s[0] for s in samples]
    labels = [s[1] for s in samples]

    paths_train, paths_tmp, labels_train, labels_tmp = train_test_split(
        paths, labels,
        test_size=(VAL_FRAC + TEST_FRAC),
        stratify=labels,
        random_state=SEED,
    )
    # Split the temp pool into val and test (50/50)
    paths_val, paths_test, labels_val, labels_test = train_test_split(
        paths_tmp, labels_tmp,
        test_size=0.5,
        stratify=labels_tmp,
        random_state=SEED,
    )

    splits = {
        "train": (paths_train, labels_train),
        "val":   (paths_val,   labels_val),
        "test":  (paths_test,  labels_test),
    }

    for split_name, (split_paths, split_labels) in splits.items():
        print(f"  {split_name}: {len(split_paths)} images")

    print()

    # 3. Resize and copy each image into data/<split>/<family>/<filename>.png
    for split_name, (split_paths, split_labels) in splits.items():
        print(f"Processing '{split_name}' split...")
        for src, label in tqdm(zip(split_paths, split_labels), total=len(split_paths)):
            dst = OUT_DIR / split_name / label / src.name
            resize_and_save(src, dst, IMG_SIZE)

    print("\nDone! Your dataset is ready at:", OUT_DIR.resolve())
    print("\nFolder structure:")
    print("  data/")
    print("  ├── train/  ← used to train the model")
    print("  ├── val/    ← used to tune hyperparameters")
    print("  └── test/   ← only touched at the very end for final accuracy")


if __name__ == "__main__":
    main()