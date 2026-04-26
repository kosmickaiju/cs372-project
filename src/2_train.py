"""
Phase 2: Model Training
=======================
Fine-tunes a pretrained ResNet-50 on the MALIMG dataset.

The key idea: ResNet was trained on photos of cats, cars, etc. — but the
low-level features it learned (edges, textures, repeating patterns) turn out
to be just as useful for recognizing structure in malware binary images.
So instead of training from scratch (slow, needs lots of data), we *fine-tune*:
keep most of ResNet's weights frozen and only retrain the final layers.

TWO-STAGE TRAINING STRATEGY (standard best practice):
  Stage 1 — Train only the new classification head (5 epochs).
             The pretrained backbone stays frozen. This warms up the head
             before we start tugging on the whole network.
  Stage 2 — Unfreeze everything and train at a low learning rate (15 epochs).
             The backbone adapts gently to malware images.

HOW TO RUN:
  pip install torch torchvision tqdm
  python 2_train.py

  # To use a GPU (much faster, recommended on Colab or a lab machine):
  # The script auto-detects CUDA — no changes needed.

OUTPUT:
  best_model.pth    ← saved whenever validation accuracy improves
  training_log.csv  ← loss + accuracy per epoch (import into Excel/Sheets)
"""

import csv
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms
from tqdm import tqdm

# ── Config ────────────────────────────────────────────────────────────────────

DATA_DIR    = Path("malimg")   # root folder after unzipping the Kaggle dataset
CHECKPOINT  = Path("best_model.pth")
LOG_FILE    = Path("training_log.csv")

BATCH_SIZE  = 32
NUM_WORKERS = 4       # parallel data loading; set to 0 on Windows if you get errors
LR_HEAD     = 1e-3    # learning rate for stage 1 (head only)
LR_FULL     = 1e-4    # learning rate for stage 2 (full network)
EPOCHS_S1   = 5       # stage 1 epochs
EPOCHS_S2   = 15      # stage 2 epochs
SEED        = 42

# ── Device ────────────────────────────────────────────────────────────────────

torch.manual_seed(SEED)
DEVICE = (
    "cuda"  if torch.cuda.is_available()  else
    "mps"   if torch.backends.mps.is_available() else   # Apple Silicon
    "cpu"
)
print(f"Using device: {DEVICE}")

# ── Data transforms ───────────────────────────────────────────────────────────
# ImageNet normalization is used because ResNet's pretrained weights
# expect inputs in this exact range. Always use these values when fine-tuning.

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([
    transforms.Resize((224, 224)),               # ensure correct input size
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

eval_transforms = transforms.Compose([
    transforms.Resize((224, 224)),               # ensure correct input size
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# ── Datasets & loaders ────────────────────────────────────────────────────────
# ImageFolder automatically infers class labels from subfolder names.
# e.g. data/train/Adialer.C/*.png → label "Adialer.C"

train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transforms)
val_dataset   = datasets.ImageFolder(DATA_DIR / "val",   transform=eval_transforms)
test_dataset  = datasets.ImageFolder(DATA_DIR / "test",  transform=eval_transforms)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=NUM_WORKERS, pin_memory=True)
val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)
test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=NUM_WORKERS, pin_memory=True)

NUM_CLASSES = len(train_dataset.classes)
print(f"Classes ({NUM_CLASSES}): {train_dataset.classes}\n")

# ── Baseline ──────────────────────────────────────────────────────────────────

def evaluate_majority_baseline():
    """
    Majority-class baseline: always predict the single most frequent class
    in the training set, regardless of the input.

    This is the simplest possible 'model' and sets a floor that any real
    classifier should comfortably beat. Reporting it is required by the rubric
    and gives context for what the CNN accuracy actually means.

    For a balanced dataset, this would be ~1/num_classes (~4% for 25 classes).
    MALIMG is somewhat imbalanced, so the baseline will be a bit higher.
    """
    label_counts = Counter(train_dataset.targets)
    majority_class_idx = label_counts.most_common(1)[0][0]
    majority_class_name = train_dataset.classes[majority_class_idx]
    majority_count = label_counts[majority_class_idx]
    train_total = len(train_dataset)

    # Apply to val and test sets: always predict majority_class_idx
    val_preds  = [majority_class_idx] * len(val_dataset)
    test_preds = [majority_class_idx] * len(test_dataset)

    val_correct  = sum(1 for t in val_dataset.targets  if t == majority_class_idx)
    test_correct = sum(1 for t in test_dataset.targets if t == majority_class_idx)

    val_acc  = val_correct  / len(val_dataset)
    test_acc = test_correct / len(test_dataset)

    print("\n" + "=" * 55)
    print("MAJORITY-CLASS BASELINE")
    print("=" * 55)
    print(f"  Most frequent class in train : '{majority_class_name}'")
    print(f"  Train frequency              : {majority_count}/{train_total} "
          f"({majority_count/train_total:.1%})")
    print(f"  Baseline val  accuracy       : {val_acc:.4f}  ({val_acc*100:.2f}%)")
    print(f"  Baseline test accuracy       : {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print("=" * 55)
    print("  (The fine-tuned ResNet should beat this by a wide margin.)")
    print("=" * 55 + "\n")

    return {"majority_class": majority_class_name,
            "baseline_val_acc": val_acc,
            "baseline_test_acc": test_acc}


# ── Model ─────────────────────────────────────────────────────────────────────

def build_model(num_classes: int) -> nn.Module:
    """Load pretrained ResNet-50 and replace the final fully-connected layer."""
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)

    # Freeze all layers — we'll selectively unfreeze in stage 2
    for param in model.parameters():
        param.requires_grad = False

    # Replace the final layer. ResNet-50's fc layer is (2048 → 1000) for ImageNet.
    # We swap it for (2048 → num_classes). This new layer starts with requires_grad=True.
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),              # regularization to reduce overfitting
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes),    # final output: one score per malware family
    )
    return model

# ── Training loop ─────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimizer, is_train: bool, desc: str):
    """Run one epoch of training or evaluation. Returns (avg_loss, accuracy)."""
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images, labels = images.to(DEVICE), labels.to(DEVICE)

            outputs = model(images)                  # forward pass
            loss    = criterion(outputs, labels)     # compute loss

            if is_train:
                optimizer.zero_grad()                # clear old gradients
                loss.backward()                      # compute new gradients
                optimizer.step()                     # update weights

            total_loss += loss.item() * images.size(0)
            preds       = outputs.argmax(dim=1)
            correct    += (preds == labels).sum().item()
            total      += labels.size(0)

    return total_loss / total, correct / total


def train(model, stage: int, epochs: int, lr: float, log_writer):
    """Run a training stage."""
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr, weight_decay=1e-4
    )
    # Cosine annealing: smoothly decays the learning rate over the stage
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_acc  = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, optimizer,
            is_train=True, desc=f"S{stage} E{epoch}/{epochs} train"
        )
        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, optimizer=None,
            is_train=False, desc=f"S{stage} E{epoch}/{epochs} val  "
        )
        scheduler.step()

        elapsed = time.time() - t0
        print(
            f"Stage {stage} | Epoch {epoch:02d}/{epochs} | "
            f"train loss {train_loss:.4f} acc {train_acc:.3f} | "
            f"val loss {val_loss:.4f} acc {val_acc:.3f} | "
            f"{elapsed:.1f}s"
        )

        # Save checkpoint whenever validation accuracy improves
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT)
            print(f"  ✓ New best val accuracy: {val_acc:.4f} — checkpoint saved.")

        log_writer.writerow({
            "stage": stage, "epoch": epoch,
            "train_loss": round(train_loss, 5), "train_acc": round(train_acc, 5),
            "val_loss": round(val_loss, 5),   "val_acc": round(val_acc, 5),
        })

    return best_val_acc


# ── Evaluation ────────────────────────────────────────────────────────────────

def evaluate_test_set(model, baseline: dict):
    """
    Load the best checkpoint and report full evaluation metrics on the test set:
      - Accuracy
      - Macro-averaged precision, recall, F1
      - Per-class breakdown (classification_report)
      - Inference throughput (images/sec)

    We report macro-averaged metrics (unweighted mean across classes) rather
    than weighted averages because MALIMG is somewhat imbalanced — macro
    metrics give equal weight to each family regardless of how many samples it has.
    """
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()

    classes   = test_dataset.classes
    criterion = nn.CrossEntropyLoss()

    all_preds, all_labels = [], []
    total_loss, total = 0.0, 0

    # Time the full test-set inference pass for throughput reporting
    t_start = time.time()
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Final test eval", leave=False):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            total += labels.size(0)
    elapsed = time.time() - t_start

    # ── Metrics ───────────────────────────────────────────────────────────────
    test_acc       = sum(p == l for p, l in zip(all_preds, all_labels)) / total
    test_loss      = total_loss / total
    macro_prec     = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_rec      = recall_score   (all_labels, all_preds, average="macro", zero_division=0)
    macro_f1       = f1_score       (all_labels, all_preds, average="macro", zero_division=0)
    throughput     = total / elapsed   # images per second

    print(f"\n{'=' * 55}")
    print("FINAL TEST SET EVALUATION")
    print(f"{'=' * 55}")
    print(f"  Majority-class baseline acc : {baseline['baseline_test_acc']:.4f} "
          f"({baseline['baseline_test_acc']*100:.2f}%)")
    print(f"  ResNet-50 test accuracy     : {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"  Test loss                   : {test_loss:.4f}")
    print(f"  Macro precision             : {macro_prec:.4f}")
    print(f"  Macro recall                : {macro_rec:.4f}")
    print(f"  Macro F1                    : {macro_f1:.4f}")
    print(f"  Inference throughput        : {throughput:.1f} images/sec")
    print(f"  Improvement over baseline   : "
          f"+{(test_acc - baseline['baseline_test_acc'])*100:.2f} pp")
    print(f"{'=' * 55}\n")

    print("Per-class breakdown:")
    print(classification_report(all_labels, all_preds, target_names=classes, digits=3))

    # Save a summary CSV for the README evaluation table
    summary = {
        "baseline_test_acc":  round(baseline["baseline_test_acc"], 4),
        "resnet50_test_acc":  round(test_acc, 4),
        "macro_precision":    round(macro_prec, 4),
        "macro_recall":       round(macro_rec, 4),
        "macro_f1":           round(macro_f1, 4),
        "throughput_img_sec": round(throughput, 1),
    }
    with open("eval_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary.keys())
        w.writeheader()
        w.writerow(summary)
    print("Evaluation summary saved to eval_summary.csv")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # ── Step 0: Majority-class baseline ───────────────────────────────────────
    # Run this before any training so the comparison is honest.
    baseline = evaluate_majority_baseline()

    model = build_model(NUM_CLASSES).to(DEVICE)

    log_fields = ["stage", "epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
    with open(LOG_FILE, "w", newline="") as f:
        log_writer = csv.DictWriter(f, fieldnames=log_fields)
        log_writer.writeheader()

        # Stage 1: train only the new head (backbone frozen)
        print("\n── Stage 1: Training classification head (backbone frozen) ──")
        train(model, stage=1, epochs=EPOCHS_S1, lr=LR_HEAD, log_writer=log_writer)

        # Stage 2: unfreeze everything and fine-tune at a lower LR
        print("\n── Stage 2: Fine-tuning full network ──")
        for param in model.parameters():
            param.requires_grad = True
        train(model, stage=2, epochs=EPOCHS_S2, lr=LR_FULL, log_writer=log_writer)

    # Final evaluation on held-out test set (includes full metrics + baseline comparison)
    evaluate_test_set(model, baseline)
    print(f"Training log saved to: {LOG_FILE}")


if __name__ == "__main__":
    main()