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

DATA_DIR = Path("malimg_dataset") # root folder after unzipping the Kaggle dataset
CHECKPOINT = Path("best_model.pth")
LOG_FILE = Path("training_log.csv")

BATCH_SIZE = 32
NUM_WORKERS = 4 # parallel data loading
LR_HEAD = 1e-3 # learning rate for head
LR_FULL = 1e-4 # learning rate for full network
EPOCHS_S1 = 5  # stage 1 epochs
EPOCHS_S2 = 15 # stage 2 epochs
SEED = 42

torch.manual_seed(SEED)
DEVICE = ("cuda"  if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu") # mps = apple silicon
print(f"Using device: {DEVICE}")

# data transformation
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transforms = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.RandomRotation(10), transforms.ColorJitter(brightness=0.2, contrast=0.2), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),])

eval_transforms = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),])

# datasets + loaders
train_dataset = datasets.ImageFolder(DATA_DIR / "train", transform=train_transforms)
val_dataset   = datasets.ImageFolder(DATA_DIR / "val",   transform=eval_transforms)
test_dataset  = datasets.ImageFolder(DATA_DIR / "test",  transform=eval_transforms)

total = len(train_dataset) + len(val_dataset) + len(test_dataset)
print(f'Train: {len(train_dataset):>5} images  ({len(train_dataset)/total*100:.1f}%)')
print(f'Val: {len(val_dataset):>5} images  ({len(val_dataset)/total*100:.1f}%)')
print(f'Test: {len(test_dataset):>5} images  ({len(test_dataset)/total*100:.1f}%)')
print(f'Total: {total:>5} images')

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
val_loader = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
test_loader = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

NUM_CLASSES = len(train_dataset.classes)
print(f"Classes ({NUM_CLASSES}): {train_dataset.classes}\n")

# majority class baseline - 4% for a balanced dataset, malimg is slightly imbalanced so baseline will be higher
def evaluate_majority_baseline():
    label_counts = Counter(train_dataset.targets)
    majority_class_idx = label_counts.most_common(1)[0][0]
    majority_class_name = train_dataset.classes[majority_class_idx]
    majority_count = label_counts[majority_class_idx]
    train_total = len(train_dataset)

    val_preds  = [majority_class_idx] * len(val_dataset)
    test_preds = [majority_class_idx] * len(test_dataset)

    val_correct  = sum(1 for t in val_dataset.targets  if t == majority_class_idx)
    test_correct = sum(1 for t in test_dataset.targets if t == majority_class_idx)

    val_acc  = val_correct  / len(val_dataset)
    test_acc = test_correct / len(test_dataset)

    print(f"Most frequent class in train: '{majority_class_name}'")
    print(f"Train frequency: {majority_count}/{train_total}" f"({majority_count/train_total:.1%})")
    print(f"Baseline val accuracy: {val_acc:.4f}  ({val_acc*100:.2f}%)")
    print(f"Baseline test accuracy: {test_acc:.4f}  ({test_acc*100:.2f}%)")
    return {"majority_class": majority_class_name, "baseline_val_acc": val_acc, "baseline_test_acc": test_acc}


# actual model - freezing all ResNet weights except last layer
def build_model(num_classes: int) -> nn.Module:
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    for param in model.parameters():
        param.requires_grad = False
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),              # regularization to reduce overfitting
        nn.Linear(in_features, 512),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(512, num_classes),    # one score per malware family
    )
    return model

# training loop
def run_epoch(model, loader, criterion, optimizer, is_train: bool, desc: str):
    model.train(is_train)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(is_train):
        for images, labels in tqdm(loader, desc=desc, leave=False):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)                
            loss = criterion(outputs, labels)     
            if is_train:
                optimizer.zero_grad()                
                loss.backward()                      
                optimizer.step()                     
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / total, correct / total


def train(model, stage: int, epochs: int, lr: float, log_writer):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) # cosine annealing
    best_val_acc  = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, is_train=True, desc=f"S{stage} E{epoch}/{epochs} train")
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer=None, is_train=False, desc=f"S{stage} E{epoch}/{epochs} val")
        scheduler.step()
        elapsed = time.time() - t0
        print(f"Stage {stage} | Epoch {epoch:02d}/{epochs} | " f"train loss {train_loss:.4f} acc {train_acc:.3f} | " f"val loss {val_loss:.4f} acc {val_acc:.3f} | " f"{elapsed:.1f}s")

        # save checkpoint when validation accuracy improves
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT)
            print(f"New best val accuracy: {val_acc:.4f}")

        log_writer.writerow({"stage": stage, "epoch": epoch, "train_loss": round(train_loss, 5), "train_acc": round(train_acc, 5), "val_loss": round(val_loss, 5),   "val_acc": round(val_acc, 5),})

    return best_val_acc


# evaluation - accuracy, precision, recall, F1 score, per-class breakdown. Macro so that all classes are weighted equally.

def evaluate_test_set(model, baseline: dict):
    model.load_state_dict(torch.load(CHECKPOINT, map_location=DEVICE))
    model.eval()

    classes = test_dataset.classes
    criterion = nn.CrossEntropyLoss()

    all_preds, all_labels = [], []
    total_loss, total = 0.0, 0

    t_start = time.time()
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Final test eval", leave=False):
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            total += labels.size(0)
    elapsed = time.time() - t_start

    test_acc = sum(p == l for p, l in zip(all_preds, all_labels)) / total
    test_loss = total_loss / total
    macro_prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_rec = recall_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    throughput = total / elapsed   # images per second

    print(f"Majority-class baseline acc: {baseline['baseline_test_acc']:.4f}" f"({baseline['baseline_test_acc']*100:.2f}%)")
    print(f"ResNet-50 test accuracy: {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"Test loss: {test_loss:.4f}")
    print(f"Macro precision: {macro_prec:.4f}")
    print(f"Macro recall: {macro_rec:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")
    print(f"Inference throughput: {throughput:.1f} images/sec")
    print(f"Improvement over baseline: " f"+{(test_acc - baseline['baseline_test_acc'])*100:.2f} pp")

    print("Per-class breakdown:")
    print(classification_report(all_labels, all_preds, target_names=classes, digits=3))

    # summary.csv - stats for evaluation section of README
    summary = {"baseline_test_acc": round(baseline["baseline_test_acc"], 4), "resnet50_test_acc": round(test_acc, 4), "macro_precision": round(macro_prec, 4), "macro_recall": round(macro_rec, 4), "macro_f1": round(macro_f1, 4), "throughput_img_sec": round(throughput, 1),}
    with open("eval_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summary.keys())
        w.writeheader()
        w.writerow(summary)
    print("Evaluation summary saved to eval_summary.csv")

def main():
    baseline = evaluate_majority_baseline()

    model = build_model(NUM_CLASSES).to(DEVICE)

    log_fields = ["stage", "epoch", "train_loss", "train_acc", "val_loss", "val_acc"]
    with open(LOG_FILE, "w", newline="") as f:
        log_writer = csv.DictWriter(f, fieldnames=log_fields)
        log_writer.writeheader()

        print("\n Training classification head (backbone frozen)")
        train(model, stage=1, epochs=EPOCHS_S1, lr=LR_HEAD, log_writer=log_writer)

        print("\n Stage 2: Fine-tuning full network")
        for param in model.parameters():
            param.requires_grad = True
        train(model, stage=2, epochs=EPOCHS_S2, lr=LR_FULL, log_writer=log_writer)

    evaluate_test_set(model, baseline)
    print(f"Training log saved to: {LOG_FILE}")


if __name__ == "__main__":
    main()