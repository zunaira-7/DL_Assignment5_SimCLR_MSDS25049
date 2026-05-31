# ============================================================
# MSDS25049_05_task7_finetune.py
# Task 7: Fine-tuning the SimCLR Encoder
# - Load SimCLR pretrained encoder
# - Attach Linear(512->10) classification head
# - Train full model end-to-end on 10% labeled data
# ============================================================

import os
import copy
import random
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import resnet18
from sklearn.metrics import accuracy_score

# =====================================
# RANDOM SEED
# =====================================

SEED = 2026

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

# =====================================
# DEVICE
# =====================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# =====================================
# SETTINGS
# =====================================

EPOCHS = 20
LR     = 3e-4
BATCH  = 64

# =====================================
# OUTPUT FOLDERS
# =====================================

os.makedirs("graphs",  exist_ok=True)
os.makedirs("models",  exist_ok=True)
os.makedirs("results", exist_ok=True)

# =====================================
# PATHS
# =====================================

DATA_PATH = (
    "/kaggle/input/datasets/"
    "zunaira7/dataset22/data"
)

SPLIT_PATH = (
    "/kaggle/input/datasets/"
    "zunaira7/dataset22/splits"
)

SIMCLR_ENCODER_PATH = "models/simclr_encoder.pt"

# =====================================
# TRANSFORMS
# =====================================

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )
])

# =====================================
# LOAD INDICES
# =====================================

def load_indices(path):
    indices = []
    with open(path, "r") as file:
        for line in file:
            indices.append(int(line.strip()))
    return indices

train_idx = load_indices(f"{SPLIT_PATH}/train_labeled_10percent.txt")
val_idx   = load_indices(f"{SPLIT_PATH}/val.txt")
test_idx  = load_indices(f"{SPLIT_PATH}/test.txt")

# =====================================
# DATASETS
# =====================================

full_train_aug  = torchvision.datasets.CIFAR10(
    root=DATA_PATH, train=True,
    download=False, transform=train_transform
)

full_train_eval = torchvision.datasets.CIFAR10(
    root=DATA_PATH, train=True,
    download=False, transform=eval_transform
)

full_test = torchvision.datasets.CIFAR10(
    root=DATA_PATH, train=False,
    download=False, transform=eval_transform
)

train_set = Subset(full_train_aug,  train_idx)
val_set   = Subset(full_train_eval, val_idx)
test_set  = Subset(full_test,       test_idx)

print(f"Train: {len(train_set)} | Val: {len(val_set)} | Test: {len(test_set)}")

train_loader = DataLoader(
    train_set, batch_size=BATCH,
    shuffle=True, num_workers=2, pin_memory=True
)

val_loader = DataLoader(
    val_set, batch_size=BATCH,
    shuffle=False, num_workers=2, pin_memory=True
)

test_loader = DataLoader(
    test_set, batch_size=BATCH,
    shuffle=False, num_workers=2, pin_memory=True
)

# =====================================
# FULL MODEL
# =====================================

class SimCLRFineTuneModel(nn.Module):

    def __init__(self, encoder, num_classes=10):
        super().__init__()
        self.encoder    = encoder
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.encoder(x)
        logits   = self.classifier(features)
        return logits

# =====================================
# ENCODER BUILDER
# =====================================

def build_encoder():

    encoder = resnet18(weights=None)

    encoder.conv1 = nn.Conv2d(
        3, 64, kernel_size=3,
        stride=1, padding=1, bias=False
    )

    encoder.maxpool = nn.Identity()

    encoder.fc = nn.Identity()

    return encoder

# =====================================
# TRAINING FUNCTION
# Fix 1: track train_accs too
# Fix 2: return best_weights directly
# =====================================

def run_finetuning(model, experiment_name):

    # all parameters trainable — encoder + classifier
    optimizer = optim.Adam(model.parameters(), lr=LR)

    criterion = nn.CrossEntropyLoss()

    # Fix 1: track both
    train_accs   = []
    val_accs     = []

    best_val_acc = 0.0
    best_weights = None

    print(f"\n{experiment_name}")

    for epoch in range(1, EPOCHS + 1):

        # ── train ──
        model.train()
        correct = 0
        total   = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss    = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            correct += (outputs.argmax(1) == labels).sum().item()
            total   += labels.size(0)

        train_acc = (correct / total) * 100
        train_accs.append(train_acc)     # Fix 1

        # ── validate ──
        model.eval()
        correct = 0
        total   = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                correct += (outputs.argmax(1) == labels).sum().item()
                total   += labels.size(0)

        val_acc = (correct / total) * 100
        val_accs.append(val_acc)

        # save best weights
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_weights = copy.deepcopy(model.state_dict())

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}%"
        )

    # load best weights for test evaluation
    model.load_state_dict(best_weights)

    # ── test ──
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images  = images.to(device)
            outputs = model(images)

            all_preds.extend(outputs.argmax(1).cpu().tolist())
            all_labels.extend(labels.tolist())

    test_acc = accuracy_score(all_labels, all_preds)

    print(
        f"\n{experiment_name} | "
        f"Best Val: {best_val_acc:.2f}% | "
        f"Test Acc: {test_acc*100:.2f}%"
    )

    # Fix 2: return best_weights
    return train_accs, val_accs, test_acc, best_weights

# ============================================================
# RUN FINE-TUNING
# ============================================================

print("\n" + "="*55)
print("Fine-tuning: SimCLR Pretrained Encoder")
print("="*55)

simclr_encoder = build_encoder()

simclr_encoder.load_state_dict(
    torch.load(SIMCLR_ENCODER_PATH, map_location=device)
)

finetune_model = SimCLRFineTuneModel(
    simclr_encoder, num_classes=10
).to(device)

finetune_train_accs, finetune_val_accs, finetune_test_acc, best_weights = run_finetuning(
    finetune_model,
    "SimCLR Pretrained + Full Fine-tuning"
)

# =====================================
# SAVE FINETUNED MODEL
# Fix 2: save best_weights directly
# =====================================

torch.save(
    best_weights,
    "models/finetuned_model.pt"
)

print("\nSaved → models/finetuned_model.pt")

# =====================================
# ACCURACY PLOT  →  graphs/finetuning_accuracy.png
# Fix 1: plot both train and val curves
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, EPOCHS + 1),
    finetune_train_accs,
    label="Train Accuracy",
    linewidth=2
)

plt.plot(
    range(1, EPOCHS + 1),
    finetune_val_accs,
    label="Val Accuracy",
    linewidth=2
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.title("Fine-tuning — Train vs Validation Accuracy")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("graphs/finetuning_accuracy.png")
plt.close()

print("Saved → graphs/finetuning_accuracy.png")

# =====================================
# FINAL SUMMARY
# =====================================

print("\n" + "="*60)
print("FINAL COMPARISON TABLE — Task 7")
print("="*60)

print(f"{'Experiment':<45} {'Test Accuracy'}")
print("-"*60)
print(f"{'Supervised ResNet-18 (10% labels)':<45} (from Task 1)")
print(f"{'Random frozen encoder + linear probe':<45} (from Task 6)")
print(f"{'SimCLR frozen encoder + linear probe':<45} (from Task 6)")
print(
    f"{'SimCLR pretrained + full fine-tuning':<45} "
    f"{finetune_test_acc*100:.2f}%"
)

print("\n======================================")
print("NOTE FOR metrics.json")
print("======================================")
print(f"simclr_finetune_test_acc : {finetune_test_acc:.4f}")