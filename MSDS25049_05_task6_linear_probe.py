# ============================================================
# MSDS25049_05_task6_linear_probe.py
# Task 6: Linear Probe Evaluation
#   Experiment A: Random frozen encoder + Linear(512->10)
#   Experiment B: SimCLR frozen encoder + Linear(512->10)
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
# LINEAR PROBE TRAINER
# FIX 1: save best val model
# FIX 2: accuracy in percentage
# FIX 3: save encoder + classifier
# =====================================

def run_linear_probe(encoder, encoder_state, experiment_name):

    # freeze encoder — no gradients updated
    for param in encoder.parameters():
        param.requires_grad = False

    encoder.eval()

    classifier = nn.Linear(512, 10).to(device)

    optimizer = optim.Adam(
        classifier.parameters(), lr=LR
    )

    criterion = nn.CrossEntropyLoss()

    train_accs = []
    val_accs   = []

    # FIX 1: track best val accuracy
    best_val_acc     = 0.0
    best_classifier  = None

    print(f"\n {experiment_name} ")

    for epoch in range(1, EPOCHS + 1):

        # ── train ──
        classifier.train()
        correct = 0
        total   = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                features = encoder(images)

            outputs = classifier(features)
            loss    = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            correct += (outputs.argmax(1) == labels).sum().item()
            total   += labels.size(0)

        # FIX 2: store as percentage
        train_acc = (correct / total) * 100
        train_accs.append(train_acc)

        # ── validate ──
        classifier.eval()
        correct = 0
        total   = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                features = encoder(images)
                outputs  = classifier(features)

                correct += (outputs.argmax(1) == labels).sum().item()
                total   += labels.size(0)

        # FIX 2: store as percentage
        val_acc = (correct / total) * 100
        val_accs.append(val_acc)

        # FIX 1: save best val model
        if val_acc > best_val_acc:
            best_val_acc    = val_acc
            best_classifier = copy.deepcopy(classifier.state_dict())

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Acc: {train_acc:.2f}% | "
            f"Val Acc: {val_acc:.2f}%"
        )

    # load best classifier weights
    classifier.load_state_dict(best_classifier)

    # ── test ──
    classifier.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images   = images.to(device)
            features = encoder(images)
            outputs  = classifier(features)

            all_preds.extend(outputs.argmax(1).cpu().tolist())
            all_labels.extend(labels.tolist())

    test_acc = accuracy_score(all_labels, all_preds)

    print(
        f"\n{experiment_name} | "
        f"Best Val: {best_val_acc:.2f}% | "
        f"Test Acc: {test_acc*100:.2f}%"
    )

    return train_accs, val_accs, test_acc, classifier, encoder_state

# ============================================================
# EXPERIMENT A — RANDOM FROZEN ENCODER
# ============================================================

print("\n" + "="*55)
print("EXPERIMENT A: Random Frozen Encoder")
print("="*55)

random_encoder = build_encoder().to(device)

(
    random_train_accs,
    random_val_accs,
    random_test_acc,
    random_classifier,
    random_enc_state
) = run_linear_probe(
    random_encoder,
    random_encoder.state_dict(),
    "Experiment A: Random Encoder"
)

# ============================================================
# EXPERIMENT B — SIMCLR FROZEN ENCODER
# ============================================================

print("\n" + "="*55)
print("EXPERIMENT B: SimCLR Frozen Encoder")
print("="*55)

simclr_encoder = build_encoder().to(device)

simclr_encoder.load_state_dict(
    torch.load(SIMCLR_ENCODER_PATH, map_location=device)
)

(
    simclr_train_accs,
    simclr_val_accs,
    simclr_test_acc,
    simclr_classifier,
    simclr_enc_state
) = run_linear_probe(
    simclr_encoder,
    simclr_encoder.state_dict(),
    "Experiment B: SimCLR Encoder"
)

# =====================================
# SAVE LINEAR PROBE MODEL
# FIX 3: save encoder + classifier together
# =====================================

torch.save(
    {
        "encoder":    simclr_enc_state,
        "classifier": simclr_classifier.state_dict()
    },
    "models/linear_probe.pt"
)

print("\nSaved → models/linear_probe.pt")

# =====================================
# ACCURACY PLOT  →  graphs/linear_probe_accuracy.png
# FIX 2: y-axis in percentage
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, EPOCHS + 1),
    random_val_accs,
    label="Random Encoder (Val Acc)",
    linewidth=2
)

plt.plot(
    range(1, EPOCHS + 1),
    simclr_val_accs,
    label="SimCLR Encoder (Val Acc)",
    linewidth=2
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")          # FIX 2
plt.title("Linear Probe — Validation Accuracy Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("graphs/linear_probe_accuracy.png")
plt.close()

print("Saved → graphs/linear_probe_accuracy.png")

# =====================================
# FINAL SUMMARY
# FIX 4: print values for metrics.json
# =====================================

print("\n" + "="*55)
print("FINAL RESULTS — Task 6")
print("="*55)

print(
    f"{'Random frozen encoder + linear probe':<42} "
    f"{random_test_acc*100:.2f}%"
)

print(
    f"{'SimCLR frozen encoder + linear probe':<42} "
    f"{simclr_test_acc*100:.2f}%"
)

print("\n======================================")
print("NOTE FOR metrics.json")
print("======================================")
print(f"random_linear_probe_test_acc : {random_test_acc:.4f}")
print(f"simclr_linear_probe_test_acc : {simclr_test_acc:.4f}")