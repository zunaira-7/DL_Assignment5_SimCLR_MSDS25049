import os
import random
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import resnet18

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score
)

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
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)

print(
    "Using device:",
    device
)

# =====================================
# OUTPUT FOLDERS
# =====================================

os.makedirs(
    "graphs",
    exist_ok=True
)

os.makedirs(
    "results",
    exist_ok=True
)

os.makedirs(
    "models",
    exist_ok=True
)

# =====================================
# KAGGLE PATHS
# =====================================

DATA_PATH = (
"/kaggle/input/datasets/"
"zunaira7/"
"dataset22/"
"data"
)

SPLIT_PATH = (
"/kaggle/input/datasets/"
"zunaira7/"
"dataset22/"
"splits"
)

# =====================================
# TRANSFORMS
# =====================================

train_transform = transforms.Compose([

    transforms.RandomCrop(
        32,
        padding=4
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4914,0.4822,0.4465),
        std=(0.2470,0.2435,0.2616)
    )

])

eval_transform = transforms.Compose([

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4914,0.4822,0.4465),
        std=(0.2470,0.2435,0.2616)
    )

])

# =====================================
# LOAD DATASETS
# =====================================

full_train_aug = torchvision.datasets.CIFAR10(
    root=DATA_PATH,
    train=True,
    download=False,
    transform=train_transform
)

full_train_eval = torchvision.datasets.CIFAR10(
    root=DATA_PATH,
    train=True,
    download=False,
    transform=eval_transform
)

full_test = torchvision.datasets.CIFAR10(
    root=DATA_PATH,
    train=False,
    download=False,
    transform=eval_transform
)

# =====================================
# LOAD SPLITS
# =====================================

def load_indices(path):

    indices = []

    with open(path,"r") as file:

        for line in file:

            indices.append(
                int(
                    line.strip()
                )
            )

    return indices

train_idx = load_indices(
f"{SPLIT_PATH}/train_labeled_10percent.txt"
)

val_idx = load_indices(
f"{SPLIT_PATH}/val.txt"
)

test_idx = load_indices(
f"{SPLIT_PATH}/test.txt"
)

# =====================================
# SUBSETS
# =====================================

train_data = Subset(
    full_train_aug,
    train_idx
)

val_data = Subset(
    full_train_eval,
    val_idx
)

test_data = Subset(
    full_test,
    test_idx
)

# =====================================
# DATALOADERS
# =====================================

train_loader = DataLoader(
    train_data,
    batch_size=64,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=64,
    shuffle=False
)

test_loader = DataLoader(
    test_data,
    batch_size=64,
    shuffle=False
)

# =====================================
# MODEL
# =====================================

model = resnet18(
    weights=None
)

model.conv1 = nn.Conv2d(
    3,
    64,
    kernel_size=3,
    stride=1,
    padding=1,
    bias=False
)

model.maxpool = nn.Identity()

model.fc = nn.Linear(
    512,
    10
)

model = model.to(device)

# =====================================
# LOSS + OPTIMIZER
# =====================================

criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=3e-4
)

epochs = 20

train_losses = []

val_losses = []

# =====================================
# TRAINING
# =====================================

for epoch in range(epochs):

    model.train()

    running_loss = 0

    total_samples = 0

    for images, labels in train_loader:

        images = images.to(device)

        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(
            outputs,
            labels
        )

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item()
            *
            images.size(0)
        )

        total_samples += images.size(0)

    avg_train_loss = (
        running_loss
        /
        total_samples
    )

    train_losses.append(
        avg_train_loss
    )

    model.eval()

    val_running_loss = 0

    correct = 0

    total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(device)

            labels = labels.to(device)

            outputs = model(
                images
            )

            loss = criterion(
                outputs,
                labels
            )

            val_running_loss += (
                loss.item()
                *
                images.size(0)
            )

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            total += labels.size(0)

            correct += (
                predictions
                ==
                labels
            ).sum().item()

    avg_val_loss = (
        val_running_loss
        /
        total
    )

    val_losses.append(
        avg_val_loss
    )

    val_accuracy = (
        correct
        /
        total
    ) * 100

    print(
f"Epoch {epoch+1}/{epochs} | "
f"Train Loss: {avg_train_loss:.4f} | "
f"Val Loss: {avg_val_loss:.4f} | "
f"Val Acc: {val_accuracy:.2f}%"
    )

# =====================================
# TEST
# =====================================

model.eval()

all_preds = []

all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(
            images
        )

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        all_preds.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

test_accuracy = accuracy_score(
    all_labels,
    all_preds
)

print(
"\nFinal Test Accuracy:",
test_accuracy * 100
)

# =====================================
# SAVE MODEL
# =====================================

torch.save(
    model.state_dict(),
    "models/supervised_model.pt"
)

print(
"Model saved"
)

# =====================================
# LOSS GRAPH
# =====================================

plt.figure(
figsize=(10,5)
)

plt.plot(
train_losses,
label="Train Loss"
)

plt.plot(
val_losses,
label="Validation Loss"
)

plt.xlabel(
"Epoch"
)

plt.ylabel(
"Loss"
)

plt.title(
"Supervised Loss"
)

plt.legend()

plt.tight_layout()

plt.savefig(
"graphs/supervised_loss.png"
)

plt.close()

# =====================================
# CONFUSION MATRIX
# =====================================

cm = confusion_matrix(
all_labels,
all_preds
)

CLASSES = [
"airplane",
"automobile",
"bird",
"cat",
"deer",
"dog",
"frog",
"horse",
"ship",
"truck"
]

plt.figure(
figsize=(10,8)
)

sns.heatmap(
cm,
annot=True,
fmt="d",
xticklabels=CLASSES,
yticklabels=CLASSES,
cmap="Blues"
)

plt.xlabel(
"Predicted"
)

plt.ylabel(
"Actual"
)

plt.title(
f"Supervised Baseline | Test Acc: {test_accuracy*100:.2f}%"
)

plt.xticks(
rotation=45,
ha="right"
)

plt.tight_layout()

plt.savefig(
"results/supervised_confusion_matrix.png",
dpi=150
)

plt.close()

print(
"graphs/supervised_loss.png saved"
)

print(
"results/supervised_confusion_matrix.png saved"
)