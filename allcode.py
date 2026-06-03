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

import os
import random
import torch
import torchvision
import matplotlib.pyplot as plt
import numpy as np

from torchvision import transforms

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
# CREATE RESULT FOLDER
# =====================================

os.makedirs(
    "results",
    exist_ok=True
)

# =====================================
# KAGGLE PATH
# =====================================

DATA_PATH = (
"/kaggle/input/datasets/"
"zunaira7/"
"dataset22/"
"data"
)

# =====================================
# SIMCLR AUGMENTATION PIPELINE
# =====================================

simclr_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        size=32,
        scale=(0.2,1.0)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.ColorJitter(
        brightness=0.4,
        contrast=0.4,
        saturation=0.4,
        hue=0.1
    ),

    transforms.RandomGrayscale(
        p=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(
            0.4914,
            0.4822,
            0.4465
        ),

        std=(
            0.2470,
            0.2435,
            0.2616
        )
    )

])

# =====================================
# TWO VIEW TRANSFORM
# =====================================

class TwoViewTransform:

    def __init__(
        self,
        transform
    ):

        self.transform = transform

    def __call__(
        self,
        image
    ):

        view1 = self.transform(
            image
        )

        view2 = self.transform(
            image
        )

        return view1, view2

# =====================================
# LOAD CIFAR10
# =====================================

dataset = torchvision.datasets.CIFAR10(

    root=DATA_PATH,

    train=True,

    download=False

)

two_view_transform = TwoViewTransform(
    simclr_transform
)

# =====================================
# DENORMALIZE FUNCTION
# =====================================

def denormalize(image):

    mean = torch.tensor(
        [0.4914,0.4822,0.4465]
    ).view(
        3,1,1
    )

    std = torch.tensor(
        [0.2470,0.2435,0.2616]
    ).view(
        3,1,1
    )

    image = image * std + mean

    image = torch.clamp(
        image,
        0,
        1
    )

    return image

# =====================================
# VISUALIZATION
# =====================================

fig, axes = plt.subplots(
    10,
    3,
    figsize=(10,25)
)

for i in range(10):

    original_image, label = dataset[i]

    view1, view2 = two_view_transform(
        original_image
    )

    view1 = denormalize(
        view1
    )

    view2 = denormalize(
        view2
    )

    axes[i][0].imshow(
        original_image
    )

    axes[i][1].imshow(
        view1.permute(
            1,
            2,
            0
        )
    )

    axes[i][2].imshow(
        view2.permute(
            1,
            2,
            0
        )
    )

    axes[i][0].set_title(
        "Original"
    )

    axes[i][1].set_title(
        "Augmented View 1"
    )

    axes[i][2].set_title(
        "Augmented View 2"
    )

    axes[i][0].axis(
        "off"
    )

    axes[i][1].axis(
        "off"
    )

    axes[i][2].axis(
        "off"
    )

plt.tight_layout()

plt.savefig(
    "results/augmentation_examples.png",
    dpi=300
)

plt.close()

print(
"augmentation_examples.png saved"
)

# ============================================================
# MSDS25049_05_task3_similarity.py
# Task 3: Feature Similarity Before Training
# Purpose: Pass images through UNTRAINED encoder and compute
#          cosine similarity between same and different image pairs
# ============================================================

import os
import random
import torch
import torchvision
import torch.nn as nn
import numpy as np

from torch.utils.data import (
    Dataset,
    DataLoader,
    Subset
)

from torchvision import transforms
from torchvision.models import resnet18
from torch.nn.functional import cosine_similarity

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
# SIMCLR AUGMENTATION
# =====================================

simclr_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        size=32,
        scale=(0.2,1.0)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.ColorJitter(
        brightness=0.4,
        contrast=0.4,
        saturation=0.4,
        hue=0.1
    ),

    transforms.RandomGrayscale(
        p=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )

])

# =====================================
# TWO VIEW TRANSFORM
# =====================================

class TwoViewTransform:

    def __init__(
        self,
        transform
    ):

        self.transform = transform

    def __call__(
        self,
        image
    ):

        view1 = self.transform(image)

        view2 = self.transform(image)

        return view1, view2

# =====================================
# SSL DATASET
# =====================================

class SSLDataset(Dataset):

    def __init__(
        self,
        dataset,
        transform
    ):

        self.dataset = dataset

        self.transform = transform

    def __len__(self):

        return len(self.dataset)

    def __getitem__(
        self,
        index
    ):

        image, _ = self.dataset[index]

        view1, view2 = self.transform(image)

        return view1, view2

# =====================================
# LOAD INDICES
# =====================================

def load_indices(path):

    indices = []

    with open(path, "r") as file:

        for line in file:

            indices.append(
                int(line.strip())
            )

    return indices

ssl_indices = load_indices(
    f"{SPLIT_PATH}/train_ssl_unlabeled.txt"
)

# =====================================
# LOAD DATASET
# =====================================

base_dataset = torchvision.datasets.CIFAR10(

    root=DATA_PATH,

    train=True,

    download=False

)

ssl_subset = Subset(
    base_dataset,
    ssl_indices
)

ssl_dataset = SSLDataset(

    ssl_subset,

    TwoViewTransform(simclr_transform)

)

loader = DataLoader(

    ssl_dataset,

    batch_size=8,

    shuffle=True

)

# =====================================
# UNTRAINED ENCODER (random weights)
# =====================================

encoder = resnet18(weights=None)

encoder.conv1 = nn.Conv2d(

    3,

    64,

    kernel_size=3,

    stride=1,

    padding=1,

    bias=False

)

encoder.maxpool = nn.Identity()

encoder.fc = nn.Identity()

encoder = encoder.to(device)

# =====================================
# GET ONE BATCH
# =====================================

view1, view2 = next(iter(loader))

view1 = view1.to(device)

view2 = view2.to(device)

# =====================================
# FORWARD PASS (no_grad — just feature extraction)
# =====================================

with torch.no_grad():

    h1 = encoder(view1)

    h2 = encoder(view2)

batch_size = h1.shape[0]

# =====================================
# SAME IMAGE SIMILARITY
# =====================================

same_scores = []

for i in range(batch_size):

    score = cosine_similarity(

        h1[i].unsqueeze(0),

        h2[i].unsqueeze(0)

    ).item()

    same_scores.append(score)

# =====================================
# DIFFERENT IMAGE SIMILARITY
# =====================================

different_scores = []

for i in range(batch_size - 1):

    score = cosine_similarity(

        h1[i].unsqueeze(0),

        h2[i+1].unsqueeze(0)

    ).item()

    different_scores.append(score)

# =====================================
# PRINT RESULTS
# =====================================

print(
    "\n── Task 3: Feature Similarity Before Training"
)

print(
    f"{'Pair Type':<40} {'Avg Cosine Similarity'}"
)

print(
    f"{'Same image, two augmented views':<40} "
    f"{np.mean(same_scores):.4f}"
)

print(
    f"{'Different images':<40} "
    f"{np.mean(different_scores):.4f}"
)

print(
    "\nNote: Values are similar because the encoder"
    " is untrained it cannot yet distinguish"
    " same vs different image pairs."
)

# ============================================================
# MSDS25049_05_task4_simclr.py
# Task 4: SimCLR Implementation
#   4.1 - Encoder + Projection Head
#   4.2 - Positive and Negative Pairs
#   4.3 - Similarity Matrix
#   4.4 - NT-Xent Loss
# ============================================================

import os
import random
import torch
import torchvision
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from torch.utils.data import (
    Dataset,
    DataLoader,
    Subset
)

from torchvision import transforms
from torchvision.models import resnet18
from torch.nn.functional import cosine_similarity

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
# OUTPUT FOLDER
# =====================================

os.makedirs(
    "results",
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
# SIMCLR AUGMENTATION
# =====================================

simclr_transform = transforms.Compose([

    transforms.RandomResizedCrop(
        size=32,
        scale=(0.2,1.0)
    ),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.ColorJitter(
        brightness=0.4,
        contrast=0.4,
        saturation=0.4,
        hue=0.1
    ),

    transforms.RandomGrayscale(
        p=0.2
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )

])

# =====================================
# TASK 4.1 — TWO VIEW TRANSFORM
# =====================================

class TwoViewTransform:

    def __init__(
        self,
        transform
    ):

        self.transform = transform

    def __call__(
        self,
        image
    ):

        view1 = self.transform(image)

        view2 = self.transform(image)

        return view1, view2

# =====================================
# TASK 4.1 — SSL DATASET
# =====================================

class SSLDataset(Dataset):

    def __init__(
        self,
        dataset,
        transform
    ):

        self.dataset = dataset

        self.transform = transform

    def __len__(self):

        return len(self.dataset)

    def __getitem__(
        self,
        index
    ):

        image, _ = self.dataset[index]

        view1, view2 = self.transform(image)

        return view1, view2

# =====================================
# LOAD INDICES
# =====================================

def load_indices(path):

    indices = []

    with open(path, "r") as file:

        for line in file:

            indices.append(
                int(line.strip())
            )

    return indices

ssl_indices = load_indices(
    f"{SPLIT_PATH}/train_ssl_unlabeled.txt"
)

# =====================================
# LOAD DATASET
# small batch=8 for visualization only
# =====================================

base_dataset = torchvision.datasets.CIFAR10(

    root=DATA_PATH,

    train=True,

    download=False

)

ssl_subset = Subset(
    base_dataset,
    ssl_indices
)

ssl_dataset = SSLDataset(

    ssl_subset,

    TwoViewTransform(simclr_transform)

)

loader = DataLoader(

    ssl_dataset,

    batch_size=8,

    shuffle=True

)

# =====================================
# TASK 4.1 — ENCODER
# =====================================

encoder = resnet18(weights=None)

encoder.conv1 = nn.Conv2d(

    3,

    64,

    kernel_size=3,

    stride=1,

    padding=1,

    bias=False

)

encoder.maxpool = nn.Identity()

encoder.fc = nn.Identity()

encoder = encoder.to(device)

# =====================================
# TASK 4.1 — PROJECTION HEAD
# =====================================

projection_head = nn.Sequential(

    nn.Linear(512, 256),

    nn.ReLU(),

    nn.Linear(256, 128)

)

projection_head = projection_head.to(device)

print("\nEncoder and Projection Head defined.")

# =====================================
# GET ONE SMALL BATCH
# =====================================

view1, view2 = next(iter(loader))

view1 = view1.to(device)

view2 = view2.to(device)

# =====================================
# FORWARD PASS
# =====================================

with torch.no_grad():

    h1 = encoder(view1)

    h2 = encoder(view2)

    z1 = projection_head(h1)

    z2 = projection_head(h2)

batch_size = z1.shape[0]

# =====================================
# TASK 4.2 — POSITIVE & NEGATIVE PAIRS
# =====================================

positive_pairs = []

for i in range(batch_size):

    positive_pairs.append(
        (i, i + batch_size)
    )

    positive_pairs.append(
        (i + batch_size, i)
    )

print(
    "\n Task 4.2: Positive Pairs Table"
)

print(
    f"{'Original':<12} {'View1 Idx':<12} {'View2 Idx':<12} {'Positive Pair'}"
)

for i in range(batch_size):

    print(
        f"image {i:<6} {i:<12} {i+batch_size:<12} yes"
    )

print(
    "\nAll other pairs are negative pairs."
)

# =====================================
# TASK 4.3 — NORMALIZE + SIMILARITY MATRIX
# =====================================

feature_vectors = torch.cat([z1, z2], dim=0)

feature_vectors_norm = nn.functional.normalize(
    feature_vectors,
    dim=1
)

similarity_matrix = torch.matmul(
    feature_vectors_norm,
    feature_vectors_norm.T
)

similarity_numpy = (
    similarity_matrix
    .cpu()
    .detach()
    .numpy()
)

# same image similarity
same_scores = []

for i in range(batch_size):

    score = cosine_similarity(

        z1[i].unsqueeze(0),

        z2[i].unsqueeze(0)

    ).item()

    same_scores.append(score)

# different image similarity
different_scores = []

for i in range(batch_size - 1):

    score = cosine_similarity(

        z1[i].unsqueeze(0),

        z2[i+1].unsqueeze(0)

    ).item()

    different_scores.append(score)

print(
    "\n Task 4.3: Similarity Scores"
)

print(
    "Average Same Image Similarity    :",
    round(np.mean(same_scores), 4)
)

print(
    "Average Different Image Similarity:",
    round(np.mean(different_scores), 4)
)

# save heatmap
plt.figure(figsize=(10,8))

sns.heatmap(
    similarity_numpy,
    cmap="viridis"
)

plt.title("Similarity Matrix Before Training")

plt.tight_layout()

plt.savefig(
    "results/similarity_matrix_before_training.png"
)

plt.close()

print(
    "Saved → results/similarity_matrix_before_training.png"
)

# =====================================
# TASK 4.4 — NT-XENT LOSS
# =====================================

tau = 0.5

sim_tensor = similarity_matrix

exp_sim = torch.exp(sim_tensor / tau)

mask = torch.eye(
    2 * batch_size,
    device=device
).bool()

exp_sim_masked = exp_sim.masked_fill(mask, 0)

losses = []

for i, j in positive_pairs:

    numerator = torch.exp(
        sim_tensor[i, j] / tau
    )

    denominator = torch.sum(
        exp_sim_masked[i]
    )

    loss = -torch.log(
        numerator / denominator
    )

    losses.append(loss)

nt_xent_loss = torch.mean(
    torch.stack(losses)
)

print(
    "\n Task 4.4: NT-Xent Loss"
)

print(
    f"NT-Xent Loss (before training): {nt_xent_loss.item():.4f}"
)

print("\nTask 4 Complete.")
print("Output → results/similarity_matrix_before_training.png")

# ============================================================
# MSDS25049_05_task5_simclr_pretraining.py
# Task 5: SimCLR Pretraining
# ============================================================

import os
import random
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from torchvision.models import resnet18
from torch.nn.functional import cosine_similarity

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

BATCH_SIZE     = 64
SIMCLR_EPOCHS  = 50
LEARNING_RATE  = 3e-4
TEMPERATURE    = 0.5

# =====================================
# OUTPUT FOLDERS
# =====================================

os.makedirs("graphs",  exist_ok=True)
os.makedirs("results", exist_ok=True)
os.makedirs("models",  exist_ok=True)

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

# =====================================
# SIMCLR AUGMENTATION
# =====================================

simclr_transform = transforms.Compose([

    transforms.RandomResizedCrop(size=32, scale=(0.2, 1.0)),

    transforms.RandomHorizontalFlip(p=0.5),

    transforms.ColorJitter(
        brightness=0.4, contrast=0.4,
        saturation=0.4, hue=0.1
    ),

    transforms.RandomGrayscale(p=0.2),

    transforms.ToTensor(),

    transforms.Normalize(
        mean=(0.4914, 0.4822, 0.4465),
        std=(0.2470, 0.2435, 0.2616)
    )

])

# =====================================
# TWO VIEW TRANSFORM
# =====================================

class ContrastiveViewGenerator:

    def __init__(self, base_transform):
        self.base_transform = base_transform

    def __call__(self, image):
        first_view  = self.base_transform(image)
        second_view = self.base_transform(image)
        return first_view, second_view

# =====================================
# SSL DATASET
# =====================================

class SimCLRDataset(Dataset):

    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform    = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, _ = self.base_dataset[idx]
        first_view, second_view = self.transform(image)
        return first_view, second_view

# =====================================
# LOAD SPLIT
# =====================================

def read_split_indices(path):
    indices = []
    with open(path, "r") as file:
        for row in file:
            indices.append(int(row.strip()))
    return indices

ssl_training_indices = read_split_indices(
    f"{SPLIT_PATH}/train_ssl_unlabeled.txt"
)

# =====================================
# DATASET
# =====================================

cifar_dataset = torchvision.datasets.CIFAR10(
    root=DATA_PATH, train=True, download=False
)

ssl_subset = Subset(cifar_dataset, ssl_training_indices)

ssl_dataset = SimCLRDataset(
    ssl_subset,
    ContrastiveViewGenerator(simclr_transform)
)

ssl_loader = DataLoader(
    ssl_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    drop_last=True,
    num_workers=2,
    pin_memory=True
)

# =====================================
# ENCODER
# =====================================

feature_encoder = resnet18(weights=None)

feature_encoder.conv1 = nn.Conv2d(
    3, 64, kernel_size=3, stride=1, padding=1, bias=False
)

feature_encoder.maxpool = nn.Identity()

feature_encoder.fc = nn.Identity()

feature_encoder = feature_encoder.to(device)

# =====================================
# PROJECTION HEAD
# =====================================

projection_network = nn.Sequential(
    nn.Linear(512, 256),
    nn.ReLU(),
    nn.Linear(256, 128)
)

projection_network = projection_network.to(device)

# =====================================
# NT-XENT LOSS
# =====================================

def nt_xent_loss_function(projected_features, temperature=0.5):

    batch_size = projected_features.shape[0] // 2

    normalized_vectors = nn.functional.normalize(
        projected_features, dim=1
    )

    similarity_scores = torch.matmul(
        normalized_vectors, normalized_vectors.T
    )

    identity_mask = torch.eye(
        2 * batch_size, device=device
    ).bool()

    similarity_scores = similarity_scores.masked_fill(
        identity_mask, -1e9
    )

    total_loss_values = []

    # view1 → view2
    for i in range(batch_size):

        positive_index = i + batch_size

        numerator = torch.exp(
            similarity_scores[i, positive_index] / temperature
        )

        denominator = torch.sum(
            torch.exp(similarity_scores[i] / temperature)
        )

        total_loss_values.append(
            -torch.log(numerator / denominator)
        )

    # view2 → view1
    for i in range(batch_size, 2 * batch_size):

        positive_index = i - batch_size

        numerator = torch.exp(
            similarity_scores[i, positive_index] / temperature
        )

        denominator = torch.sum(
            torch.exp(similarity_scores[i] / temperature)
        )

        total_loss_values.append(
            -torch.log(numerator / denominator)
        )

    return torch.mean(torch.stack(total_loss_values))

# =====================================
# HELPER — compute similarities
# FIX: normalize before cosine similarity
# =====================================

def compute_similarities(proj_a, proj_b):

    # normalize — same space as training
    proj_a_norm = nn.functional.normalize(proj_a, dim=1)
    proj_b_norm = nn.functional.normalize(proj_b, dim=1)

    batch_n = proj_a_norm.shape[0]

    same_scores = []
    for i in range(batch_n):
        score = cosine_similarity(
            proj_a_norm[i].unsqueeze(0),
            proj_b_norm[i].unsqueeze(0)
        ).item()
        same_scores.append(score)

    diff_scores = []
    for i in range(batch_n - 1):
        score = cosine_similarity(
            proj_a_norm[i].unsqueeze(0),
            proj_b_norm[i + 1].unsqueeze(0)
        ).item()
        diff_scores.append(score)

    return np.mean(same_scores), np.mean(diff_scores)

# =====================================
# BEFORE TRAINING SIMILARITY
# =====================================

feature_encoder.eval()
projection_network.eval()

with torch.no_grad():

    batch_view_a, batch_view_b = next(iter(ssl_loader))

    batch_view_a = batch_view_a.to(device)
    batch_view_b = batch_view_b.to(device)

    projected_a = projection_network(feature_encoder(batch_view_a))
    projected_b = projection_network(feature_encoder(batch_view_b))

before_same, before_diff = compute_similarities(
    projected_a, projected_b
)

print(f"\nBefore Training:")
print(f"  Same View Similarity     : {before_same:.4f}")
print(f"  Different Img Similarity : {before_diff:.4f}")

# =====================================
# TRAINING LOOP
# =====================================

optimizer = optim.Adam(
    list(feature_encoder.parameters()) +
    list(projection_network.parameters()),
    lr=LEARNING_RATE
)

epoch_loss_history = []

print("\n SimCLR Pretraining")

for current_epoch in range(SIMCLR_EPOCHS):

    feature_encoder.train()
    projection_network.train()

    running_epoch_loss = 0

    for first_batch, second_batch in ssl_loader:

        first_batch  = first_batch.to(device)
        second_batch = second_batch.to(device)

        projected_first  = projection_network(
            feature_encoder(first_batch)
        )

        projected_second = projection_network(
            feature_encoder(second_batch)
        )

        combined_features = torch.cat(
            [projected_first, projected_second], dim=0
        )

        batch_loss = nt_xent_loss_function(
            combined_features, temperature=TEMPERATURE
        )

        optimizer.zero_grad()
        batch_loss.backward()
        optimizer.step()

        running_epoch_loss += batch_loss.item()

    average_epoch_loss = running_epoch_loss / len(ssl_loader)

    epoch_loss_history.append(average_epoch_loss)

    print(
        f"Epoch {current_epoch+1}/{SIMCLR_EPOCHS}"
        f" | Loss: {average_epoch_loss:.4f}"
    )

# =====================================
# SAVE ENCODER  →  models/simclr_encoder.pt
# =====================================

torch.save(
    feature_encoder.state_dict(),
    "models/simclr_encoder.pt"
)

print("\nSaved → models/simclr_encoder.pt")

# =====================================
# LOSS GRAPH  →  graphs/simclr_pretraining_loss.png
# =====================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, SIMCLR_EPOCHS + 1),
    epoch_loss_history
)

plt.xlabel("Epoch")
plt.ylabel("NT-Xent Loss")
plt.title("SimCLR Pretraining Loss")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig("graphs/simclr_pretraining_loss.png")
plt.close()

print("Saved → graphs/simclr_pretraining_loss.png")

# =====================================
# AFTER TRAINING SIMILARITY
# =====================================

feature_encoder.eval()
projection_network.eval()

with torch.no_grad():

    batch_view_a, batch_view_b = next(iter(ssl_loader))

    batch_view_a = batch_view_a.to(device)
    batch_view_b = batch_view_b.to(device)

    projected_a = projection_network(feature_encoder(batch_view_a))
    projected_b = projection_network(feature_encoder(batch_view_b))

after_same, after_diff = compute_similarities(
    projected_a, projected_b
)

print(f"\nAfter Training:")
print(f"  Same View Similarity     : {after_same:.4f}")
print(f"  Different Img Similarity : {after_diff:.4f}")

# =====================================
# SIMILARITY MATRIX AFTER  →  results/similarity_matrix_after_training.png
# =====================================

merged_vectors = torch.cat([projected_a, projected_b], dim=0)

merged_vectors = nn.functional.normalize(merged_vectors, dim=1)

trained_sim_matrix = torch.matmul(
    merged_vectors, merged_vectors.T
).cpu().detach().numpy()

plt.figure(figsize=(10, 8))

sns.heatmap(trained_sim_matrix, cmap="viridis")

plt.title("Similarity Matrix After Training")
plt.tight_layout()

plt.savefig("results/similarity_matrix_after_training.png")
plt.close()

print("Saved → results/similarity_matrix_after_training.png")

# =====================================
# FINAL SUMMARY
# =====================================

print("\n======================================")
print("SIMILARITY COMPARISON")
print("======================================")
print(f"Same View Similarity     Before : {before_same:.4f}")
print(f"Different Img Similarity Before : {before_diff:.4f}")
print(f"Same View Similarity     After  : {after_same:.4f}")
print(f"Different Img Similarity After  : {after_diff:.4f}")

print("\n======================================")
print("NOTE FOR metrics.json")
print("======================================")
print(f"same_view_similarity_before     : {before_same:.4f}")
print(f"different_image_similarity_before: {before_diff:.4f}")
print(f"same_view_similarity_after      : {after_same:.4f}")
print(f"different_image_similarity_after : {after_diff:.4f}")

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

# ============================================================
# MSDS25049_05_task8_tsne.py
# Task 8: PCA / t-SNE Feature Visualization
# - Extract 512-dim features from 1000 val images (seed=2026)
# - Three encoders: random, SimCLR pretrained, fine-tuned
# - Reduce to 2D using t-SNE
# - Color points by class label
# ============================================================

import os
import random
import torch
import torchvision
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import resnet18
from sklearn.manifold import TSNE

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
# OUTPUT FOLDER
# =====================================

os.makedirs(
    "results",
    exist_ok=True
)

# =====================================
# PATHS
# =====================================

DATA_PATH = (
    r"C:\Users\HP\Desktop\MSDS25049_Assignment_05\data"
)

SPLIT_PATH = (
    r"C:\Users\HP\Desktop\MSDS25049_Assignment_05\splits"
)

SIMCLR_ENCODER_PATH  = "models/simclr_encoder.pt"
FINETUNED_MODEL_PATH = "models/finetuned_model.pt"

# =====================================
# CIFAR-10 CLASS NAMES
# =====================================

CLASSES = [
    'airplane', 'automobile', 'bird',
    'cat',      'deer',       'dog',
    'frog',     'horse',      'ship',
    'truck'
]

# =====================================
# EVAL TRANSFORM
# =====================================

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

            indices.append(
                int(line.strip())
            )

    return indices

# =====================================
# SELECT 1000 VAL IMAGES (fixed seed)
# =====================================

val_indices = load_indices(
    f"{SPLIT_PATH}/val.txt"
)

# use fixed RandomState so same 1000
# images selected every run
rng = np.random.RandomState(SEED)

selected_indices = rng.choice(
    val_indices,
    size=1000,
    replace=False
).tolist()

full_val = torchvision.datasets.CIFAR10(
    root=DATA_PATH,
    train=True,
    download=False,
    transform=eval_transform
)

val_subset = Subset(
    full_val,
    selected_indices
)

val_loader = DataLoader(
    val_subset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

print(
    f"Validation subset: {len(val_subset)} images"
)

# =====================================
# ENCODER BUILDER
# =====================================

def build_encoder():

    encoder = resnet18(weights=None)

    encoder.conv1 = nn.Conv2d(
        3, 64,
        kernel_size=3,
        stride=1,
        padding=1,
        bias=False
    )

    encoder.maxpool = nn.Identity()

    encoder.fc = nn.Identity()

    return encoder

# =====================================
# FINETUNED MODEL CLASS
# needed to load finetuned_model.pt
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
# FEATURE EXTRACTOR
# extracts 512-dim from all 1000 images
# =====================================

def extract_features(encoder):

    encoder.eval()

    all_features = []
    all_labels   = []

    with torch.no_grad():

        for images, labels in val_loader:

            images   = images.to(device)
            features = encoder(images)    # (B, 512)

            all_features.append(
                features.cpu().numpy()
            )

            all_labels.append(
                labels.numpy()
            )

    features_np = np.concatenate(
        all_features, axis=0
    )

    labels_np = np.concatenate(
        all_labels, axis=0
    )

    return features_np, labels_np

# =====================================
# t-SNE PLOT FUNCTION
# =====================================

def save_tsne_plot(
    features,
    labels,
    out_path,
    title
):

    print(
        f"\n  Running t-SNE: {title}"
    )

    coords = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=30,
        random_state=SEED
    ).fit_transform(features)

    fig, ax = plt.subplots(figsize=(8, 7))

    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=labels,
        cmap="tab10",
        s=8,
        alpha=0.75
    )

    cbar = fig.colorbar(
        scatter,
        ax=ax,
        ticks=range(10)
    )

    cbar.ax.set_yticklabels(CLASSES)

    ax.set_title(title, fontsize=13)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(
        f"  Saved → {out_path}"
    )

# ============================================================
# ENCODER 1 — RANDOM UNTRAINED
# ============================================================

print(
    "\n Encoder 1: Random Untrained"
)

random_encoder = build_encoder().to(device)

random_features, labels = extract_features(
    random_encoder
)

save_tsne_plot(
    random_features,
    labels,
    "results/random_encoder_pca_or_tsne.png",
    "t-SNE — Random Encoder (Untrained)"
)

# ============================================================
# ENCODER 2 — SIMCLR PRETRAINED
# ============================================================

print(
    "\n Encoder 2: SimCLR Pretrained"
)

simclr_encoder = build_encoder().to(device)

simclr_encoder.load_state_dict(
    torch.load(
        SIMCLR_ENCODER_PATH,
        map_location=device
    )
)

simclr_features, _ = extract_features(
    simclr_encoder
)

save_tsne_plot(
    simclr_features,
    labels,
    "results/simclr_encoder_pca_or_tsne.png",
    "t-SNE — SimCLR Pretrained Encoder"
)

# ============================================================
# ENCODER 3 — FINE-TUNED
# ============================================================

print(
    "\n Encoder 3: Fine-tuned "
)

ft_encoder = build_encoder().to(device)

ft_model = SimCLRFineTuneModel(
    ft_encoder,
    num_classes=10
).to(device)

ft_model.load_state_dict(
    torch.load(
        FINETUNED_MODEL_PATH,
        map_location=device
    )
)

# extract features from encoder part only
finetuned_features, _ = extract_features(
    ft_model.encoder
)

save_tsne_plot(
    finetuned_features,
    labels,
    "results/finetuned_encoder_pca_or_tsne.png",
    "t-SNE — Fine-tuned Encoder"
)

# =====================================
# SUMMARY
# =====================================

print(
    "\n" + "="*55
)

print(
    "Task 8 Complete"
)

print(
    "="*55
)

print(
    "results/random_encoder_pca_or_tsne.png"
)

print(
    "results/simclr_encoder_pca_or_tsne.png"
)

print(
    "results/finetuned_encoder_pca_or_tsne.png"
)
