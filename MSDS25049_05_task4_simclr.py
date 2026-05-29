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
