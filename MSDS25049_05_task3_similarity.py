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
