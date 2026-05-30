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