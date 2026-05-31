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
