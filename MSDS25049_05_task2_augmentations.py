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