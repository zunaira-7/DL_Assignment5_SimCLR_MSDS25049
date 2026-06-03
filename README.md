# Assignment 5: SimCLR — From Supervised to Self-Supervised Learning

**Student:** Zunaira
**Roll Number:** MSDS25049
**Course:** Deep Learning — Spring 2026
**Institution:** Information Technology University (ITU), Lahore

---

## Overview

This assignment implements SimCLR (Simple Framework for Contrastive Learning of Visual Representations) on CIFAR-10. Starting from a supervised baseline trained on only 10% labeled data, we implement self-supervised pretraining using SimCLR and evaluate the learned representations through linear probing and fine-tuning.

---

## Project Structure

```
MSDS25049_Assignment_05/
├── MSDS25049_05_task1_supervised.py        # Task 1: Supervised baseline
├── MSDS25049_05_task2_augmentations.py     # Task 2: Augmentation pipeline
├── MSDS25049_05_task3_similarity.py        # Task 3: Feature similarity before training
├── MSDS25049_05_task4_simclr.py            # Task 4: SimCLR implementation
├── MSDS25049_05_task5_simclr_pretraining.py # Task 5: SimCLR pretraining
├── MSDS25049_05_task5_linear_probe.py      # Task 6: Linear probe evaluation
├── MSDS25049_05_task6_finetune.py          # Task 7: Fine-tuning
├── MSDS25049_05_task8_tsne.py              # Task 8: t-SNE visualization
├── MSDS25049_05_allCode.py                 # All tasks combined
├── splits/
│   ├── train_labeled_10percent.txt
│   ├── train_ssl_unlabeled.txt
│   ├── val.txt
│   └── test.txt
├── models/
│   ├── supervised_model.pt
│   ├── simclr_encoder.pt
│   ├── linear_probe.pt
│   └── finetuned_model.pt
├── graphs/
│   ├── supervised_loss.png
│   ├── simclr_pretraining_loss.png
│   ├── linear_probe_accuracy.png
│   └── finetuning_accuracy.png
├── results/
│   ├── augmentation_examples.png
│   ├── similarity_matrix_before_training.png
│   ├── similarity_matrix_after_training.png
│   ├── supervised_confusion_matrix.png
│   ├── random_encoder_pca_or_tsne.png
│   ├── simclr_encoder_pca_or_tsne.png
│   ├── finetuned_encoder_pca_or_tsne.png
│   ├── metrics.json
│   └── test_predictions.csv
├── requirements.txt
└── README.md
```

---

## Setup and Installation

```bash
pip install -r requirements.txt
```

---

## Dataset

CIFAR-10 dataset with instructor-provided fixed split files:

| Split | File | Size |
|---|---|---|
| Labeled training (10%) | `train_labeled_10percent.txt` | 5,000 images |
| Unlabeled training (SSL) | `train_ssl_unlabeled.txt` | 45,000 images |
| Validation | `val.txt` | 5,000 images |
| Test | `test.txt` | 10,000 images |

---

## How to Run

Run tasks in order on Kaggle GPU:

```bash
# Task 1 — Supervised Baseline
python MSDS25049_05_task1_supervised.py

# Task 2 — Augmentation Visualization
python MSDS25049_05_task2_augmentations.py

# Task 3 — Feature Similarity Before Training
python MSDS25049_05_task3_similarity.py

# Task 4 — SimCLR Implementation
python MSDS25049_05_task4_simclr.py

# Task 5 — SimCLR Pretraining (requires Task 4)
python MSDS25049_05_task5_simclr_pretraining.py

# Task 6 — Linear Probe (requires Task 5)
python MSDS25049_05_task5_linear_probe.py

# Task 7 — Fine-tuning (requires Task 5)
python MSDS25049_05_task6_finetune.py

# Task 8 — t-SNE Visualization (requires Task 5 and Task 7)
python MSDS25049_05_task8_tsne.py
```

Or run everything at once:

```bash
python MSDS25049_05_allCode.py
```

---

## Training Settings

| Setting | Value |
|---|---|
| Dataset | CIFAR-10 |
| Encoder | ResNet-18 modified for CIFAR-10 |
| Batch size | 64 |
| SimCLR epochs | 50 |
| Linear probing epochs | 20 |
| Fine-tuning epochs | 20 |
| Optimizer | Adam |
| Learning rate | 3e-4 |
| Temperature (tau) | 0.5 |
| Projection dimension | 128 |
| Random seed | 2026 |

---

## Results

| Model | Test Accuracy |
|---|---|
| Supervised ResNet-18 (10% labels) | 66.86% |
| Random frozen encoder + linear probe | 25.11% |
| SimCLR frozen encoder + linear probe | 75.37% |
| SimCLR pretrained + full fine-tuning | 82.68% |

---

## Key Observations

- SimCLR linear probe (75.37%) outperforms supervised baseline (66.86%) without using any labels during pretraining
- Fine-tuning on top of SimCLR features achieves 82.68% — a 15.82% improvement over supervised baseline
- After SimCLR training, same-image pair similarity increased while different-image pair similarity dropped to near zero (-0.0136), confirming that the encoder learned meaningful representations

---

## Model Architecture

**Encoder:** ResNet-18 modified for CIFAR-10
- `conv1`: 7×7 stride-2 → 3×3 stride-1, padding=1
- `maxpool`: removed (replaced with Identity)
- Output: 512-dimensional feature vector

**Projection Head** (SimCLR pretraining only):
- Linear(512 → 256) → ReLU → Linear(256 → 128)

**Classification Head** (supervised, linear probe, fine-tuning):
- Linear(512 → 10)


