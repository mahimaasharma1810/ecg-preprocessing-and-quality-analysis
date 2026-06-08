"""
train_cnn_v2.py
===============
Complete rewrite of the CNN training pipeline that fixes every issue identified
in the original training run. Use this script instead of train_cnn_model.py.

PROBLEMS FIXED vs. original train_cnn_model.py
───────────────────────────────────────────────
PROBLEM 1 — Severe overfitting (val loss ↑ while train loss ↓ from epoch 1)
  Root cause: Only 48 records. CNN memorizes training patients immediately.
  FIX: Data augmentation (Gaussian noise, amplitude scaling, time shift,
       baseline drift, random channel flip). This 4-8x the effective dataset.

PROBLEM 2 — F and Q classes get F1=0.00 (only 2 and 7 test samples)
  Root cause: MIT-BIH has F=803, Q=33 total beats → test set gets <10.
  FIX: Requires prepare_dataset_v2.py (MIT-BIH + INCART combined).
       INCART adds ~4000 F beats and ~800 Q beats.
       If still MIT-BIH only: merge F+Q into a single "rare" class (optional).

PROBLEM 3 — Weighted CE with S=25x amplifies noise from tiny minority
  Root cause: Inverse-frequency weighting creates S/F weights of 25x and 20x.
  FIX: Replace with Focal Loss (γ=2). Focal loss focuses on hard examples
       WITHOUT multiplying gradients by extreme per-class weights.

PROBLEM 4 — No RR context → S class (PAC) looks like N morphologically
  Root cause: PACs and normal beats look nearly identical on the waveform.
              The KEY discriminator is the short preceding RR interval.
  FIX: Add RR feature fusion branch. CNN processes the waveform; a small MLP
       processes 6 RR features; both are concatenated before classification.

PROBLEM 5 — Plain CNN, no residual connections
  Root cause: 3 Conv blocks → gradient vanishes, top-layer features dominate.
  FIX: Replace with 1D Residual CNN (ResNet-style skip connections).

PROBLEM 6 — No stratified train/val split
  Root cause: Random patient assignment to val can give 0 S-class val beats.
  FIX: Stratified patient-wise split that ensures all classes present in val.

PROBLEM 7 — Model saved as best Val F1, but val diverges immediately
  Root cause: If val always diverges, best is always epoch 1 → undertrained.
  FIX: Track both val loss and val F1; use ReduceLROnPlateau on loss,
       save best on F1 only after minimum 5 epochs.

EXPECTED RESULTS (MIT-BIH + INCART combined, prepare_dataset_v2.py):
  N:  F1 ~0.94-0.96
  S:  F1 ~0.50-0.65  (RR context is critical)
  V:  F1 ~0.75-0.85
  F:  F1 ~0.30-0.50  (INCART data essential)
  Q:  F1 ~0.20-0.40  (tiny class, always difficult)
  Overall Macro F1: ~0.60-0.70  (vs. 0.27 in original)

IMPORTANT: Even a Macro F1 of 0.65 on MIT-BIH does NOT guarantee the same
on your wearable patch ECG. Domain shift (lead, sampling rate, device noise)
will reduce performance. This is a screening tool only.

PowerShell usage:
    # Recommended: prepare_dataset_v2.py data first (MIT-BIH + INCART)
    python train_cnn_v2.py

    # Explicit paths and options:
    python train_cnn_v2.py --data_dir data/processed_v2 --out_dir models --epochs 60

    # Mit-BIH only (less accurate, faster):
    python train_cnn_v2.py --data_dir data/processed --out_dir models

    # More aggressive augmentation:
    python train_cnn_v2.py --augment_factor 6 --epochs 80
"""

import os
import sys
import json
import argparse
import warnings
import datetime
import numpy as np
from collections import Counter

warnings.filterwarnings("ignore")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

    # CPU Optimization for 12-core machine
    torch.set_num_threads(12)
    if 'qnnpack' in torch.backends.quantized.supported_engines:
        torch.backends.quantized.engine = 'qnnpack'
except ImportError:
    raise SystemExit(
        "[ERROR] PyTorch not installed.\n"
        "  CPU build:  pip install torch\n"
        "  Or visit:   https://pytorch.org/get-started/locally/"
    )

try:
    from sklearn.metrics import (classification_report, confusion_matrix,
                                 f1_score, accuracy_score)
    from sklearn.preprocessing import StandardScaler
    import joblib
except ImportError:
    raise SystemExit("[ERROR] Install: pip install scikit-learn")

from ecg_split_utils import make_patient_splits

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False

AAMI_CLASSES = ["N", "S", "V"]


# =============================================================================
# FIX 3 — FOCAL LOSS
# Replaces weighted CrossEntropyLoss.
# Focal Loss: FL(p) = -α_t * (1 - p_t)^γ * log(p_t)
# - γ=2 focuses on hard/misclassified examples
# - α_t handles class imbalance with smaller weights than inverse-freq
# =============================================================================

class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss for handling severe class imbalance.

    γ (gamma) : focusing parameter. 0 = standard CE. 2 = recommended default.
                Higher γ → more focus on hard examples, less on easy ones.
    α (alpha) : per-class weight tensor. None = uniform weights.
                We use sqrt(inverse-freq) instead of full inverse-freq to
                avoid extreme 25x multipliers that destabilize training.

    Reference: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
    """
    def __init__(self, gamma: float = 2.0, alpha: torch.Tensor = None,
                 reduction: str = "mean"):
        super().__init__()
        self.gamma     = gamma
        self.alpha     = alpha   # shape (num_classes,) or None
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # logits: (batch, C), targets: (batch,)
        log_prob = F.log_softmax(logits, dim=1)                    # (B, C)
        prob     = log_prob.exp()                                   # (B, C)

        # Gather log-prob and prob for the true class
        log_pt   = log_prob.gather(1, targets.view(-1, 1)).squeeze(1)  # (B,)
        pt       = prob.gather(1, targets.view(-1, 1)).squeeze(1)      # (B,)

        # Focal weight
        focal_weight = (1.0 - pt) ** self.gamma

        # Alpha weight (per-class)
        if self.alpha is not None:
            alpha_t = self.alpha.to(logits.device)[targets]
            focal_weight = focal_weight * alpha_t

        loss = -focal_weight * log_pt

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def compute_focal_alpha(y_train: np.ndarray,
                        num_classes: int,
                        alpha_s_override: float = None) -> torch.Tensor:
    """
    Compute per-class α weights for Focal Loss using effective number of
    samples (Cui et al. 2019). Gentler than sqrt(inverse-freq) and avoids
    the S=1.62x blowup that was causing over-prediction of S class.

    alpha_s_override: if given, replaces the computed S-class weight.
    Use for grid search: try 0.8, 1.0, 1.2 and pick by val S-precision.
    """
    beta   = 0.9999   # Cui et al. recommended value
    counts = Counter(y_train.tolist())
    alpha  = []
    for c in range(num_classes):
        n  = counts.get(c, 1)
        en = (1.0 - beta ** n) / (1.0 - beta)   # effective number of samples
        alpha.append(1.0 / en)

    alpha_t = torch.tensor(alpha, dtype=torch.float32)
    alpha_t = alpha_t / alpha_t.mean()           # normalise so mean = 1.0

    if alpha_s_override is not None:
        alpha_t[1] = float(alpha_s_override)     # index 1 = S class
        print(f"[INFO] alpha_S overridden to {alpha_s_override} "
              f"(grid search mode)")

    print(f"[INFO] Focal alpha: "
          + " ".join(f"{AAMI_CLASSES[i]}={float(alpha_t[i]):.3f}"
                     for i in range(num_classes)))
    return alpha_t


# =============================================================================
# FIX 5 — RESIDUAL CNN
# ResNet-style 1D CNN with skip connections.
# Skip connections prevent gradient vanishing and allow deeper networks.
# =============================================================================

class ResBlock1D(nn.Module):
    """
    1D Residual Block:
      Conv → BN → ReLU → Conv → BN
      + identity shortcut (with 1x1 conv if channels differ)
    """
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 7, stride: int = 1):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=pad, bias=False)
        self.bn1   = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, stride=1, padding=pad, bias=False)
        self.bn2   = nn.BatchNorm1d(out_ch)
        self.relu  = nn.ReLU(inplace=True)

        # Shortcut: project channels if they differ
        self.shortcut = nn.Identity()
        if in_ch != out_ch or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_ch),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out      = self.relu(self.bn1(self.conv1(x)))
        out      = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class ECGResNet(nn.Module):
    """
    1D Residual CNN with RR-feature fusion branch.

    Architecture:
        Waveform branch:
            Conv stem (1 → 32, k=7)
            ResBlock (32 → 64)  + MaxPool
            ResBlock (64 → 128) + MaxPool
            ResBlock (128 → 128)
            Global Average Pool → 128-dim embedding

        RR features branch (if rr_dim > 0):
            FC(rr_dim → 32) → BN → ReLU → FC(32 → 32) → BN → ReLU

        Fusion:
            Concat [128 + 32] → FC(256) → ReLU → Dropout → FC(num_classes)
    """
    def __init__(self, window_size: int, num_classes: int = 3, rr_dim: int = 6):
        super().__init__()
        self.rr_dim = rr_dim

        # ── Waveform branch ───────────────────────────────────────────────────
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=11, padding=5, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.res1 = ResBlock1D(32,  64,  kernel=7)
        self.pool1 = nn.MaxPool1d(2)
        self.res2  = ResBlock1D(64,  128, kernel=5)
        self.pool2 = nn.MaxPool1d(2)
        self.res3  = ResBlock1D(128, 128, kernel=3)
        self.gap   = nn.AdaptiveAvgPool1d(1)  # → (B, 128, 1)

        # ── RR feature branch ─────────────────────────────────────────────────
        if rr_dim > 0:
            self.rr_branch = nn.Sequential(
                nn.Linear(rr_dim, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
                nn.Linear(32, 32),
                nn.BatchNorm1d(32),
                nn.ReLU(inplace=True),
            )
            fusion_dim = 128 + 32
        else:
            self.rr_branch = None
            fusion_dim     = 128

        # ── Fusion classifier ─────────────────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x_wave: torch.Tensor,
                x_rr: torch.Tensor = None) -> torch.Tensor:
        """
        x_wave : (B, 1, window_size)
        x_rr   : (B, rr_dim) or None
        """
        # Waveform branch
        out = self.stem(x_wave)
        out = self.pool1(self.res1(out))
        out = self.pool2(self.res2(out))
        out = self.res3(out)
        emb = self.gap(out).squeeze(-1)     # (B, 128)

        # RR branch
        if self.rr_branch is not None and x_rr is not None:
            rr_emb = self.rr_branch(x_rr)  # (B, 32)
            emb    = torch.cat([emb, rr_emb], dim=1)   # (B, 160)

        return self.classifier(emb)


# =============================================================================
# FIX 1 — DATA AUGMENTATION
# Applied on-the-fly during training. No augmentation at val/test.
# =============================================================================

def beat_mixup(beat_a: np.ndarray, beat_b: np.ndarray,
               alpha: float = 0.3) -> np.ndarray:
    """
    Interpolate between two same-class beats.
    Produces realistic intermediate morphologies without introducing
    impossible waveform shapes (unlike SMOTE on raw time-series).
    alpha controls the Beta distribution for the interpolation weight.
    """
    lam = np.random.beta(alpha, alpha)
    return (lam * beat_a + (1.0 - lam) * beat_b).astype(np.float32)


def augment_beat(beat: np.ndarray, rng: np.random.Generator,
                 noise_std: float = 0.05,
                 scale_range: tuple = (0.85, 1.15),
                 shift_max: int = 5,
                 baseline_freq: float = 0.1) -> np.ndarray:
    """
    Apply random augmentations to a single beat waveform.

    Augmentations:
      1. Gaussian noise (simulates electrode/EMG noise)
      2. Amplitude scaling (simulates contact impedance variation)
      3. Time shift (small ± shift, simulates R-peak detection jitter)
      4. Baseline drift (low-freq sinusoidal, simulates residual wander)

    Parameters are chosen to be realistic for ECG patch recordings.
    Augmentations are MILD — we don't want to destroy morphology.
    """
    aug = beat.copy()
    n   = len(aug)

    # 1. Gaussian noise (always applied, low amplitude)
    aug += rng.normal(0, noise_std, size=n).astype(np.float32)

    # 2. Amplitude scaling (70% probability)
    if rng.random() < 0.70:
        scale = rng.uniform(scale_range[0], scale_range[1])
        aug  *= scale

    # 3. Time shift (circular shift, 50% probability)
    if rng.random() < 0.50 and shift_max > 0:
        shift = rng.integers(-shift_max, shift_max + 1)
        aug   = np.roll(aug, shift).astype(np.float32)

    # 4. Baseline drift: low-frequency sinusoid (40% probability)
    if rng.random() < 0.40:
        freq      = rng.uniform(0.5, 3.0) * baseline_freq
        amplitude = rng.uniform(0.02, 0.10)
        t         = np.linspace(0, 2 * np.pi * freq, n)
        aug      += (amplitude * np.sin(t)).astype(np.float32)

    return aug


class ECGBeatDataset(Dataset):
    """
    PyTorch Dataset for ECG beat segments with optional augmentation and RR features.

    Augmentation is only applied during training (augment=True).
    """
    def __init__(self, X_wave: np.ndarray, X_rr: np.ndarray,
                 y: np.ndarray, augment: bool = False,
                 augment_factor: int = 1, seed: int = 42):
        """
        X_wave : (N, window_size)
        X_rr   : (N, rr_dim) or empty array
        y      : (N,) int labels
        augment: if True, apply random augmentations during __getitem__
        augment_factor: how many augmented copies to add per original beat
                        (total dataset = N * (1 + augment_factor) for minority classes)
        """
        self.augment = augment
        self.rng     = np.random.default_rng(seed)
        self.has_rr  = (X_rr is not None and X_rr.shape[1] > 0)

        if augment and augment_factor > 1:
            # Oversample minority classes by augmenting
            # N class kept as-is; S/V/F/Q classes get augmented copies
            X_aug_list  = [X_wave]
            rr_aug_list = [X_rr] if self.has_rr else []
            y_aug_list  = [y]

            minority_mask = y != 0   # everything except N
            if minority_mask.sum() > 0:
                X_min  = X_wave[minority_mask]
                y_min  = y[minority_mask]
                rr_min = X_rr[minority_mask] if self.has_rr else None

                for _ in range(augment_factor):
                    aug_waves = []
                    for i, b in enumerate(X_min):
                        # 50% mixup with a random same-class beat,
                        # 50% standard augmentation (noise/scale/shift)
                        if self.rng.random() < 0.5:
                            same = np.where(y_min == y_min[i])[0]
                            if len(same) > 1:
                                j = same[self.rng.integers(len(same))]
                                aug_waves.append(beat_mixup(b, X_min[j],
                                                             alpha=0.3))
                            else:
                                aug_waves.append(augment_beat(b, self.rng))
                        else:
                            aug_waves.append(augment_beat(b, self.rng))
                    X_aug_list.append(np.array(aug_waves, dtype=np.float32))
                    y_aug_list.append(y_min)
                    if self.has_rr:
                        rr_jitter = rr_min + self.rng.normal(
                            0, 5.0, size=rr_min.shape
                        ).astype(np.float32)
                        rr_aug_list.append(rr_jitter)

            X_wave = np.concatenate(X_aug_list, axis=0)
            y      = np.concatenate(y_aug_list, axis=0)
            if self.has_rr:
                X_rr = np.concatenate(rr_aug_list, axis=0)

        self.X_wave = torch.tensor(X_wave[:, np.newaxis, :], dtype=torch.float32)
        self.y      = torch.tensor(y, dtype=torch.long)
        self.X_rr   = (torch.tensor(X_rr, dtype=torch.float32)
                       if self.has_rr else None)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        wave = self.X_wave[idx]

        # Online augmentation (additional noise during training)
        if self.augment:
            wave_np  = wave.squeeze(0).numpy()
            wave_aug = augment_beat(wave_np, self.rng,
                                    noise_std=0.03,
                                    scale_range=(0.92, 1.08),
                                    shift_max=3,
                                    baseline_freq=0.05)
            wave = torch.tensor(wave_aug[np.newaxis, :], dtype=torch.float32)

        rr = self.X_rr[idx] if self.X_rr is not None else torch.zeros(0)
        return wave, rr, self.y[idx]


# FIX 6 — STRATIFIED PATIENT-WISE SPLIT is now in ecg_split_utils.make_patient_splits()


# =============================================================================
# TRAINING LOOP
# =============================================================================

def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    """Run one epoch. Returns (avg_loss, accuracy)."""
    model.train(train)
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for X_wave, X_rr, y_batch in loader:
            X_wave  = X_wave.to(device)
            X_rr    = X_rr.to(device) if X_rr.numel() > 0 else None
            y_batch = y_batch.to(device)

            logits = model(X_wave, X_rr)
            loss   = criterion(logits, y_batch)

            if train:
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping: prevents exploding gradients
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()

            total_loss += loss.item() * len(y_batch)
            preds       = logits.argmax(dim=1)
            correct    += (preds == y_batch).sum().item()
            total      += len(y_batch)

    return total_loss / max(total, 1), correct / max(total, 1)


def evaluate_full(model, loader, device, s_threshold: float = None):
    """Return (true_labels, predicted_labels) arrays for a full DataLoader."""
    model.eval()
    all_true, all_pred, all_prob = [], [], []
    with torch.no_grad():
        for X_wave, X_rr, y_batch in loader:
            X_wave = X_wave.to(device)
            X_rr   = X_rr.to(device) if X_rr.numel() > 0 else None
            logits = model(X_wave, X_rr)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()
            
            if s_threshold is not None:
                # Apply S-threshold
                preds = np.argmax(probs, axis=1)
                for i in range(len(probs)):
                    if probs[i, 1] >= s_threshold:
                        preds[i] = 1
                    elif preds[i] == 1:
                        # Argmax said S, but threshold says NO. Pick next best.
                        others = probs[i].copy()
                        others[1] = -1
                        preds[i] = np.argmax(others)
            else:
                preds = np.argmax(probs, axis=1)
                
            all_true.extend(y_batch.numpy().tolist())
            all_pred.extend(preds.tolist())
            all_prob.extend(probs.tolist())
    return np.array(all_true), np.array(all_pred), np.array(all_prob)


# =============================================================================
# PLOTTING
# =============================================================================

def save_confusion_matrix(cm, class_names, out_path, title):
    if not HAS_PLOT:
        return
    fig, ax = plt.subplots(figsize=(8, 7))
    # Normalize for display (show %)
    cm_norm  = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-9) * 100
    annot    = np.array([[f"{cm[i,j]}\n({cm_norm[i,j]:.0f}%)"
                          for j in range(len(class_names))]
                         for i in range(len(class_names))])
    sns.heatmap(cm_norm, annot=annot, fmt="", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names, ax=ax,
                vmin=0, vmax=100, linewidths=0.5)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title(title,        fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVED] {out_path}")


def save_training_curves(history: dict, out_path: str):
    if not HAS_PLOT:
        return
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    fig.suptitle("Training Curves", fontsize=13, fontweight="bold")

    axes[0].plot(epochs, history["train_loss"], label="Train", color="#d9534f")
    axes[0].plot(epochs, history["val_loss"],   label="Val",   color="#2980b9")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["val_acc"],  label="Val Acc",  color="#27ae60")
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim([0, 1])

    axes[2].plot(epochs, history["val_macro_f1"], label="Val Macro F1", color="#8e44ad")
    axes[2].set_title("Validation Macro F1")
    axes[2].set_xlabel("Epoch")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim([0, 1])

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVED] {out_path}")


def save_per_class_f1(history_per_class: dict, out_path: str):
    """Plot per-class F1 over epochs — see which class converges."""
    if not HAS_PLOT or not history_per_class:
        return
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#2980b9", "#e67e22", "#e74c3c", "#27ae60", "#8e44ad"]
    for cls, col in zip(AAMI_CLASSES, colors):
        if cls in history_per_class:
            ax.plot(history_per_class[cls], label=f"F1({cls})", color=col)
    ax.set_title("Per-Class F1 on Validation Set", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1 Score")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"[SAVED] {out_path}")


# =============================================================================
# S-CLASS PR-CURVE THRESHOLD SWEEP
# =============================================================================

def find_s_threshold(model, val_loader, device,
                     target_precision: float = 0.50) -> dict:
    """
    Sweep the S-class decision threshold on the validation set.
    Finds the threshold where S-precision >= target_precision
    with the maximum S-recall at that constraint.
    Returns metrics dict saved to thresholds.json.
    """
    from sklearn.metrics import precision_recall_curve, auc as sk_auc, precision_score, recall_score

    model.eval()
    all_probs, all_true = [], []
    with torch.no_grad():
        for X_wave, X_rr, y_batch in val_loader:
            X_wave = X_wave.to(device)
            X_rr   = X_rr.to(device) if X_rr.numel() > 0 else None
            probs  = torch.softmax(model(X_wave, X_rr), dim=1).cpu().numpy()
            all_probs.append(probs)
            all_true.extend(y_batch.numpy().tolist())

    probs   = np.vstack(all_probs)
    targets = np.array(all_true)

    S_IDX  = 1
    binary = (targets == S_IDX).astype(int)
    
    # Baseline (argmax) metrics
    preds_argmax = np.argmax(probs, axis=1)
    base_prec = precision_score(targets == S_IDX, preds_argmax == S_IDX, zero_division=0)
    base_rec  = recall_score(targets == S_IDX, preds_argmax == S_IDX, zero_division=0)
    base_f1   = 2 * base_prec * base_rec / (base_prec + base_rec + 1e-9)

    prec, rec, thresh = precision_recall_curve(binary, probs[:, S_IDX])
    pr_auc = sk_auc(rec, prec)

    valid = np.where(prec[:-1] >= target_precision)[0]
    if len(valid):
        best_idx    = valid[np.argmax(rec[valid])]
        best_thresh = float(thresh[best_idx])
        best_prec   = float(prec[best_idx])
        best_rec    = float(rec[best_idx])
    else:
        f1_curve    = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-9)
        best_idx    = int(np.argmax(f1_curve))
        best_thresh = float(thresh[best_idx])
        best_prec   = float(prec[best_idx])
        best_rec    = float(rec[best_idx])
        print(f"[WARN] S precision never reached {target_precision:.0%} on val — "
              f"using max-F1 threshold instead.")

    best_f1 = 2 * best_prec * best_rec / (best_prec + best_rec + 1e-9)
    print(f"\n── S-class PR threshold sweep ───────────────────────────────")
    print(f"  PR-AUC (S)         : {pr_auc:.3f}")
    print(f"  Baseline (argmax)  : precision={base_prec:.3f}  recall={base_rec:.3f}  F1={base_f1:.3f}")
    print(f"  Recommended thresh : {best_thresh:.3f}")
    print(f"  At threshold       : precision={best_prec:.3f}  "
          f"recall={best_rec:.3f}  F1={best_f1:.3f}")
    print(f"  (Baseline argmax   : threshold=0.333 for 3-class)")

    return {
        "s_pr_auc"         : round(pr_auc,      3),
        "s_threshold"      : round(best_thresh,  3),
        "s_precision_at_t" : round(best_prec,    3),
        "s_recall_at_t"    : round(best_rec,     3),
        "s_f1_at_t"        : round(best_f1,      3),
        "s_baseline_prec"  : round(base_prec,    3),
        "s_baseline_rec"   : round(base_rec,     3),
    }


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

NATIVE_FS     = 125   # wearable patch sampling rate (Hz)
TRAINING_FS   = 360   # rate at which prepare_dataset saves beat windows
NATIVE_WINDOW = 75    # 600 ms × 125 Hz — same physiology as 216 @ 360 Hz

def train(data_dir: str, out_dir: str, epochs: int, batch_size: int,
          lr: float, augment_factor: int, focal_gamma: float,
          alpha_s_override: float = None,
          min_epochs_before_save: int = 5) -> None:

    os.makedirs(out_dir, exist_ok=True)

    # ── Load data ─────────────────────────────────────────────────────────────
    for fname in ["beat_segments.npy", "labels.npy", "record_ids.npy"]:
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(
                f"[ERROR] Missing: {fpath}\n"
                "  Run prepare_dataset_v2.py first (MIT-BIH + INCART).\n"
                "  Or prepare_dataset.py for MIT-BIH only (lower accuracy)."
            )

    X_wave     = np.load(os.path.join(data_dir, "beat_segments.npy"))
    y          = np.load(os.path.join(data_dir, "labels.npy"))
    record_ids = np.load(os.path.join(data_dir, "record_ids.npy"), allow_pickle=True)

    # Load RR features if available (from prepare_dataset_v2.py)
    rr_path = os.path.join(data_dir, "rr_features.npy")
    if os.path.exists(rr_path):
        X_rr   = np.load(rr_path)
        rr_dim = X_rr.shape[1]
        print(f"[INFO] RR features loaded: shape {X_rr.shape}")
    else:
        X_rr   = np.zeros((len(X_wave), 0), dtype=np.float32)
        rr_dim = 0
        print("[INFO] No rr_features.npy found — running without RR context.")
        print("       Run prepare_dataset_v2.py for better S-class detection.")

    # Load metadata
    meta_path = os.path.join(data_dir, "metadata.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        databases = meta.get("databases_used", ["unknown"])
        print(f"[INFO] Databases used: {databases}")
    else:
        meta      = {}
        databases = ["unknown"]

    # Bug fix: AAMI_CLASSES was hardcoded to ["N","S","V"]. Load from metadata
    # so confusion matrix and classification report are correct when F/Q beats exist.
    global AAMI_CLASSES
    AAMI_CLASSES = meta.get("aami_classes", AAMI_CLASSES)
    num_classes  = len(AAMI_CLASSES)
    print(f"[INFO] AAMI classes ({num_classes}): {AAMI_CLASSES}")

    # Resample beat windows to native patch frequency (125 Hz / 75 samples).
    # Avoids the ringing artifacts introduced by polyphase upsampling at
    # inference time (125→360 Hz). Train and infer at the same frequency.
    if X_wave.shape[1] != NATIVE_WINDOW:
        from scipy.signal import resample_poly
        from math import gcd
        src, tgt = X_wave.shape[1], NATIVE_WINDOW
        g = gcd(src, tgt)
        up, down = tgt // g, src // g
        print(f"[INFO] Resampling windows {src}→{tgt} samples "
              f"(training at {NATIVE_FS} Hz, up={up} down={down})")
        X_wave = np.array([
            resample_poly(b.astype(np.float64), up, down)[:tgt]
            for b in X_wave
        ], dtype=np.float32)

    window_size = X_wave.shape[1]   # now NATIVE_WINDOW (75)

    print(f"\n[INFO] Total beats  : {len(X_wave):,}")
    print(f"[INFO] Window size  : {window_size} samples")
    print(f"[INFO] RR features  : {rr_dim}")
    print(f"[INFO] Records      : {len(np.unique(record_ids))}")
    print(f"[INFO] Epochs       : {epochs}")
    print(f"[INFO] Augment x    : {augment_factor} (minority classes)")
    print(f"[INFO] Focal γ      : {focal_gamma}")

    # Class distribution
    counts = Counter(y.tolist())
    print(f"\n{'─'*50}")
    print("CLASS DISTRIBUTION")
    print(f"{'─'*50}")
    for idx, cls in enumerate(AAMI_CLASSES):
        n   = counts.get(idx, 0)
        pct = n / len(y) * 100
        print(f"  {cls}  {n:8,}  ({pct:5.1f}%)")
    print(f"{'─'*50}")

    # ── FIX 6: Shared patient-wise split (saves/loads data_dir/splits.json) ────
    splits_json = os.path.join(data_dir, "splits.json")
    print("\n[SPLIT] Patient-wise, stratified split:")
    train_mask, val_mask, test_mask = make_patient_splits(
        record_ids, y,
        val_ratio=0.15, test_ratio=0.20, seed=42,
        splits_json=splits_json,
        class_names=AAMI_CLASSES,
    )

    X_tr_w, y_tr  = X_wave[train_mask], y[train_mask]
    X_va_w, y_va  = X_wave[val_mask],   y[val_mask]
    X_te_w, y_te  = X_wave[test_mask],  y[test_mask]

    X_tr_rr = X_rr[train_mask] if rr_dim > 0 else np.zeros((y_tr.shape[0], 0), dtype=np.float32)
    X_va_rr = X_rr[val_mask]   if rr_dim > 0 else np.zeros((y_va.shape[0], 0), dtype=np.float32)
    X_te_rr = X_rr[test_mask]  if rr_dim > 0 else np.zeros((y_te.shape[0], 0), dtype=np.float32)

    # Normalise RR features (if present)
    if rr_dim > 0:
        rr_scaler = StandardScaler()
        X_tr_rr   = rr_scaler.fit_transform(X_tr_rr).astype(np.float32)
        X_va_rr   = rr_scaler.transform(X_va_rr).astype(np.float32)
        X_te_rr   = rr_scaler.transform(X_te_rr).astype(np.float32)
        joblib.dump(rr_scaler, os.path.join(out_dir, "rr_scaler.pkl"))
        print("[SAVED] rr_scaler.pkl")
    else:
        rr_scaler = None

    # Save split record IDs
    split_info = {
        "train_records": sorted(set(record_ids[train_mask].tolist())),
        "val_records":   sorted(set(record_ids[val_mask].tolist())),
        "test_records":  sorted(set(record_ids[test_mask].tolist())),
    }
    with open(os.path.join(out_dir, "split_info.json"), "w") as f:
        json.dump(split_info, f, indent=2)

    # ── FIX 1: Data augmentation with minority oversampling ───────────────────
    train_ds = ECGBeatDataset(X_tr_w, X_tr_rr, y_tr,
                               augment=True, augment_factor=augment_factor)
    val_ds   = ECGBeatDataset(X_va_w, X_va_rr, y_va, augment=False)
    test_ds  = ECGBeatDataset(X_te_w, X_te_rr, y_te, augment=False)

    print(f"\n[INFO] Training set after augmentation: {len(train_ds):,} beats")

    # WeightedRandomSampler: balances batches during training
    # (works alongside augmentation for more balanced gradient updates)
    tr_labels = train_ds.y.numpy()
    tr_counts = Counter(tr_labels.tolist())
    sample_weights = np.array([1.0 / tr_counts[int(yi)] for yi in tr_labels],
                               dtype=np.float32)
    sampler = WeightedRandomSampler(
        weights     = torch.tensor(sample_weights),
        num_samples = len(train_ds),
        replacement = True,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              drop_last=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size * 2, shuffle=False,
                              num_workers=4, pin_memory=True, persistent_workers=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size * 2, shuffle=False,
                              num_workers=4, pin_memory=True, persistent_workers=True)

    # ── Model ─────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[INFO] Device: {device}")

    model = ECGResNet(window_size=window_size,
                      num_classes=num_classes,
                      rr_dim=rr_dim).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Model parameters: {n_params:,}")

    # ── FIX 3: Focal Loss with effective-number alpha ─────────────────────────
    alpha     = compute_focal_alpha(y_tr, num_classes,
                                    alpha_s_override=alpha_s_override)
    criterion = FocalLoss(gamma=focal_gamma, alpha=alpha).to(device)
    print(f"[INFO] Focal Loss  γ={focal_gamma}  α={[round(float(a),2) for a in alpha]}")

    # Optimizer: AdamW (weight decay = better regularization than Adam)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=5e-4
    )

    # Cosine annealing LR (better than ReduceLROnPlateau for training stability)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    history           = {"train_loss": [], "val_loss": [], "val_acc": [],
                         "val_macro_f1": [], "lr": []}
    history_per_class = {cls: [] for cls in AAMI_CLASSES}

    best_val_f1   = -1.0
    best_weights  = None
    best_epoch    = 0
    early_stop_patience = 25   # stop if no improvement for 25 epochs
    no_improve_count    = 0

    header = (f"\n{'='*60}\n"
              f"{'Epoch':>6}  {'TrLoss':>8}  {'VaLoss':>8}  "
              f"{'VaAcc':>7}  {'MacF1':>7}  {'N':>6}  {'S':>6}  "
              f"{'V':>6}  {'LR':>9}\n"
              f"{'='*60}")
    print(header)

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion,
                                    optimizer, device, train=True)
        va_loss, va_acc = run_epoch(model, val_loader,   criterion,
                                    optimizer, device, train=False)

        # Per-class F1 on val
        y_va_t, y_va_p, _ = evaluate_full(model, val_loader, device)
        va_macro_f1 = f1_score(y_va_t, y_va_p, average="macro", zero_division=0)
        per_cls_f1  = f1_score(y_va_t, y_va_p, average=None,
                                labels=list(range(num_classes)), zero_division=0)

        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(round(tr_loss, 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_acc"].append(round(va_acc, 4))
        history["val_macro_f1"].append(round(va_macro_f1, 4))
        history["lr"].append(round(current_lr, 8))

        for i, cls in enumerate(AAMI_CLASSES):
            history_per_class[cls].append(round(float(per_cls_f1[i]), 4)
                                           if i < len(per_cls_f1) else 0.0)

        # Save best model (only after min_epochs_before_save)
        improved = (va_macro_f1 > best_val_f1 and epoch >= min_epochs_before_save)
        if improved:
            best_val_f1  = va_macro_f1
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch   = epoch
            no_improve_count = 0
            marker = " ◀ BEST"
        else:
            no_improve_count += 1
            marker = ""

        cls_f1_str = "  ".join(f"{float(per_cls_f1[i]) if i < len(per_cls_f1) else 0:.3f}"
                                for i in range(len(AAMI_CLASSES)))
        print(f"{epoch:6d}  {tr_loss:8.4f}  {va_loss:8.4f}  "
              f"{va_acc:7.4f}  {va_macro_f1:7.4f}  {cls_f1_str}  "
              f"{current_lr:9.2e}{marker}")

        # Early stopping
        if no_improve_count >= early_stop_patience:
            print(f"\n[EARLY STOP] No improvement for {early_stop_patience} epochs. "
                  f"Stopping at epoch {epoch}.")
            break

    # ── Test evaluation ───────────────────────────────────────────────────────
    if best_weights is None:
        print("[WARNING] No checkpoint saved (model may need more epochs).")
        print("          Using final model weights for evaluation.")
        best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        best_epoch   = epoch

    model.load_state_dict(best_weights)

    # ── S-class PR-curve threshold sweep on validation set ────────────────────
    s_thresh_result = find_s_threshold(model, val_loader, device,
                                       target_precision=0.50)
    s_threshold = s_thresh_result["s_threshold"]

    # Final evaluation on test set using the S-threshold found on val
    y_te_t, y_te_p, y_te_prob = evaluate_full(model, test_loader, device, 
                                              s_threshold=s_threshold)

    present     = sorted(set(y_te_t.tolist()) | set(y_te_p.tolist()))
    class_names = [AAMI_CLASSES[i] for i in present]

    acc  = accuracy_score(y_te_t, y_te_p)
    f1m  = f1_score(y_te_t, y_te_p, average="macro",    zero_division=0)
    f1w  = f1_score(y_te_t, y_te_p, average="weighted", zero_division=0)
    per_cls = f1_score(y_te_t, y_te_p, average=None,
                       labels=present, zero_division=0)

    print(f"\n{'='*65}")
    print(f"TEST SET RESULTS  (best checkpoint: epoch {best_epoch})")
    print(f"{'='*65}")
    print(classification_report(y_te_t, y_te_p, labels=present,
                                 target_names=class_names, zero_division=0))
    print(f"  Accuracy        : {acc:.4f}")
    print(f"  Macro F1        : {f1m:.4f}")
    print(f"  Weighted F1     : {f1w:.4f}")

    # Per-class sensitivity (recall) and specificity
    cm = confusion_matrix(y_te_t, y_te_p, labels=present)
    print(f"\n  Per-class  Sensitivity (Recall)  /  Specificity:")
    for i, cls in enumerate(class_names):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = cm.sum() - tp - fn - fp
        sens = tp / max(tp + fn, 1)
        spec = tn / max(tn + fp, 1)
        print(f"    {cls}:  Sensitivity={sens:.3f}  Specificity={spec:.3f}")

    # ── Save model and artifacts ───────────────────────────────────────────────
    model_path = os.path.join(out_dir, "arrhythmia_final.pt")
    torch.save({
        "model_state_dict": best_weights,
        "window_size":      window_size,
        "rr_dim":           rr_dim,
        "num_classes":      num_classes,
        "aami_classes":     AAMI_CLASSES,
        "epoch":            best_epoch,
    }, model_path)
    print(f"\n[SAVED] arrhythmia_final.pt")

    label_mapping = {str(i): cls for i, cls in enumerate(AAMI_CLASSES)}
    with open(os.path.join(out_dir, "label_mapping.json"), "w") as f:
        json.dump(label_mapping, f, indent=2)

    metrics = {
        "model":             "1D_ResNet_CNN_v2_Focal_Loss_Augmented",
        "timestamp":         datetime.datetime.now().isoformat(),
        "databases_used":    databases,
        "window_size":       window_size,
        "rr_dim":            rr_dim,
        "num_classes":       num_classes,
        "aami_classes":      AAMI_CLASSES,
        "epochs_trained":    epoch,
        "best_epoch":        best_epoch,
        "augment_factor":    augment_factor,
        "focal_gamma":       focal_gamma,
        "split_strategy":    "patient_wise_stratified",
        "test_accuracy":     round(acc, 4),
        "test_macro_f1":     round(f1m, 4),
        "test_weighted_f1":  round(f1w, 4),
        "best_val_macro_f1": round(best_val_f1, 4),
        "per_class_f1":      {class_names[i]: round(float(per_cls[i]), 4)
                              for i in range(len(class_names))},
        "confusion_matrix":  cm.tolist(),
        "history":           history,
        "history_per_class": history_per_class,
        "s_threshold_analysis": s_thresh_result,
        "preprocessing":     meta.get("normalisation", "recording-level z-score"),
        "disclaimer": (
            "Screening only. NOT a medical diagnosis. Trained on MIT-BIH + INCART. "
            "Performance on wearable patch ECG may differ due to domain shift "
            "(lead, sampling rate, device noise, patient population)."
        ),
    }

    with open(os.path.join(out_dir, "cnn_v2_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[SAVED] cnn_v2_metrics.json")

    # Update thresholds.json with the PR-sweep S threshold
    thresh_path = os.path.join(out_dir, "thresholds.json")
    existing_thresh = {}
    if os.path.exists(thresh_path):
        with open(thresh_path) as f:
            existing_thresh = json.load(f)
    existing_thresh["s_precision_threshold"] = s_thresh_result["s_threshold"]
    with open(thresh_path, "w") as f:
        json.dump(existing_thresh, f, indent=2)
    print(f"[SAVED] thresholds.json  (S threshold = {s_thresh_result['s_threshold']})")

    # Plots
    cm_path  = os.path.join(out_dir, "confusion_matrix_cnn_v2.png")
    cur_path = os.path.join(out_dir, "training_curves_v2.png")
    pcf_path = os.path.join(out_dir, "per_class_f1_v2.png")

    save_confusion_matrix(cm, class_names, cm_path,
                          f"CNN v2 — AAMI Classification (Test, epoch {best_epoch})")
    save_training_curves(history, cur_path)
    save_per_class_f1(history_per_class, pcf_path)

    print(f"\n{'='*65}")
    print("DONE")
    print(f"{'='*65}")
    print(f"  Model saved  : {os.path.abspath(model_path)}")
    print(f"  Macro F1     : {f1m:.4f}")
    print(f"  Accuracy     : {acc:.4f}")
    print(f"\n  ⚠  SCREENING ONLY. MIT-BIH-trained models may not generalise")
    print(f"     directly to wearable patch ECG. Cardiologist review required.\n")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train improved 1D ResNet CNN with Focal Loss + RR features + Augmentation"
    )
    parser.add_argument("--data_dir",    default=os.path.join("data", "processed_v2"),
                        help="Processed dataset directory (from prepare_dataset_v2.py)")
    parser.add_argument("--out_dir",     default="models",
                        help="Output directory for model files and metrics")
    parser.add_argument("--epochs",      type=int,   default=40,
                        help="Maximum training epochs (default: 40)")
    parser.add_argument("--batch_size",  type=int,   default=256,
                        help="Batch size (default: 256)")
    parser.add_argument("--lr",          type=float, default=3e-4,
                        help="Initial learning rate (default: 3e-4)")
    parser.add_argument("--augment_factor", type=int, default=3,
                        help="Augmented copies of minority beats (default: 3)")
    parser.add_argument("--focal_gamma", type=float, default=2.0,
                        help="Focal loss gamma. 0=CE, 2=standard focal (default: 2.0)")
    parser.add_argument("--min_save_epoch", type=int, default=5,
                        help="Don't save best model before this epoch (default: 5)")
    parser.add_argument("--alpha_s", type=float, default=None,
                        help="Override S-class focal loss alpha for grid search "
                             "(try 0.8, 1.0, 1.2). Default: auto from class counts.")
    args = parser.parse_args()

    train(
        data_dir               = args.data_dir,
        out_dir                = args.out_dir,
        epochs                 = args.epochs,
        batch_size             = args.batch_size,
        lr                     = args.lr,
        augment_factor         = args.augment_factor,
        focal_gamma            = args.focal_gamma,
        alpha_s_override       = args.alpha_s,
        min_epochs_before_save = args.min_save_epoch,
    )


if __name__ == "__main__":
    main()
