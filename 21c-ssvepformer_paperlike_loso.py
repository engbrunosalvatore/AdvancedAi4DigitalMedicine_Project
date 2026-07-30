#!/usr/bin/env python
"""
21c-ssvepformer_paperlike_loso.py

Paper-like SSVEPformer baseline for SSVEP EEG command decoding with optional leave-one-subject-out evaluation.

This version is closer to the architecture table shared by the user:

    Input spectrum          : (C, F)
    Channel combination     : Conv1d C -> 2C, kernel_size=1
    Encoder sub-blocks x K  :
        CNN module          : LayerNorm -> Conv1d 2C -> 2C, kernel_size=31 -> LayerNorm -> GELU -> Dropout -> Residual
        Channel MLP module  : LayerNorm -> Linear over channel dimension -> GELU -> Dropout -> Residual
    MLP head                : Flatten -> Dropout -> Linear(2*C*F -> hidden_multiplier*N)
                              -> LayerNorm -> GELU -> Dropout -> Linear(hidden_multiplier*N -> N)

Important difference from 21-ssvepformer_baseline.py:
- The previous script used frequency bins as Transformer tokens and a generic TransformerEncoder.
- This script follows the table more closely and uses spectral Conv1D + channel MLP residual blocks.

Pipeline:
    SSVEP EEG trial -> train-only time standardization -> FFT/log-magnitude spectrum
    -> paper-like SSVEPformer -> frequency/class prediction -> assistive command

Expected input from 19-ssvep_dataset.py:
    ssvep_processed/ssvep_dataset_raw_trials.npz
    ssvep_processed/ssvep_trial_metadata.csv

Examples:
    python 21b-ssvepformer_paperlike.py --device cuda --epochs 150 --batch_size 16
    python 21b-ssvepformer_paperlike.py --device cuda --epochs 300 --batch_size 16 --dropout 0.30 --lr 1e-3
    python 21c-ssvepformer_paperlike_loso.py --device cuda --split_mode loso --test_subject 1 --epochs 300 --batch_size 8
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


RANDOM_STATE = 42


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class SpectralMapDataset(Dataset):
    """Dataset for SSVEP spectra.

    X shape: (n_trials, n_channels_or_features, n_freq_bins)
    y shape: (n_trials,)
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        return self.X[idx], self.y[idx]


class ChannelMLP(nn.Module):
    """Linear mixing over channels/features independently for each frequency bin.

    Input/output: (B, C, F)
    Applies a Linear(C -> C) to every frequency bin.
    """

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, F) -> (B, F, C) -> Linear(C) -> (B, C, F)
        z = x.transpose(1, 2)
        z = self.linear(z)
        return z.transpose(1, 2)


class SSVEPformerSubEncoder(nn.Module):
    """One SSVEPformer-like sub-encoder from the architecture table."""

    def __init__(self, n_features: int, n_freq_bins: int, kernel_size: int = 31, dropout: float = 0.5):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size should be odd to preserve length with symmetric padding.")
        pad = kernel_size // 2

        self.cnn_norm1 = nn.LayerNorm([n_features, n_freq_bins])
        self.cnn_conv = nn.Conv1d(n_features, n_features, kernel_size=kernel_size, padding=pad, bias=True)
        self.cnn_norm2 = nn.LayerNorm([n_features, n_freq_bins])
        self.cnn_act = nn.GELU()
        self.cnn_dropout = nn.Dropout(dropout)

        self.mlp_norm = nn.LayerNorm([n_features, n_freq_bins])
        self.channel_mlp = ChannelMLP(n_features)
        self.mlp_act = nn.GELU()
        self.mlp_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # CNN module + residual
        residual = x
        z = self.cnn_norm1(x)
        z = self.cnn_conv(z)
        z = self.cnn_norm2(z)
        z = self.cnn_act(z)
        z = self.cnn_dropout(z)
        x = residual + z

        # Channel MLP module + residual
        residual = x
        z = self.mlp_norm(x)
        z = self.channel_mlp(z)
        z = self.mlp_act(z)
        z = self.mlp_dropout(z)
        x = residual + z
        return x


class SSVEPformerPaperLike(nn.Module):
    """Paper-like SSVEPformer architecture for spectral SSVEP input.

    Expected input shape: (B, C, F), where C is the number of EEG channels or
    spectral input features and F is the number of FFT bins.
    """

    def __init__(
        self,
        input_channels: int,
        n_freq_bins: int,
        n_classes: int,
        n_subencoders: int = 2,
        kernel_size: int = 31,
        dropout: float = 0.5,
        hidden_multiplier: int = 6,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.n_freq_bins = int(n_freq_bins)
        self.n_classes = int(n_classes)
        self.n_features = int(2 * input_channels)
        self.hidden_dim = int(hidden_multiplier * n_classes)

        self.channel_combination = nn.Sequential(
            nn.Conv1d(input_channels, self.n_features, kernel_size=1, padding=0, bias=True),
            nn.LayerNorm([self.n_features, n_freq_bins]),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.encoder = nn.Sequential(
            *[
                SSVEPformerSubEncoder(
                    n_features=self.n_features,
                    n_freq_bins=n_freq_bins,
                    kernel_size=kernel_size,
                    dropout=dropout,
                )
                for _ in range(n_subencoders)
            ]
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.n_features * n_freq_bins, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, n_classes),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F)
        z = self.channel_combination(x)
        z = self.encoder(z)
        logits = self.head(z)
        return logits


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def load_npz_and_metadata(npz_path: Path, meta_path: Path) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[int, str], Dict[int, str], float]:
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing NPZ file: {npz_path}. Run 19-ssvep_dataset.py first.")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata CSV: {meta_path}. Run 19-ssvep_dataset.py first.")

    data = np.load(npz_path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    sfreq = float(np.asarray(data["sfreq"]).item())

    def parse_json_map(name: str) -> Dict[int, str]:
        if name not in data.files:
            return {}
        raw = str(np.asarray(data[name]).item())
        parsed = json.loads(raw)
        return {int(k): str(v) for k, v in parsed.items()}

    id_to_label = parse_json_map("id_to_label_json")
    id_to_command = parse_json_map("id_to_command_json")

    meta = pd.read_csv(meta_path)
    if len(meta) != len(y):
        raise ValueError(f"Metadata length mismatch: metadata={len(meta)}, y={len(y)}")

    return X, y, meta, id_to_label, id_to_command, sfreq


def make_split(
    y: np.ndarray,
    meta: pd.DataFrame,
    split_mode: str,
    test_size: float,
    val_size: float,
    seed: int,
    test_subject: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(y))

    if split_mode == "stratified":
        trainval_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=seed, stratify=y)
        y_trainval = y[trainval_idx]
        val_relative = val_size / (1.0 - test_size)
        train_idx, val_idx = train_test_split(trainval_idx, test_size=val_relative, random_state=seed, stratify=y_trainval)
        return np.array(train_idx), np.array(val_idx), np.array(test_idx)

    if split_mode == "loso":
        if "subject" not in meta.columns:
            raise ValueError("split_mode='loso' requires a 'subject' column in metadata.")
        if test_subject is None or str(test_subject).lower() in {"", "none", "nan"}:
            raise ValueError("split_mode='loso' requires --test_subject, e.g. --test_subject 1")

        groups = meta["subject"].astype(str).values
        test_subject_str = str(test_subject)
        available_subjects = sorted(pd.Series(groups).unique().tolist())
        if test_subject_str not in available_subjects:
            raise ValueError(
                f"Requested test_subject={test_subject_str!r}, but available subjects are: {available_subjects}"
            )

        test_mask = groups == test_subject_str
        test_idx = indices[test_mask]
        trainval_idx = indices[~test_mask]

        if len(test_idx) == 0 or len(trainval_idx) == 0:
            raise ValueError("Invalid LOSO split: empty train or test split.")

        groups_trainval = groups[trainval_idx]
        unique_train_subjects = sorted(pd.Series(groups_trainval).unique().tolist())
        if len(unique_train_subjects) > 1:
            # Validation is also subject-disjoint from training.
            gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed + 1)
            tr_rel, val_rel = next(gss_val.split(trainval_idx, y[trainval_idx], groups=groups_trainval))
            train_idx = trainval_idx[tr_rel]
            val_idx = trainval_idx[val_rel]
        else:
            # Fallback only for degenerate datasets with two subjects total.
            train_idx, val_idx = train_test_split(
                trainval_idx,
                test_size=val_size,
                random_state=seed,
                stratify=y[trainval_idx],
            )
        return np.array(train_idx), np.array(val_idx), np.array(test_idx)

    if split_mode == "subject":
        if "subject" not in meta.columns:
            raise ValueError("split_mode='subject' requires a 'subject' column in metadata.")
        groups = meta["subject"].astype(str).values
        gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        trainval_idx, test_idx = next(gss_test.split(indices, y, groups=groups))

        groups_trainval = groups[trainval_idx]
        gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size / (1.0 - test_size), random_state=seed + 1)
        tr_rel, val_rel = next(gss_val.split(trainval_idx, y[trainval_idx], groups=groups_trainval))
        train_idx = trainval_idx[tr_rel]
        val_idx = trainval_idx[val_rel]
        return np.array(train_idx), np.array(val_idx), np.array(test_idx)

    raise ValueError(f"Unknown split_mode: {split_mode}")


def standardize_time_train_only(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray, eps: float = 1e-6):
    """Per-channel train-only standardization over trials and time."""
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return (
        ((X_train - mean) / std).astype(np.float32),
        ((X_val - mean) / std).astype(np.float32),
        ((X_test - mean) / std).astype(np.float32),
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def fft_frequency_mask(n_times: int, sfreq: float, fmin: float, fmax: float) -> Tuple[np.ndarray, np.ndarray]:
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    mask = (freqs >= fmin) & (freqs <= fmax)
    selected_freqs = freqs[mask]
    if selected_freqs.size == 0:
        raise ValueError(f"No FFT bins selected for {fmin}-{fmax} Hz. Check sfreq/n_times.")
    return selected_freqs.astype(np.float32), mask


def compute_spectral_maps(
    X: np.ndarray,
    sfreq: float,
    fmin: float,
    fmax: float,
    spectrum_mode: str = "logmag",
    chunk_size: int = 64,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert EEG trials into spectral maps.

    Parameters
    ----------
    X : ndarray, shape (n_trials, n_channels, n_times)
    spectrum_mode:
        - logmag: output C x F, log1p(abs(FFT))
        - mag: output C x F, abs(FFT)
        - power: output C x F, log1p(abs(FFT)^2)
        - complex: output 2C x F, concat real and imaginary coefficients

    Returns
    -------
    maps : ndarray, shape (n_trials, C_or_2C, n_freq_bins)
    selected_freqs : ndarray, shape (n_freq_bins,)
    """
    if spectrum_mode not in {"logmag", "mag", "power", "complex"}:
        raise ValueError("spectrum_mode must be one of: logmag, mag, power, complex")

    n_trials, n_channels, n_times = X.shape
    selected_freqs, mask = fft_frequency_mask(n_times=n_times, sfreq=sfreq, fmin=fmin, fmax=fmax)
    n_freq_bins = int(selected_freqs.size)
    out_channels = int(2 * n_channels if spectrum_mode == "complex" else n_channels)

    out = np.empty((n_trials, out_channels, n_freq_bins), dtype=np.float32)
    scale = np.sqrt(float(n_times))

    for start in range(0, n_trials, chunk_size):
        stop = min(start + chunk_size, n_trials)
        chunk = X[start:stop].astype(np.float32, copy=False)
        spec = np.fft.rfft(chunk, axis=-1) / scale
        spec = spec[:, :, mask]

        if spectrum_mode == "logmag":
            out[start:stop] = np.log1p(np.abs(spec)).astype(np.float32, copy=False)
        elif spectrum_mode == "mag":
            out[start:stop] = np.abs(spec).astype(np.float32, copy=False)
        elif spectrum_mode == "power":
            out[start:stop] = np.log1p(np.abs(spec) ** 2).astype(np.float32, copy=False)
        else:
            real = spec.real.astype(np.float32, copy=False)
            imag = spec.imag.astype(np.float32, copy=False)
            out[start:stop] = np.concatenate([real, imag], axis=1)

    return out, selected_freqs


def standardize_spectrum_train_only(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray, eps: float = 1e-6):
    """Train-only standardization per spectral feature channel and frequency bin."""
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return (
        ((X_train - mean) / std).astype(np.float32),
        ((X_val - mean) / std).astype(np.float32),
        ((X_test - mean) / std).astype(np.float32),
        mean.astype(np.float32),
        std.astype(np.float32),
    )


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    grad_clip: Optional[float] = None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    losses: List[float] = []
    y_true: List[int] = []
    y_pred: List[int] = []

    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        logits = model(xb)
        loss = criterion(logits, yb)

        if training:
            loss.backward()
            if grad_clip is not None and grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
            optimizer.step()

        losses.append(float(loss.detach().cpu().item()))
        preds = logits.argmax(dim=1)
        y_true.extend(yb.detach().cpu().numpy().tolist())
        y_pred.extend(preds.detach().cpu().numpy().tolist())

    return {
        "loss": float(np.mean(losses)) if losses else np.nan,
        "accuracy": float(accuracy_score(y_true, y_pred)) if y_true else np.nan,
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)) if y_true else np.nan,
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")) if y_true else np.nan,
    }


@torch.no_grad()
def predict_proba(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs_all = []
    y_all = []
    for xb, yb in loader:
        xb = xb.to(device, non_blocking=True)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)
        probs_all.append(probs.detach().cpu().numpy())
        y_all.append(yb.numpy())
    return np.concatenate(y_all, axis=0), np.concatenate(probs_all, axis=0)


def plot_history(history: pd.DataFrame, out_dir: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history["epoch"], history["train_loss"], label="Train")
    ax.plot(history["epoch"], history["val_loss"], label="Validation")
    ax.set_title("Paper-like SSVEPformer training loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_loss_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history["epoch"], history["train_accuracy"], label="Train accuracy")
    ax.plot(history["epoch"], history["val_accuracy"], label="Validation accuracy")
    ax.plot(history["epoch"], history["val_macro_f1"], label="Validation macro-F1")
    ax.set_title("Paper-like SSVEPformer training accuracy/F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_accuracy_curves.png", dpi=160)
    plt.close(fig)


def plot_confusion(cm: np.ndarray, labels: List[str], out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted command",
        ylabel="True command",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def safe_roc_auc(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> Tuple[float, float]:
    try:
        if n_classes <= 2:
            return float(roc_auc_score(y_true, probs[:, 1])), float(roc_auc_score(y_true, probs[:, 1]))
        return (
            float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro")),
            float(roc_auc_score(y_true, probs, multi_class="ovr", average="weighted")),
        )
    except Exception:
        return float("nan"), float("nan")


def metric_for_early_stop(row: Dict[str, float], name: str) -> float:
    if name == "val_loss":
        return -float(row["val_loss"])
    if name == "val_accuracy":
        return float(row["val_accuracy"])
    if name == "val_macro_f1":
        return float(row["val_macro_f1"])
    raise ValueError(f"Unknown early_metric: {name}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train a paper-like SSVEPformer on SSVEP spectral maps.")
    parser.add_argument("--input_npz", type=str, default="ssvep_processed/ssvep_dataset_raw_trials.npz")
    parser.add_argument("--metadata", type=str, default="ssvep_processed/ssvep_trial_metadata.csv")
    parser.add_argument("--output_dir", type=str, default="results/ssvepformer_paperlike_loso")
    parser.add_argument("--split_mode", choices=["stratified", "subject", "loso"], default="stratified")
    parser.add_argument("--test_subject", type=str, default=None, help="Subject ID to hold out when --split_mode loso is used.")
    parser.add_argument("--test_size", type=float, default=0.20)
    parser.add_argument("--val_size", type=float, default=0.20, help="Fraction of all data reserved for validation.")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--dropout", type=float, default=0.30, help="Paper uses 0.5; 0.3 is often easier for small project-scale runs.")
    parser.add_argument("--n_subencoders", type=int, default=2)
    parser.add_argument("--kernel_size", type=int, default=31)
    parser.add_argument("--hidden_multiplier", type=int, default=6)
    parser.add_argument("--fft_fmin", type=float, default=5.0)
    parser.add_argument("--fft_fmax", type=float, default=50.0)
    parser.add_argument("--spectrum_mode", choices=["logmag", "mag", "power", "complex"], default="logmag")
    parser.add_argument("--fft_chunk_size", type=int, default=32)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--early_metric", choices=["val_loss", "val_accuracy", "val_macro_f1"], default="val_macro_f1")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args(argv)

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    set_global_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device_str = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    if device_str == "auto":
        device_str = "cpu"
    if device_str == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available. Falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    X, y, meta, id_to_label, id_to_command, sfreq = load_npz_and_metadata(Path(args.input_npz), Path(args.metadata))
    n_trials, n_channels, n_times = X.shape
    n_classes = int(len(np.unique(y)))

    if not id_to_command:
        id_to_command = {int(c): f"CLASS_{int(c)}" for c in sorted(np.unique(y))}
    command_names = [id_to_command.get(i, f"CLASS_{i}") for i in range(n_classes)]
    label_names = [id_to_label.get(i, str(i)) for i in range(n_classes)]

    print("=" * 88)
    print("Paper-like SSVEPformer baseline")
    print("=" * 88)
    print(f"Input NPZ       : {args.input_npz}")
    print(f"Metadata        : {args.metadata}")
    print(f"X shape         : {X.shape}  (trials, channels, samples)")
    print(f"Sampling rate   : {sfreq:.2f} Hz")
    print(f"Duration        : {n_times / sfreq:.3f} s")
    print(f"Classes         : {n_classes}")
    print(f"Commands        : {command_names}")
    print(f"Split mode      : {args.split_mode}")
    if args.split_mode == "loso":
        print(f"Held-out subject: {args.test_subject}")
    print(f"FFT range       : {args.fft_fmin:.2f}-{args.fft_fmax:.2f} Hz")
    print(f"Spectrum mode   : {args.spectrum_mode}")
    print(f"Architecture    : Conv1d channel-combination + {args.n_subencoders} sub-encoders + MLP head")
    print(f"Early stopping  : {args.early_metric}")
    print(f"Device          : {device}")
    if device.type == "cuda":
        print(f"GPU             : {torch.cuda.get_device_name(0)}")
    print("=" * 88)

    train_idx, val_idx, test_idx = make_split(
        y=y,
        meta=meta,
        split_mode=args.split_mode,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
        test_subject=args.test_subject,
    )

    split_df = pd.DataFrame({"trial_index": np.arange(n_trials), "split": "unused"})
    split_df.loc[train_idx, "split"] = "train"
    split_df.loc[val_idx, "split"] = "validation"
    split_df.loc[test_idx, "split"] = "test"
    split_df = split_df.merge(meta, on="trial_index", how="left") if "trial_index" in meta.columns else split_df
    split_df.to_csv(out_dir / "split_metadata.csv", index=False)

    print(f"Train/val/test  : {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    if args.split_mode in {"subject", "loso"} and "subject" in meta.columns:
        print("Train subjects  :", sorted(meta.iloc[train_idx]["subject"].astype(str).unique().tolist()))
        print("Val subjects    :", sorted(meta.iloc[val_idx]["subject"].astype(str).unique().tolist()))
        print("Test subjects   :", sorted(meta.iloc[test_idx]["subject"].astype(str).unique().tolist()))

    X_train_td, X_val_td, X_test_td, td_mean, td_std = standardize_time_train_only(X[train_idx], X[val_idx], X[test_idx])
    np.savez_compressed(out_dir / "time_domain_standardization_stats.npz", mean=td_mean, std=td_std)

    print("Computing spectral maps...")
    X_train_sp, selected_freqs = compute_spectral_maps(
        X_train_td, sfreq=sfreq, fmin=args.fft_fmin, fmax=args.fft_fmax,
        spectrum_mode=args.spectrum_mode, chunk_size=args.fft_chunk_size
    )
    X_val_sp, _ = compute_spectral_maps(
        X_val_td, sfreq=sfreq, fmin=args.fft_fmin, fmax=args.fft_fmax,
        spectrum_mode=args.spectrum_mode, chunk_size=args.fft_chunk_size
    )
    X_test_sp, _ = compute_spectral_maps(
        X_test_td, sfreq=sfreq, fmin=args.fft_fmin, fmax=args.fft_fmax,
        spectrum_mode=args.spectrum_mode, chunk_size=args.fft_chunk_size
    )
    del X_train_td, X_val_td, X_test_td

    X_train_sp, X_val_sp, X_test_sp, sp_mean, sp_std = standardize_spectrum_train_only(X_train_sp, X_val_sp, X_test_sp)
    np.savez_compressed(
        out_dir / "spectral_standardization_stats.npz",
        mean=sp_mean,
        std=sp_std,
        selected_freqs_hz=selected_freqs,
    )

    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    input_channels = int(X_train_sp.shape[1])
    n_freq_bins = int(X_train_sp.shape[2])

    print(f"Spectral maps   : {X_train_sp.shape}  (train trials, spectral channels, frequency bins)")
    print(f"Selected bins   : {n_freq_bins} from {selected_freqs[0]:.2f} to {selected_freqs[-1]:.2f} Hz")
    print(f"Input channels  : {input_channels}")

    train_loader = DataLoader(
        SpectralMapDataset(X_train_sp, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        SpectralMapDataset(X_val_sp, y_val),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        SpectralMapDataset(X_test_sp, y_test),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = SSVEPformerPaperLike(
        input_channels=input_channels,
        n_freq_bins=n_freq_bins,
        n_classes=n_classes,
        n_subencoders=args.n_subencoders,
        kernel_size=args.kernel_size,
        dropout=args.dropout,
        hidden_multiplier=args.hidden_multiplier,
    ).to(device)

    print(f"Trainable params: {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(8, args.patience // 4), min_lr=1e-6
    )

    best_score = -float("inf")
    best_epoch = -1
    best_state = None
    stale_epochs = 0
    history_rows: List[Dict[str, float]] = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_one_epoch(model, train_loader, criterion, optimizer, device, grad_clip=args.grad_clip)
        val_metrics = run_one_epoch(model, val_loader, criterion, None, device)

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_balanced_accuracy": train_metrics["balanced_accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "lr": optimizer.param_groups[0]["lr"],
        }
        history_rows.append(row)

        score = metric_for_early_stop(row, args.early_metric)
        scheduler.step(score)
        improved = score > best_score + 1e-6

        if improved:
            best_score = score
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "n_channels_original": n_channels,
                    "input_channels": input_channels,
                    "n_times": n_times,
                    "n_classes": n_classes,
                    "n_freq_bins": n_freq_bins,
                    "selected_freqs_hz": selected_freqs,
                    "id_to_label": id_to_label,
                    "id_to_command": id_to_command,
                    "sfreq": sfreq,
                    "best_epoch": best_epoch,
                    "best_score": best_score,
                    "early_metric": args.early_metric,
                    "model_class": "SSVEPformerPaperLike",
                },
                out_dir / "ssvepformer_paperlike_best_checkpoint.pt",
            )
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"Epoch {epoch:03d} | "
                f"train loss {train_metrics['loss']:.4f} acc {train_metrics['accuracy']:.3f} | "
                f"val loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.3f} "
                f"f1 {val_metrics['macro_f1']:.3f} | lr {optimizer.param_groups[0]['lr']:.2e}"
            )

        if stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, best {args.early_metric} score {best_score:.6f}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    history = pd.DataFrame(history_rows)
    history.to_csv(out_dir / "training_history.csv", index=False)
    plot_history(history, out_dir)

    y_true, probs = predict_proba(model, test_loader, device)
    y_pred = probs.argmax(axis=1)
    conf = probs.max(axis=1)

    auc_macro, auc_weighted = safe_roc_auc(y_true, probs, n_classes)
    metrics = {
        "model": "SSVEPformerPaperLike",
        "description": "Paper-like SSVEPformer using spectral maps, Conv1d channel combination, residual spectral CNN/channel-MLP blocks, and MLP head",
        "split_mode": args.split_mode,
        "test_subject": str(args.test_subject) if args.test_subject is not None else "",
        "n_trials": int(n_trials),
        "n_channels_original": int(n_channels),
        "input_channels": int(input_channels),
        "n_times": int(n_times),
        "sampling_rate_hz": float(sfreq),
        "duration_seconds": float(n_times / sfreq),
        "fft_fmin_hz": float(args.fft_fmin),
        "fft_fmax_hz": float(args.fft_fmax),
        "n_freq_bins": int(n_freq_bins),
        "spectrum_mode": args.spectrum_mode,
        "dropout": float(args.dropout),
        "n_subencoders": int(args.n_subencoders),
        "kernel_size": int(args.kernel_size),
        "hidden_multiplier": int(args.hidden_multiplier),
        "early_metric": args.early_metric,
        "n_train": int(len(train_idx)),
        "n_validation": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "n_classes": int(n_classes),
        "commands": command_names,
        "best_epoch": int(best_epoch),
        "best_score": float(best_score),
        "trainable_parameters": count_parameters(model),
        "test_loss": float(log_loss(y_true, probs, labels=list(range(n_classes)))) if len(np.unique(y_true)) == n_classes else float("nan"),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "roc_auc_ovr_macro": auc_macro,
        "roc_auc_ovr_weighted": auc_weighted,
        "mean_confidence": float(np.mean(conf)),
        "median_confidence": float(np.median(conf)),
        "runtime_seconds": float(time.time() - start_time),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
    }

    pd.DataFrame([metrics]).to_csv(out_dir / "metrics.csv", index=False)
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(n_classes)),
        target_names=command_names,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(out_dir / "classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    pd.DataFrame(cm, index=command_names, columns=command_names).to_csv(out_dir / "confusion_matrix.csv")
    plot_confusion(cm, command_names, out_dir / "confusion_matrix.png", "Paper-like SSVEPformer command confusion matrix")

    pred_df = pd.DataFrame({
        "local_test_index": np.arange(len(y_true), dtype=int),
        "trial_index": test_idx.astype(int),
        "true_label_id": y_true.astype(int),
        "predicted_label_id": y_pred.astype(int),
        "true_label": [label_names[int(i)] for i in y_true],
        "predicted_label": [label_names[int(i)] for i in y_pred],
        "true_command": [command_names[int(i)] for i in y_true],
        "predicted_command": [command_names[int(i)] for i in y_pred],
        "confidence": conf,
        "correct": (y_true == y_pred).astype(int),
    })
    for class_id, cmd in enumerate(command_names):
        safe_cmd = str(cmd).replace(" ", "_").replace("/", "_")
        pred_df[f"prob_{class_id}_{safe_cmd}"] = probs[:, class_id]
    pred_df.to_csv(out_dir / "predictions.csv", index=False)

    torch.save(model.state_dict(), out_dir / "ssvepformer_paperlike_model_state_dict.pt")

    with open(out_dir / "ssvepformer_paperlike_summary.txt", "w", encoding="utf-8") as f:
        f.write("Paper-like SSVEPformer baseline summary\n")
        f.write("=======================================\n\n")
        f.write("Architecture follows the table: channel combination Conv1d, residual CNN/channel-MLP sub-encoders, MLP head.\n")
        f.write("Input EEG trials are converted to spectral maps with FFT. Default spectrum_mode is log-magnitude.\n\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        f.write("\nCommand mapping\n")
        for i, cmd in enumerate(command_names):
            f.write(f"{i}: label={label_names[i]} -> command={cmd}\n")
        f.write("\nSelected FFT bins\n")
        f.write(f"{selected_freqs[0]:.3f} Hz to {selected_freqs[-1]:.3f} Hz, n={len(selected_freqs)}\n")
        f.write("\nConfusion matrix rows=true, cols=predicted\n")
        f.write(pd.DataFrame(cm, index=command_names, columns=command_names).to_string())
        f.write("\n")

    print("\nTest metrics:")
    for key in ["accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa", "roc_auc_ovr_macro", "mean_confidence"]:
        print(f"{key:24s}: {metrics[key]:.6f}")

    print("\nSaved outputs:")
    print(f"- {out_dir / 'metrics.csv'}")
    print(f"- {out_dir / 'classification_report.csv'}")
    print(f"- {out_dir / 'confusion_matrix.png'}")
    print(f"- {out_dir / 'predictions.csv'}")
    print(f"- {out_dir / 'ssvepformer_paperlike_best_checkpoint.pt'}")
    print(f"- {out_dir / 'ssvepformer_paperlike_summary.txt'}")
    print("\nNext step: compare EEGNet vs paper-like SSVEPformer and optionally add FBCCA as a sanity-check baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
