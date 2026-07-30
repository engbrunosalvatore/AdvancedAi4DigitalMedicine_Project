#!/usr/bin/env python
"""
20-ssvep_eegnet_baseline.py

Deep-learning sanity baseline for SSVEP EEG command decoding.

This script trains EEGNet directly on trial-wise SSVEP EEG time series:
    X_test trial -> EEGNet -> frequency/class prediction -> assistive command

Expected input from 19-ssvep_dataset.py:
    ssvep_processed/ssvep_dataset_raw_trials.npz
    ssvep_processed/ssvep_trial_metadata.csv

Default output:
    results/ssvep_eegnet_baseline/

Examples
--------
# Quick GPU run
python 20-ssvep_eegnet_baseline.py --device cuda --epochs 150 --batch_size 32

# Slower but more conservative
python 20-ssvep_eegnet_baseline.py --device cuda --epochs 300 --patience 50 --batch_size 16

# Subject-holdout split if metadata contains subject ids
python 20-ssvep_eegnet_baseline.py --split_mode subject --device cuda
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
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit, train_test_split

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


RANDOM_STATE = 42


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic enough for reproducibility; benchmark helps performance with fixed shapes.
    torch.backends.cudnn.benchmark = True


class EEGTrialDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.X.shape[0])

    def __getitem__(self, idx: int):
        # Shape expected by Conv2d EEGNet: (1, channels, time)
        return self.X[idx].unsqueeze(0), self.y[idx]


class EEGNetSSVEP(nn.Module):
    """Compact EEGNet-style model for SSVEP trial-wise EEG.

    Input shape: (batch, 1, n_channels, n_times)
    """

    def __init__(
        self,
        n_channels: int,
        n_times: int,
        n_classes: int,
        kernel_length: int = 125,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        dropout: float = 0.50,
    ):
        super().__init__()
        self.n_channels = int(n_channels)
        self.n_times = int(n_times)
        self.n_classes = int(n_classes)
        self.kernel_length = int(kernel_length)
        self.F1 = int(F1)
        self.D = int(D)
        self.F2 = int(F2)

        pad = kernel_length // 2

        self.firstconv = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, kernel_length), padding=(0, pad), bias=False),
            nn.BatchNorm2d(F1),
        )

        self.depthwise = nn.Sequential(
            nn.Conv2d(
                F1,
                F1 * D,
                kernel_size=(n_channels, 1),
                groups=F1,
                bias=False,
            ),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
        )

        self.separable = nn.Sequential(
            nn.Conv2d(
                F1 * D,
                F1 * D,
                kernel_size=(1, 16),
                padding=(0, 8),
                groups=F1 * D,
                bias=False,
            ),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_times)
            n_flat = self._forward_features(dummy).shape[1]

        self.classifier = nn.Linear(n_flat, n_classes)

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.firstconv(x)
        x = self.depthwise(x)
        x = self.separable(x)
        return torch.flatten(x, start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._forward_features(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def load_npz_and_metadata(npz_path: Path, meta_path: Path) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[int, str], Dict[int, str], float]:
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing NPZ file: {npz_path}. Run 19-ssvep_dataset.py first.")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata CSV: {meta_path}. Run 19-ssvep_dataset.py first.")

    data = np.load(npz_path, allow_pickle=False)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    sfreq = float(np.asarray(data["sfreq"]).item())

    def parse_json_array(name: str) -> Dict[int, str]:
        if name not in data.files:
            return {}
        raw = str(np.asarray(data[name]).item())
        parsed = json.loads(raw)
        return {int(k): str(v) for k, v in parsed.items()}

    id_to_label = parse_json_array("id_to_label_json")
    id_to_command = parse_json_array("id_to_command_json")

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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    indices = np.arange(len(y))

    if split_mode == "stratified":
        trainval_idx, test_idx = train_test_split(
            indices,
            test_size=test_size,
            random_state=seed,
            stratify=y,
        )
        y_trainval = y[trainval_idx]
        val_relative = val_size / (1.0 - test_size)
        train_idx, val_idx = train_test_split(
            trainval_idx,
            test_size=val_relative,
            random_state=seed,
            stratify=y_trainval,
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


def standardize_train_only(X_train: np.ndarray, X_val: np.ndarray, X_test: np.ndarray, eps: float = 1e-6):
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


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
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
    ax.set_title("SSVEP EEGNet training loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "training_loss_curves.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(history["epoch"], history["train_accuracy"], label="Train accuracy")
    ax.plot(history["epoch"], history["val_accuracy"], label="Validation accuracy")
    ax.set_title("SSVEP EEGNet training accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Train EEGNet directly on SSVEP EEG trials.")
    parser.add_argument("--input_npz", type=str, default="ssvep_processed/ssvep_dataset_raw_trials.npz")
    parser.add_argument("--metadata", type=str, default="ssvep_processed/ssvep_trial_metadata.csv")
    parser.add_argument("--output_dir", type=str, default="results/ssvep_eegnet_baseline")
    parser.add_argument("--split_mode", choices=["stratified", "subject"], default="stratified")
    parser.add_argument("--test_size", type=float, default=0.20)
    parser.add_argument("--val_size", type=float, default=0.20, help="Fraction of all data reserved for validation.")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--dropout", type=float, default=0.50)
    parser.add_argument("--kernel_length", type=int, default=125)
    parser.add_argument("--F1", type=int, default=8)
    parser.add_argument("--D", type=int, default=2)
    parser.add_argument("--F2", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args(argv)

    # OpenMP workaround that is harmless in most setups.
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

    print("=" * 80)
    print("SSVEP EEGNet baseline")
    print("=" * 80)
    print(f"Input NPZ       : {args.input_npz}")
    print(f"Metadata        : {args.metadata}")
    print(f"X shape         : {X.shape}  (trials, channels, samples)")
    print(f"Sampling rate   : {sfreq:.2f} Hz")
    print(f"Duration        : {n_times / sfreq:.3f} s")
    print(f"Classes         : {n_classes}")
    print(f"Commands        : {command_names}")
    print(f"Split mode      : {args.split_mode}")
    print(f"Device          : {device}")
    if device.type == "cuda":
        print(f"GPU             : {torch.cuda.get_device_name(0)}")
    print("=" * 80)

    train_idx, val_idx, test_idx = make_split(
        y=y,
        meta=meta,
        split_mode=args.split_mode,
        test_size=args.test_size,
        val_size=args.val_size,
        seed=args.seed,
    )

    split_df = pd.DataFrame({"trial_index": np.arange(n_trials), "split": "unused"})
    split_df.loc[train_idx, "split"] = "train"
    split_df.loc[val_idx, "split"] = "validation"
    split_df.loc[test_idx, "split"] = "test"
    split_df = split_df.merge(meta, on="trial_index", how="left") if "trial_index" in meta.columns else split_df
    split_df.to_csv(out_dir / "split_metadata.csv", index=False)

    print(f"Train/val/test  : {len(train_idx)} / {len(val_idx)} / {len(test_idx)}")
    if args.split_mode == "subject" and "subject" in meta.columns:
        print("Train subjects  :", sorted(meta.iloc[train_idx]["subject"].astype(str).unique().tolist()))
        print("Val subjects    :", sorted(meta.iloc[val_idx]["subject"].astype(str).unique().tolist()))
        print("Test subjects   :", sorted(meta.iloc[test_idx]["subject"].astype(str).unique().tolist()))

    X_train, X_val, X_test, mean, std = standardize_train_only(X[train_idx], X[val_idx], X[test_idx])
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    np.savez_compressed(out_dir / "standardization_stats.npz", mean=mean, std=std)

    train_loader = DataLoader(
        EEGTrialDataset(X_train, y_train),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        EEGTrialDataset(X_val, y_val),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        EEGTrialDataset(X_test, y_test),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = EEGNetSSVEP(
        n_channels=n_channels,
        n_times=n_times,
        n_classes=n_classes,
        kernel_length=args.kernel_length,
        F1=args.F1,
        D=args.D,
        F2=args.F2,
        dropout=args.dropout,
    ).to(device)

    print(f"Trainable params: {count_parameters(model)}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_loss = float("inf")
    best_epoch = -1
    best_state = None
    stale_epochs = 0
    history_rows = []
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_one_epoch(model, train_loader, criterion, optimizer, device)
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
        }
        history_rows.append(row)

        improved = val_metrics["loss"] < best_val_loss - 1e-6
        if improved:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "n_channels": n_channels,
                    "n_times": n_times,
                    "n_classes": n_classes,
                    "id_to_label": id_to_label,
                    "id_to_command": id_to_command,
                    "sfreq": sfreq,
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                },
                out_dir / "ssvep_eegnet_best_checkpoint.pt",
            )
        else:
            stale_epochs += 1

        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"Epoch {epoch:03d} | "
                f"train loss {train_metrics['loss']:.4f} acc {train_metrics['accuracy']:.3f} | "
                f"val loss {val_metrics['loss']:.4f} acc {val_metrics['accuracy']:.3f} f1 {val_metrics['macro_f1']:.3f}"
            )

        if stale_epochs >= args.patience:
            print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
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
        "model": "SSVEP_EEGNet",
        "split_mode": args.split_mode,
        "n_trials": int(n_trials),
        "n_channels": int(n_channels),
        "n_times": int(n_times),
        "sampling_rate_hz": float(sfreq),
        "duration_seconds": float(n_times / sfreq),
        "n_train": int(len(train_idx)),
        "n_validation": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "n_classes": int(n_classes),
        "commands": command_names,
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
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
    plot_confusion(cm, command_names, out_dir / "confusion_matrix.png", "SSVEP EEGNet command confusion matrix")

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

    torch.save(model.state_dict(), out_dir / "ssvep_eegnet_model_state_dict.pt")

    with open(out_dir / "ssvep_eegnet_summary.txt", "w", encoding="utf-8") as f:
        f.write("SSVEP EEGNet baseline summary\n")
        f.write("=============================\n\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        f.write("\nCommand mapping\n")
        for i, cmd in enumerate(command_names):
            f.write(f"{i}: label={label_names[i]} -> command={cmd}\n")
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
    print(f"- {out_dir / 'ssvep_eegnet_best_checkpoint.pt'}")
    print(f"- {out_dir / 'ssvep_eegnet_summary.txt'}")
    print("\nNext recommended deep model for SSVEP: Compact-CNN / SSVEP-CNN, then compare against FBCCA.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
