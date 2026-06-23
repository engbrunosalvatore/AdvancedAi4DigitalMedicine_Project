"""
13-eegnet_baseline.py

Step 13 - EEGNet baseline for 4-class Motor Imagery EEG command decoding.

Protocol:
- session 0train -> train
- session 1test  -> held-out test
- internal validation split inside train only, used for early stopping

Input:
    processed/bciciv2a_preprocessed.npz

Run:
    python 13-eegnet_baseline.py

Outputs:
    results/eegnet_baseline/
"""
from __future__ import annotations

import argparse
import json
import os
import random
import warnings
from pathlib import Path
from typing import Any, Dict, List

# Windows/Anaconda safety for mixed scientific stacks.
# Set before importing numpy/scikit-learn/PyTorch to avoid OpenMP duplicate-runtime
# crashes in environments where libomp.dll and libiomp5md.dll coexist.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except Exception as exc:
    raise ImportError(
        "PyTorch is required for Step 13, but it could not be imported in this environment. "
        "This is usually a Windows/Anaconda DLL conflict or a corrupted PyTorch install. "
        "Try running in PowerShell first: "
        "$env:KMP_DUPLICATE_LIB_OK='TRUE'; $env:OMP_NUM_THREADS='1'; "
        "python -c \"import torch; print(torch.__version__)\""
    ) from exc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.model_selection import train_test_split


DEFAULT_CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
DEFAULT_COMMAND_NAMES = ["LEFT", "RIGHT", "STOP", "CONFIRM"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def decode_strings(values: np.ndarray) -> List[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.ravel(values)]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_npz(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing processed data file: {path}")
    data = np.load(path, allow_pickle=True)
    for key in ["X_train", "y_train", "X_test", "y_test"]:
        if key not in data.files:
            raise KeyError(f"Missing key in {path}: {key}")
    out: Dict[str, Any] = {
        "X_train": np.asarray(data["X_train"], dtype=np.float32),
        "y_train": np.asarray(data["y_train"], dtype=np.int64).ravel(),
        "X_test": np.asarray(data["X_test"], dtype=np.float32),
        "y_test": np.asarray(data["y_test"], dtype=np.int64).ravel(),
        "class_names": DEFAULT_CLASS_NAMES.copy(),
        "command_names": DEFAULT_COMMAND_NAMES.copy(),
    }
    if "class_names" in data.files:
        out["class_names"] = decode_strings(data["class_names"])
    if "command_names" in data.files:
        out["command_names"] = decode_strings(data["command_names"])
    if "channel_names" in data.files:
        out["channel_names"] = decode_strings(data["channel_names"])
    else:
        out["channel_names"] = [f"ch_{i}" for i in range(out["X_train"].shape[1])]
    return out


def eeg_tensor(X: np.ndarray) -> torch.Tensor:
    # numpy [trials, channels, samples] -> torch [trials, 1, channels, samples]
    return torch.from_numpy(X.astype(np.float32)).unsqueeze(1)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        TensorDataset(eeg_tensor(X), torch.from_numpy(y.astype(np.int64))),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
    )


class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args: Any, max_norm: float = 1.0, **kwargs: Any) -> None:
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class EEGNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 64,
        dropout_rate: float = 0.5,
        pool1: int = 4,
        pool2: int = 8,
        max_norm: float = 1.0,
    ) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            Conv2dWithConstraint(F1, F1 * D, kernel_size=(n_channels, 1), groups=F1, bias=False, max_norm=max_norm),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool1)),
            nn.Dropout(dropout_rate),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool2)),
            nn.Dropout(dropout_rate),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            out = self.block2(self.block1(dummy))
            self.flatten_dim = int(out.reshape(1, -1).shape[1])
        self.classifier = nn.Linear(self.flatten_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = x.reshape(x.size(0), -1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def evaluate(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    ys: List[np.ndarray] = []
    preds: List[np.ndarray] = []
    probas: List[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            proba = F.softmax(logits, dim=1)
            pred = torch.argmax(proba, dim=1)
            total_loss += float(loss.item()) * xb.size(0)
            ys.append(yb.cpu().numpy())
            preds.append(pred.cpu().numpy())
            probas.append(proba.cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    proba = np.concatenate(probas)
    return {
        "loss": float(total_loss / len(y_true)),
        "y_true": y_true,
        "y_pred": y_pred,
        "proba": proba,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
    }


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    patience: int,
    checkpoint_path: Path,
) -> pd.DataFrame:
    best_val_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    rows: List[Dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        ys: List[np.ndarray] = []
        preds: List[np.ndarray] = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * xb.size(0)
            ys.append(yb.cpu().numpy())
            preds.append(torch.argmax(logits, dim=1).detach().cpu().numpy())
        train_true = np.concatenate(ys)
        train_pred = np.concatenate(preds)
        val_stats = evaluate(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": float(total_loss / len(train_true)),
            "train_accuracy": float(accuracy_score(train_true, train_pred)),
            "train_balanced_accuracy": float(balanced_accuracy_score(train_true, train_pred)),
            "train_macro_f1": float(f1_score(train_true, train_pred, average="macro", zero_division=0)),
            "val_loss": val_stats["loss"],
            "val_accuracy": val_stats["accuracy"],
            "val_balanced_accuracy": val_stats["balanced_accuracy"],
            "val_macro_f1": val_stats["macro_f1"],
            "val_cohen_kappa": val_stats["cohen_kappa"],
        }
        rows.append(row)
        improved = row["val_loss"] < best_val_loss - 1e-6
        if improved:
            best_val_loss = row["val_loss"]
            best_epoch = epoch
            bad_epochs = 0
            torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "best_val_loss": best_val_loss}, checkpoint_path)
        else:
            bad_epochs += 1
        if epoch == 1 or epoch % 10 == 0 or improved:
            print(
                f"Epoch {epoch:03d} | train_loss={row['train_loss']:.4f} train_acc={row['train_accuracy']:.4f} | "
                f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.4f} val_f1={row['val_macro_f1']:.4f}"
            )
        if bad_epochs >= patience:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}.")
            break
    return pd.DataFrame(rows)


def roc_metrics(y_true: np.ndarray, proba: np.ndarray) -> Dict[str, float]:
    try:
        return {
            "roc_auc_ovr_macro": float(roc_auc_score(y_true, proba, multi_class="ovr", average="macro")),
            "roc_auc_ovr_weighted": float(roc_auc_score(y_true, proba, multi_class="ovr", average="weighted")),
        }
    except Exception:
        return {"roc_auc_ovr_macro": float("nan"), "roc_auc_ovr_weighted": float("nan")}


def save_training_curves(history: pd.DataFrame, output_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(history["epoch"], history["train_loss"], label="Train loss")
    ax.plot(history["epoch"], history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("EEGNet training loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_loss_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(history["epoch"], history["train_accuracy"], label="Train accuracy")
    ax.plot(history["epoch"], history["val_accuracy"], label="Validation accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("EEGNet training accuracy")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_accuracy_curves.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix(cm: np.ndarray, labels: List[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted command")
    ax.set_ylabel("True command")
    ax.set_title("EEGNet held-out test confusion matrix")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_roc(y_true: np.ndarray, proba: np.ndarray, labels: List[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))
    for i, label in enumerate(labels):
        try:
            y_bin = (y_true == i).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, proba[:, i])
            ax.plot(fpr, tpr, label=f"{label} AUC={auc(fpr, tpr):.3f}")
        except Exception:
            pass
    ax.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("EEGNet one-vs-rest ROC curves")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_predictions(y_true: np.ndarray, y_pred: np.ndarray, proba: np.ndarray, labels: List[str], path: Path) -> pd.DataFrame:
    rows = []
    for i in range(len(y_true)):
        row: Dict[str, Any] = {
            "sample_index": i,
            "true_class": int(y_true[i]),
            "true_command": labels[int(y_true[i])],
            "predicted_class": int(y_pred[i]),
            "predicted_command": labels[int(y_pred[i])],
            "confidence": float(np.max(proba[i])),
            "correct": bool(y_true[i] == y_pred[i]),
        }
        for j, label in enumerate(labels):
            row[f"prob_{label}"] = float(proba[i, j])
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def write_summary(path: Path, config: Dict[str, Any], metrics: Dict[str, Any], best_row: pd.Series, n_params: int) -> None:
    text = [
        "EEGNET BASELINE SUMMARY",
        "=" * 72,
        "",
        "Scope:",
        "- EEGNet-style deep learning baseline.",
        "- Fixed protocol: session 0train for training, session 1test for held-out testing.",
        "- Internal validation split used only for early stopping/checkpoint selection.",
        "- Held-out test evaluated once after training.",
        "",
        "Configuration:",
        json.dumps(config, indent=2),
        "",
        f"Trainable parameters: {n_params}",
        "",
        "Best validation epoch:",
        best_row.to_string(),
        "",
        "Held-out test metrics:",
        json.dumps(metrics, indent=2),
        "",
        "Interpretation guidance:",
        "- Compare this result with Raw LR, FBCSP, MDM and TS-LR under the same split.",
        "- Deep learning may underperform classical EEG-specific methods if cross-session shift is strong.",
        "- Inspect training curves for overfitting.",
    ]
    path.write_text("\n".join(text), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="EEGNet baseline for EEG Motor Imagery command decoding.")
    p.add_argument("--data_path", type=Path, default=Path("processed/bciciv2a_preprocessed.npz"))
    p.add_argument("--output_dir", type=Path, default=Path("results/eegnet_baseline"))
    p.add_argument("--validation_size", type=float, default=0.25)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--dropout_rate", type=float, default=0.5)
    p.add_argument("--F1", type=int, default=8)
    p.add_argument("--D", type=int, default=2)
    p.add_argument("--F2", type=int, default=16)
    p.add_argument("--kernel_length", type=int, default=64)
    p.add_argument("--pool1", type=int, default=4)
    p.add_argument("--pool2", type=int, default=8)
    p.add_argument("--max_norm", type=float, default=1.0)
    p.add_argument("--random_state", type=int, default=42)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "xpu"])
    return p.parse_args()


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        return torch.device("cpu")
    if arg == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    if arg == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        print("XPU requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(arg)


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    set_seed(args.random_state)
    device = resolve_device(args.device)

    print("\n" + "=" * 72)
    print("STEP 13 - EEGNET BASELINE")
    print("=" * 72)
    print(f"Data:             {args.data_path}")
    print(f"Output directory: {args.output_dir}")
    print(f"Device:           {device}")

    data = load_npz(args.data_path)
    X_train_full = data["X_train"]
    y_train_full = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    command_names = data["command_names"]
    n_channels = X_train_full.shape[1]
    n_samples = X_train_full.shape[2]
    n_classes = len(np.unique(y_train_full))

    print("\nData shapes")
    print("-" * 72)
    print(f"X_train_full: {X_train_full.shape}")
    print(f"X_test:       {X_test.shape}")
    print(f"commands:     {command_names}")

    idx = np.arange(len(y_train_full))
    tr_idx, val_idx = train_test_split(idx, test_size=args.validation_size, stratify=y_train_full, random_state=args.random_state)
    X_train, y_train = X_train_full[tr_idx], y_train_full[tr_idx]
    X_val, y_val = X_train_full[val_idx], y_train_full[val_idx]

    print("\nInternal split")
    print("-" * 72)
    print(f"Internal train trials: {len(y_train)}")
    print(f"Validation trials:     {len(y_val)}")
    print(f"Held-out test trials:  {len(y_test)}")

    train_loader = make_loader(X_train, y_train, args.batch_size, True)
    val_loader = make_loader(X_val, y_val, args.batch_size, False)
    test_loader = make_loader(X_test, y_test, args.batch_size, False)

    model = EEGNet(
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes,
        F1=args.F1,
        D=args.D,
        F2=args.F2,
        kernel_length=args.kernel_length,
        dropout_rate=args.dropout_rate,
        pool1=args.pool1,
        pool2=args.pool2,
        max_norm=args.max_norm,
    ).to(device)
    n_params = count_parameters(model)
    print("\nModel")
    print("-" * 72)
    print(model)
    print(f"Trainable parameters: {n_params}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    checkpoint_path = args.output_dir / "eegnet_best_checkpoint.pt"

    print("\nTraining EEGNet...")
    history = train(model, train_loader, val_loader, criterion, optimizer, device, args.epochs, args.patience, checkpoint_path)
    history.to_csv(args.output_dir / "training_history.csv", index=False)
    save_training_curves(history, args.output_dir)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_eval = evaluate(model, val_loader, criterion, device)
    test_eval = evaluate(model, test_loader, criterion, device)

    y_pred = test_eval["y_pred"]
    proba = test_eval["proba"]
    roc = roc_metrics(y_test, proba)
    metrics: Dict[str, Any] = {
        "model": "EEGNet",
        "setting": "pooled_cross_session",
        "n_train_internal": int(len(y_train)),
        "n_validation": int(len(y_val)),
        "n_test": int(len(y_test)),
        "best_epoch": int(checkpoint["epoch"]),
        "test_loss": float(test_eval["loss"]),
        "accuracy": float(test_eval["accuracy"]),
        "balanced_accuracy": float(test_eval["balanced_accuracy"]),
        "macro_f1": float(test_eval["macro_f1"]),
        "cohen_kappa": float(test_eval["cohen_kappa"]),
        "roc_auc_ovr_macro": roc["roc_auc_ovr_macro"],
        "roc_auc_ovr_weighted": roc["roc_auc_ovr_weighted"],
        "validation_loss_at_best_loaded": float(val_eval["loss"]),
        "validation_accuracy_at_best_loaded": float(val_eval["accuracy"]),
        "validation_macro_f1_at_best_loaded": float(val_eval["macro_f1"]),
        "trainable_parameters": int(n_params),
    }

    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame([metrics]).to_csv(args.output_dir / "metrics.csv", index=False)
    pd.DataFrame(classification_report(y_test, y_pred, target_names=command_names, output_dict=True, zero_division=0)).T.to_csv(args.output_dir / "classification_report.csv")

    cm = confusion_matrix(y_test, y_pred, labels=np.arange(n_classes))
    pd.DataFrame(cm, index=[f"true_{c}" for c in command_names], columns=[f"pred_{c}" for c in command_names]).to_csv(args.output_dir / "confusion_matrix.csv")
    save_confusion_matrix(cm, command_names, args.output_dir / "confusion_matrix.png")
    save_roc(y_test, proba, command_names, args.output_dir / "roc_curves.png")
    save_predictions(y_test, y_pred, proba, command_names, args.output_dir / "predictions.csv")

    torch.save({
        "model_state_dict": model.state_dict(),
        "args": vars(args),
        "metrics": metrics,
        "n_channels": n_channels,
        "n_samples": n_samples,
        "n_classes": n_classes,
        "command_names": command_names,
    }, args.output_dir / "eegnet_model.pt")

    config = vars(args).copy()
    config["data_path"] = str(args.data_path)
    config["output_dir"] = str(args.output_dir)
    config["device_resolved"] = str(device)
    config["command_names"] = command_names
    config["n_channels"] = n_channels
    config["n_samples"] = n_samples
    config["n_classes"] = n_classes
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    best_row = history.loc[int(history["val_loss"].idxmin())]
    write_summary(args.output_dir / "eegnet_summary.txt", config, metrics, best_row, n_params)

    print("\nBest validation epoch")
    print("-" * 72)
    print(best_row.to_string())
    print("\nHeld-out test metrics")
    print("-" * 72)
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}" if isinstance(v, float) else f"{k}: {v}")

    print("\nKey output files")
    print("-" * 72)
    for name in [
        "metrics.json", "metrics.csv", "classification_report.csv", "confusion_matrix.csv",
        "confusion_matrix.png", "roc_curves.png", "training_history.csv",
        "training_loss_curves.png", "training_accuracy_curves.png", "predictions.csv",
        "eegnet_best_checkpoint.pt", "eegnet_model.pt", "eegnet_summary.txt",
    ]:
        print(f"- {args.output_dir / name}")
    print(f"\nResults saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        main()
