"""
12-reject_option_validated.py

Step 12 - Validated reject option for the EEG/BCI TS-LR model.

Goal
----
Add a reject / NO COMMAND state to the Riemannian TS-LR classifier without
choosing the confidence threshold on the held-out test set.

Protocol
--------
Fixed project split:
    session 0train -> training data
    session 1test  -> held-out test data

This script:
1. Loads processed/bciciv2a_csp_ready.npz.
2. Creates an internal stratified train/validation split inside the training set only.
3. Trains TS-LR on the internal training split.
4. Selects the confidence threshold using validation only.
5. Retrains TS-LR on the full original training set.
6. Applies the selected threshold once to the held-out test set.
7. Saves metrics, predictions, calibration analysis, and plots.

Model
-----
OAS covariance -> Riemannian Tangent Space -> Logistic Regression

Decision rule
-------------
For each EEG trial:
    confidence = max predicted probability

If confidence >= threshold:
    execute predicted command

If confidence < threshold:
    reject as NO_COMMAND

Important
---------
The held-out test set is never used to choose the threshold.

Run
---
    python 12-reject_option_validated.py

Useful options
--------------
    python 12-reject_option_validated.py --target_accepted_accuracy 0.75
    python 12-reject_option_validated.py --validation_size 0.25
    python 12-reject_option_validated.py --threshold_step 0.025

Outputs
-------
    results/reject_option_validated/
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

try:
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "pyriemann is required for this script. Install it in the eeg-mi environment before running Step 12."
    ) from exc


DEFAULT_CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
DEFAULT_COMMAND_NAMES = ["LEFT", "RIGHT", "STOP", "CONFIRM"]
REJECT_LABEL = "NO_COMMAND"


# =============================================================================
# Generic utilities
# =============================================================================


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def decode_strings(values: np.ndarray) -> List[str]:
    out: List[str] = []
    for value in np.ravel(values):
        if isinstance(value, bytes):
            out.append(value.decode("utf-8"))
        else:
            out.append(str(value))
    return out


def load_processed_data(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing processed data file: {path}")

    data = np.load(path, allow_pickle=True)
    required = ["X_train", "y_train", "X_test", "y_test"]
    missing = [key for key in required if key not in data.files]
    if missing:
        raise KeyError(f"Missing keys in {path}: {missing}")

    out: Dict[str, Any] = {
        "X_train": np.asarray(data["X_train"], dtype=np.float64),
        "y_train": np.asarray(data["y_train"], dtype=int).ravel(),
        "X_test": np.asarray(data["X_test"], dtype=np.float64),
        "y_test": np.asarray(data["y_test"], dtype=int).ravel(),
        "class_names": DEFAULT_CLASS_NAMES.copy(),
        "command_names": DEFAULT_COMMAND_NAMES.copy(),
    }

    if "class_names" in data.files:
        out["class_names"] = decode_strings(data["class_names"])
    if "command_names" in data.files:
        out["command_names"] = decode_strings(data["command_names"])
    if "subjects_train" in data.files:
        out["subjects_train"] = np.asarray(data["subjects_train"]).ravel()
    if "subjects_test" in data.files:
        out["subjects_test"] = np.asarray(data["subjects_test"]).ravel()

    return out


def make_ts_lr_pipeline(
    covariance_estimator: str = "oas",
    metric: str = "riemann",
    logistic_c: float = 1.0,
    logistic_max_iter: int = 3000,
    random_state: int = 42,
) -> Any:
    return make_pipeline(
        Covariances(estimator=covariance_estimator),
        TangentSpace(metric=metric),
        LogisticRegression(
            C=logistic_c,
            max_iter=logistic_max_iter,
            solver="lbfgs",
            class_weight=None,
            random_state=random_state,
        ),
    )


def get_confidence_outputs(model: Any, X: np.ndarray) -> Dict[str, np.ndarray]:
    proba = np.asarray(model.predict_proba(X), dtype=float)
    y_pred = np.argmax(proba, axis=1)
    confidence = np.max(proba, axis=1)
    return {"proba": proba, "y_pred": y_pred, "confidence": confidence}


def one_hot(y: np.ndarray, n_classes: int) -> np.ndarray:
    y = np.asarray(y, dtype=int).ravel()
    mat = np.zeros((len(y), n_classes), dtype=float)
    mat[np.arange(len(y)), y] = 1.0
    return mat


# =============================================================================
# Selective classification metrics
# =============================================================================


def accepted_mask_from_threshold(confidence: np.ndarray, threshold: float) -> np.ndarray:
    return np.asarray(confidence >= threshold, dtype=bool)


def safe_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    try:
        return float(balanced_accuracy_score(y_true, y_pred))
    except Exception:
        return float("nan")


def compute_selective_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    threshold: float,
    n_classes: int,
) -> Dict[str, Any]:
    accepted = accepted_mask_from_threshold(confidence, threshold)
    rejected = ~accepted

    n_total = int(len(y_true))
    n_accepted = int(np.sum(accepted))
    n_rejected = int(np.sum(rejected))
    coverage = float(n_accepted / n_total) if n_total > 0 else 0.0
    rejection_rate = float(n_rejected / n_total) if n_total > 0 else 0.0

    if n_accepted > 0:
        accepted_accuracy = float(accuracy_score(y_true[accepted], y_pred[accepted]))
        accepted_balanced_accuracy = safe_balanced_accuracy(y_true[accepted], y_pred[accepted])
        accepted_macro_f1 = float(
            f1_score(y_true[accepted], y_pred[accepted], average="macro", zero_division=0)
        )
        accepted_kappa = float(cohen_kappa_score(y_true[accepted], y_pred[accepted]))
        selective_risk = float(1.0 - accepted_accuracy)
        mean_confidence_accepted = float(np.mean(confidence[accepted]))
        median_confidence_accepted = float(np.median(confidence[accepted]))
    else:
        accepted_accuracy = np.nan
        accepted_balanced_accuracy = np.nan
        accepted_macro_f1 = np.nan
        accepted_kappa = np.nan
        selective_risk = np.nan
        mean_confidence_accepted = np.nan
        median_confidence_accepted = np.nan

    if n_rejected > 0:
        rejected_would_have_been_accuracy = float(accuracy_score(y_true[rejected], y_pred[rejected]))
        mean_confidence_rejected = float(np.mean(confidence[rejected]))
        median_confidence_rejected = float(np.median(confidence[rejected]))
    else:
        rejected_would_have_been_accuracy = np.nan
        mean_confidence_rejected = np.nan
        median_confidence_rejected = np.nan

    return {
        "threshold": float(threshold),
        "n_total": n_total,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
        "coverage": coverage,
        "rejection_rate": rejection_rate,
        "accepted_accuracy": accepted_accuracy,
        "accepted_balanced_accuracy": accepted_balanced_accuracy,
        "accepted_macro_f1": accepted_macro_f1,
        "accepted_kappa": accepted_kappa,
        "selective_risk": selective_risk,
        "rejected_would_have_been_accuracy": rejected_would_have_been_accuracy,
        "mean_confidence_accepted": mean_confidence_accepted,
        "median_confidence_accepted": median_confidence_accepted,
        "mean_confidence_rejected": mean_confidence_rejected,
        "median_confidence_rejected": median_confidence_rejected,
    }


def threshold_grid(min_threshold: float, max_threshold: float, step: float) -> np.ndarray:
    if step <= 0:
        raise ValueError("threshold_step must be positive.")
    if min_threshold < 0 or max_threshold > 1 or min_threshold > max_threshold:
        raise ValueError("Threshold range must satisfy 0 <= min <= max <= 1.")
    grid = np.arange(min_threshold, max_threshold + step / 2.0, step)
    grid = grid[(grid >= min_threshold - 1e-12) & (grid <= max_threshold + 1e-12)]
    return np.unique(np.round(grid, 6))


def evaluate_threshold_grid(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    thresholds: np.ndarray,
    n_classes: int,
) -> pd.DataFrame:
    rows = [compute_selective_metrics(y_true, y_pred, confidence, float(t), n_classes) for t in thresholds]
    return pd.DataFrame(rows)


def select_threshold_on_validation(
    validation_curve: pd.DataFrame,
    target_accepted_accuracy: float,
    min_coverage: float,
) -> Tuple[float, str, pd.DataFrame]:
    curve = validation_curve.copy()

    valid = curve[
        (curve["n_accepted"] > 0)
        & (curve["accepted_accuracy"].notna())
        & (curve["accepted_accuracy"] >= target_accepted_accuracy)
        & (curve["coverage"] >= min_coverage)
    ].copy()

    if not valid.empty:
        chosen = valid.sort_values(
            ["coverage", "accepted_accuracy", "threshold"],
            ascending=[False, False, True],
        ).iloc[0]
        reason = (
            "Selected on validation: maximum coverage among thresholds with "
            f"accepted_accuracy >= {target_accepted_accuracy:.3f} and coverage >= {min_coverage:.3f}."
        )
    else:
        relaxed = curve[(curve["n_accepted"] > 0) & (curve["accepted_accuracy"].notna())].copy()
        if relaxed.empty:
            raise RuntimeError("No threshold accepted any validation sample.")
        chosen = relaxed.sort_values(
            ["accepted_accuracy", "coverage", "threshold"],
            ascending=[False, False, True],
        ).iloc[0]
        reason = (
            "Fallback selected on validation: no threshold satisfied the target accepted accuracy "
            "and minimum coverage. Chose highest accepted_accuracy, breaking ties by coverage."
        )

    selected = pd.DataFrame([chosen.to_dict()])
    selected["selection_reason"] = reason
    selected["target_accepted_accuracy"] = float(target_accepted_accuracy)
    selected["min_coverage"] = float(min_coverage)
    return float(chosen["threshold"]), reason, selected


# =============================================================================
# Calibration metrics
# =============================================================================


def multiclass_brier_score(y_true: np.ndarray, proba: np.ndarray) -> float:
    y_oh = one_hot(y_true, proba.shape[1])
    return float(np.mean(np.sum((proba - y_oh) ** 2, axis=1)))


def expected_calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: np.ndarray,
    n_bins: int = 10,
) -> Tuple[float, pd.DataFrame]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    rows: List[Dict[str, Any]] = []
    ece = 0.0
    n = len(y_true)

    for bin_index in range(n_bins):
        lower = bins[bin_index]
        upper = bins[bin_index + 1]
        if bin_index == n_bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)

        count = int(np.sum(mask))
        if count > 0:
            bin_accuracy = float(np.mean(y_pred[mask] == y_true[mask]))
            bin_confidence = float(np.mean(confidence[mask]))
            gap = float(abs(bin_accuracy - bin_confidence))
            weight = float(count / n)
            ece += weight * gap
        else:
            bin_accuracy = np.nan
            bin_confidence = np.nan
            gap = np.nan
            weight = 0.0

        rows.append(
            {
                "bin_index": bin_index,
                "bin_lower": float(lower),
                "bin_upper": float(upper),
                "count": count,
                "fraction": weight,
                "accuracy": bin_accuracy,
                "mean_confidence": bin_confidence,
                "abs_gap": gap,
            }
        )

    return float(ece), pd.DataFrame(rows)


def calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    confidence: np.ndarray,
    split_name: str,
    n_bins: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    brier = multiclass_brier_score(y_true, proba)
    ece, reliability = expected_calibration_error(y_true, y_pred, confidence, n_bins=n_bins)

    try:
        ll = float(log_loss(y_true, proba, labels=np.arange(proba.shape[1])))
    except Exception:
        ll = np.nan

    metrics = pd.DataFrame(
        [
            {
                "split": split_name,
                "n_samples": int(len(y_true)),
                "accuracy": float(accuracy_score(y_true, y_pred)),
                "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
                "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
                "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
                "mean_confidence": float(np.mean(confidence)),
                "median_confidence": float(np.median(confidence)),
                "multiclass_brier_score": brier,
                "ece": ece,
                "log_loss": ll,
            }
        ]
    )

    reliability.insert(0, "split", split_name)
    return metrics, reliability


# =============================================================================
# Output tables and plots
# =============================================================================


def build_predictions_frame(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    proba: np.ndarray,
    confidence: np.ndarray,
    threshold: float,
    command_names: List[str],
    sample_indices: Optional[np.ndarray] = None,
    subjects: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    accepted = accepted_mask_from_threshold(confidence, threshold)

    if sample_indices is None:
        sample_indices = np.arange(len(y_true))

    rows: List[Dict[str, Any]] = []
    for i in range(len(y_true)):
        true_idx = int(y_true[i])
        pred_idx = int(y_pred[i])
        row: Dict[str, Any] = {
            "sample_index": int(sample_indices[i]),
            "true_class": true_idx,
            "true_command": command_names[true_idx],
            "predicted_class": pred_idx,
            "predicted_command": command_names[pred_idx],
            "confidence": float(confidence[i]),
            "threshold": float(threshold),
            "accepted": bool(accepted[i]),
            "executed_command": command_names[pred_idx] if accepted[i] else REJECT_LABEL,
            "correct_if_accepted": bool((pred_idx == true_idx) and accepted[i]),
            "would_be_correct_without_reject": bool(pred_idx == true_idx),
        }
        for class_index, command in enumerate(command_names):
            row[f"prob_{command}"] = float(proba[i, class_index])
        if subjects is not None:
            row["subject"] = subjects[i]
        rows.append(row)

    return pd.DataFrame(rows)


def summarize_rejections_by_class(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for true_command, group in predictions.groupby("true_command"):
        n = int(len(group))
        n_accepted = int(group["accepted"].sum())
        n_rejected = int(n - n_accepted)
        if n_accepted > 0:
            accepted_acc = float(group.loc[group["accepted"], "correct_if_accepted"].mean())
        else:
            accepted_acc = np.nan

        rows.append(
            {
                "true_command": true_command,
                "n_total": n,
                "n_accepted": n_accepted,
                "n_rejected": n_rejected,
                "coverage": float(n_accepted / n) if n else 0.0,
                "rejection_rate": float(n_rejected / n) if n else 0.0,
                "accepted_accuracy": accepted_acc,
                "would_be_accuracy_without_reject": float(group["would_be_correct_without_reject"].mean()) if n else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values("true_command").reset_index(drop=True)


def save_curve_plot(
    validation_curve: pd.DataFrame,
    test_curve: pd.DataFrame,
    chosen_threshold: float,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))

    ax.plot(validation_curve["coverage"], validation_curve["accepted_accuracy"], marker="o", label="Validation")
    ax.plot(test_curve["coverage"], test_curve["accepted_accuracy"], marker="o", label="Held-out test")

    val_selected = validation_curve.iloc[(validation_curve["threshold"] - chosen_threshold).abs().argmin()]
    test_selected = test_curve.iloc[(test_curve["threshold"] - chosen_threshold).abs().argmin()]

    ax.scatter([val_selected["coverage"]], [val_selected["accepted_accuracy"]], s=100, label=f"Selected on validation={chosen_threshold:.3f}")
    ax.scatter([test_selected["coverage"]], [test_selected["accepted_accuracy"]], s=100, label=f"Applied to test={chosen_threshold:.3f}")

    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accepted accuracy")
    ax.set_title("Coverage vs accepted accuracy")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_threshold_plot(
    validation_curve: pd.DataFrame,
    test_curve: pd.DataFrame,
    chosen_threshold: float,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(validation_curve["threshold"], validation_curve["accepted_accuracy"], marker="o", label="Validation accepted accuracy")
    ax.plot(validation_curve["threshold"], validation_curve["coverage"], marker="o", label="Validation coverage")
    ax.plot(test_curve["threshold"], test_curve["accepted_accuracy"], marker="o", linestyle="--", label="Test accepted accuracy")
    ax.plot(test_curve["threshold"], test_curve["coverage"], marker="o", linestyle="--", label="Test coverage")
    ax.axvline(chosen_threshold, linestyle=":", label=f"Selected threshold={chosen_threshold:.3f}")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Metric value")
    ax.set_title("Threshold selection diagnostics")
    ax.set_ylim(0.0, 1.02)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_reliability_diagram(reliability: pd.DataFrame, output_path: Path, title: str) -> None:
    plot_data = reliability[reliability["count"] > 0].copy()
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot([0, 1], [0, 1], linestyle="--", label="Perfect calibration")
    ax.plot(plot_data["mean_confidence"], plot_data["accuracy"], marker="o", label="Model")
    ax.set_xlabel("Mean confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrix_plot(matrix: np.ndarray, labels: List[str], output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(matrix)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted command")
    ax.set_ylabel("True command")
    ax.set_title(title)

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(int(matrix[i, j])), ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Summary and console output
# =============================================================================


def save_summary(
    output_path: Path,
    config: Dict[str, Any],
    validation_selected: pd.DataFrame,
    test_selected_metrics: Dict[str, Any],
    full_test_metrics: pd.DataFrame,
    calibration: pd.DataFrame,
    rejection_by_class: pd.DataFrame,
) -> None:
    reason = str(validation_selected.iloc[0]["selection_reason"])

    lines: List[str] = [
        "VALIDATED REJECT OPTION SUMMARY",
        "=" * 72,
        "",
        "Scope:",
        "- Model: Riemannian TS-LR.",
        "- Decision rule: accept predicted command only when max probability >= selected threshold.",
        "- Rejected predictions are assigned to NO_COMMAND.",
        "- The confidence threshold is selected on internal validation only.",
        "- The held-out test set is used once for final evaluation.",
        "",
        "Configuration:",
        json.dumps(config, indent=2),
        "",
        "Selected validation threshold:",
        validation_selected.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        f"Selection reason: {reason}",
        "",
        "Held-out test result at selected threshold:",
        pd.DataFrame([test_selected_metrics]).to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "Full test performance without reject:",
        full_test_metrics.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "Calibration metrics:",
        calibration.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "Rejection summary by true command:",
        rejection_by_class.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "Interpretation guidance:",
        "- Higher thresholds usually increase accepted accuracy but lower coverage.",
        "- Coverage is the fraction of EEG trials for which the model executes a command.",
        "- Rejection rate is the fraction assigned to NO_COMMAND.",
        "- Accepted accuracy is computed only among accepted commands.",
        "- Selective risk is 1 - accepted accuracy.",
        "- This analysis evaluates reliability of command execution, not real-time closed-loop control.",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def print_main_results(
    validation_selected: pd.DataFrame,
    test_selected_metrics: Dict[str, Any],
    full_test_metrics: pd.DataFrame,
    calibration: pd.DataFrame,
    rejection_by_class: pd.DataFrame,
) -> None:
    print("\nSelected threshold from validation")
    print("-" * 72)
    print(validation_selected.to_string(index=False))

    print("\nHeld-out test result at selected threshold")
    print("-" * 72)
    print(pd.DataFrame([test_selected_metrics]).to_string(index=False))

    print("\nFull held-out test performance without reject")
    print("-" * 72)
    print(full_test_metrics.to_string(index=False))

    print("\nCalibration metrics")
    print("-" * 72)
    print(calibration.to_string(index=False))

    print("\nRejection summary by true command")
    print("-" * 72)
    print(rejection_by_class.to_string(index=False))


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validated reject option for Riemannian TS-LR EEG command decoding.")
    parser.add_argument("--data_path", type=Path, default=Path("processed/bciciv2a_csp_ready.npz"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/reject_option_validated"))
    parser.add_argument("--validation_size", type=float, default=0.25)
    parser.add_argument("--target_accepted_accuracy", type=float, default=0.75)
    parser.add_argument("--min_coverage", type=float, default=0.10)
    parser.add_argument("--threshold_min", type=float, default=0.25)
    parser.add_argument("--threshold_max", type=float, default=0.95)
    parser.add_argument("--threshold_step", type=float, default=0.025)
    parser.add_argument("--n_bins", type=int, default=10)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--covariance_estimator", type=str, default="oas")
    parser.add_argument("--metric", type=str, default="riemann")
    parser.add_argument("--logistic_c", type=float, default=1.0)
    parser.add_argument("--logistic_max_iter", type=int, default=3000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    print("\n" + "=" * 72)
    print("STEP 12 - VALIDATED REJECT OPTION")
    print("=" * 72)
    print(f"Data:                  {args.data_path}")
    print(f"Output directory:      {args.output_dir}")
    print(f"Validation size:       {args.validation_size}")
    print(f"Target accepted acc.:  {args.target_accepted_accuracy}")
    print(f"Minimum coverage:      {args.min_coverage}")
    print(f"Threshold grid:        {args.threshold_min} to {args.threshold_max} step {args.threshold_step}")

    data = load_processed_data(args.data_path)
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    command_names = data["command_names"]
    n_classes = len(command_names)

    thresholds = threshold_grid(args.threshold_min, args.threshold_max, args.threshold_step)

    # Internal validation split: threshold selection happens only inside the training set.
    idx_all = np.arange(len(y_train))
    idx_internal_train, idx_validation = train_test_split(
        idx_all,
        test_size=args.validation_size,
        stratify=y_train,
        random_state=args.random_state,
    )

    X_internal_train = X_train[idx_internal_train]
    y_internal_train = y_train[idx_internal_train]
    X_validation = X_train[idx_validation]
    y_validation = y_train[idx_validation]

    print("\nInternal split")
    print("-" * 72)
    print(f"Internal train trials: {len(y_internal_train)}")
    print(f"Validation trials:     {len(y_validation)}")
    print(f"Held-out test trials:  {len(y_test)}")

    validation_model = make_ts_lr_pipeline(
        covariance_estimator=args.covariance_estimator,
        metric=args.metric,
        logistic_c=args.logistic_c,
        logistic_max_iter=args.logistic_max_iter,
        random_state=args.random_state,
    )
    print("\nTraining internal TS-LR model for threshold selection...")
    validation_model.fit(X_internal_train, y_internal_train)

    validation_outputs = get_confidence_outputs(validation_model, X_validation)
    validation_curve = evaluate_threshold_grid(
        y_validation,
        validation_outputs["y_pred"],
        validation_outputs["confidence"],
        thresholds,
        n_classes,
    )
    chosen_threshold, selection_reason, validation_selected = select_threshold_on_validation(
        validation_curve,
        args.target_accepted_accuracy,
        args.min_coverage,
    )

    validation_cal_metrics, validation_reliability = calibration_metrics(
        y_validation,
        validation_outputs["y_pred"],
        validation_outputs["proba"],
        validation_outputs["confidence"],
        split_name="validation_internal",
        n_bins=args.n_bins,
    )

    final_model = make_ts_lr_pipeline(
        covariance_estimator=args.covariance_estimator,
        metric=args.metric,
        logistic_c=args.logistic_c,
        logistic_max_iter=args.logistic_max_iter,
        random_state=args.random_state,
    )
    print("Retraining final TS-LR model on full session 0train...")
    final_model.fit(X_train, y_train)

    test_outputs = get_confidence_outputs(final_model, X_test)
    test_curve = evaluate_threshold_grid(
        y_test,
        test_outputs["y_pred"],
        test_outputs["confidence"],
        thresholds,
        n_classes,
    )

    test_selected_metrics = compute_selective_metrics(
        y_test,
        test_outputs["y_pred"],
        test_outputs["confidence"],
        chosen_threshold,
        n_classes,
    )
    test_selected_metrics["selection_source"] = "validation_internal"
    test_selected_metrics["selection_reason"] = selection_reason

    test_cal_metrics, test_reliability = calibration_metrics(
        y_test,
        test_outputs["y_pred"],
        test_outputs["proba"],
        test_outputs["confidence"],
        split_name="heldout_test",
        n_bins=args.n_bins,
    )

    calibration_all = pd.concat([validation_cal_metrics, test_cal_metrics], ignore_index=True)
    reliability_all = pd.concat([validation_reliability, test_reliability], ignore_index=True)

    full_test_metrics = pd.DataFrame(
        [
            {
                "split": "heldout_test_no_reject",
                "n_samples": int(len(y_test)),
                "accuracy": float(accuracy_score(y_test, test_outputs["y_pred"])),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, test_outputs["y_pred"])),
                "macro_f1": float(f1_score(y_test, test_outputs["y_pred"], average="macro", zero_division=0)),
                "cohen_kappa": float(cohen_kappa_score(y_test, test_outputs["y_pred"])),
                "mean_confidence": float(np.mean(test_outputs["confidence"])),
                "median_confidence": float(np.median(test_outputs["confidence"])),
            }
        ]
    )

    subjects_test = data.get("subjects_test")
    predictions = build_predictions_frame(
        y_test,
        test_outputs["y_pred"],
        test_outputs["proba"],
        test_outputs["confidence"],
        chosen_threshold,
        command_names,
        sample_indices=np.arange(len(y_test)),
        subjects=subjects_test,
    )
    accepted_predictions = predictions[predictions["accepted"]].copy()
    rejected_predictions = predictions[~predictions["accepted"]].copy()
    rejection_by_class = summarize_rejections_by_class(predictions)

    if len(accepted_predictions) > 0:
        accepted_cm = confusion_matrix(
            accepted_predictions["true_class"],
            accepted_predictions["predicted_class"],
            labels=np.arange(n_classes),
        )
    else:
        accepted_cm = np.zeros((n_classes, n_classes), dtype=int)

    accepted_cm_df = pd.DataFrame(
        accepted_cm,
        index=[f"true_{cmd}" for cmd in command_names],
        columns=[f"pred_{cmd}" for cmd in command_names],
    )

    config = vars(args).copy()
    config["data_path"] = str(args.data_path)
    config["output_dir"] = str(args.output_dir)
    config["command_names"] = command_names
    config["chosen_threshold"] = float(chosen_threshold)
    config["selection_reason"] = selection_reason

    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    validation_curve.to_csv(args.output_dir / "validation_coverage_vs_accuracy.csv", index=False)
    test_curve.to_csv(args.output_dir / "test_coverage_vs_accuracy.csv", index=False)
    validation_selected.to_csv(args.output_dir / "validated_thresholds.csv", index=False)
    pd.DataFrame([test_selected_metrics]).to_csv(args.output_dir / "test_selected_threshold_metrics.csv", index=False)
    full_test_metrics.to_csv(args.output_dir / "test_no_reject_metrics.csv", index=False)

    predictions.to_csv(args.output_dir / "test_reject_results.csv", index=False)
    accepted_predictions.to_csv(args.output_dir / "accepted_predictions.csv", index=False)
    rejected_predictions.to_csv(args.output_dir / "rejected_predictions.csv", index=False)
    rejection_by_class.to_csv(args.output_dir / "rejected_samples_summary.csv", index=False)

    accepted_cm_df.to_csv(args.output_dir / "accepted_confusion_matrix.csv")
    calibration_all.to_csv(args.output_dir / "calibration_metrics.csv", index=False)
    reliability_all.to_csv(args.output_dir / "reliability_bins.csv", index=False)

    joblib.dump(final_model, args.output_dir / "ts_lr_final_model.joblib")
    joblib.dump(validation_model, args.output_dir / "ts_lr_internal_validation_model.joblib")

    save_curve_plot(validation_curve, test_curve, chosen_threshold, args.output_dir / "coverage_vs_accuracy.png")
    save_threshold_plot(validation_curve, test_curve, chosen_threshold, args.output_dir / "threshold_diagnostics.png")
    save_reliability_diagram(test_reliability, args.output_dir / "reliability_diagram.png", "Held-out test reliability diagram")
    save_confusion_matrix_plot(accepted_cm, command_names, args.output_dir / "accepted_confusion_matrix.png", "Accepted predictions confusion matrix")

    save_summary(
        args.output_dir / "reject_option_summary.txt",
        config,
        validation_selected,
        test_selected_metrics,
        full_test_metrics,
        calibration_all,
        rejection_by_class,
    )

    print_main_results(validation_selected, test_selected_metrics, full_test_metrics, calibration_all, rejection_by_class)

    print("\nKey output files")
    print("-" * 72)
    key_files = [
        "validated_thresholds.csv",
        "validation_coverage_vs_accuracy.csv",
        "test_coverage_vs_accuracy.csv",
        "test_reject_results.csv",
        "accepted_predictions.csv",
        "rejected_predictions.csv",
        "accepted_confusion_matrix.csv",
        "accepted_confusion_matrix.png",
        "calibration_metrics.csv",
        "reliability_bins.csv",
        "reliability_diagram.png",
        "coverage_vs_accuracy.png",
        "threshold_diagnostics.png",
        "reject_option_summary.txt",
    ]
    for filename in key_files:
        print(f"- {args.output_dir / filename}")

    print(f"\nResults saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        main()
