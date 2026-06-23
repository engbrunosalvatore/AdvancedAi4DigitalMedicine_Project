"""
8-baseline_riemannian.py

Riemannian-geometry baselines for four-class Motor Imagery EEG decoding.

Input:
    processed/bciciv2a_csp_ready.npz

Protocol:
    session 0train -> training
    session 1test  -> held-out testing

Models:
    1. OAS covariance matrices -> Minimum Distance to Mean (MDM)
    2. OAS covariance matrices -> Tangent Space -> Logistic Regression

Both pooled and subject-wise cross-session evaluations are supported.

Reference:
    Barachant et al. (2012), Multiclass brain-computer interface
    classification by Riemannian geometry.

Example:
    python 8-baseline_riemannian.py --mode both --models both
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize

try:
    from pyriemann.classification import MDM
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace
except ImportError as exc:
    raise ImportError(
        "pyriemann is required. Install it in the active environment with:\n"
        "    pip install pyriemann\n"
        "or:\n"
        "    conda install -c conda-forge pyriemann"
    ) from exc


DEFAULT_CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
DEFAULT_COMMAND_NAMES = ["LEFT", "RIGHT", "STOP", "CONFIRM"]


@dataclass
class Config:
    covariance_estimator: str = "oas"
    metric: str = "riemann"
    logistic_c: float = 1.0
    logistic_max_iter: int = 3000
    random_state: int = 42


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def to_serializable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_serializable(v) for v in value]
    return value


def save_json(data: Dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as file:
        json.dump(to_serializable(data), file, indent=4)


def decode_strings(array: np.ndarray) -> List[str]:
    output: List[str] = []
    for value in np.ravel(array):
        if isinstance(value, bytes):
            output.append(value.decode("utf-8"))
        else:
            output.append(str(value))
    return output


def load_data(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")

    loaded = np.load(path, allow_pickle=True)
    required = ["X_train", "y_train", "X_test", "y_test"]
    missing = [key for key in required if key not in loaded.files]
    if missing:
        raise KeyError(f"Missing keys {missing}. Available keys: {loaded.files}")

    data: Dict[str, Any] = {key: loaded[key] for key in loaded.files}
    data["X_train"] = np.asarray(data["X_train"], dtype=np.float64)
    data["X_test"] = np.asarray(data["X_test"], dtype=np.float64)
    data["y_train"] = np.asarray(data["y_train"], dtype=int).ravel()
    data["y_test"] = np.asarray(data["y_test"], dtype=int).ravel()

    data["class_names"] = (
        decode_strings(data["class_names"])
        if "class_names" in data
        else DEFAULT_CLASS_NAMES.copy()
    )
    data["command_names"] = (
        decode_strings(data["command_names"])
        if "command_names" in data
        else DEFAULT_COMMAND_NAMES.copy()
    )

    if "subjects_train" in data:
        data["subjects_train"] = np.ravel(data["subjects_train"])
    if "subjects_test" in data:
        data["subjects_test"] = np.ravel(data["subjects_test"])

    if data["X_train"].ndim != 3 or data["X_test"].ndim != 3:
        raise ValueError("EEG arrays must have shape trials x channels x samples.")
    if data["X_train"].shape[1:] != data["X_test"].shape[1:]:
        raise ValueError("Train and test trial shapes differ.")
    if data["X_train"].shape[0] != len(data["y_train"]):
        raise ValueError("X_train and y_train lengths differ.")
    if data["X_test"].shape[0] != len(data["y_test"]):
        raise ValueError("X_test and y_test lengths differ.")
    if not np.isfinite(data["X_train"]).all() or not np.isfinite(data["X_test"]).all():
        raise ValueError("Input arrays contain NaN or infinite values.")

    return data


def build_model(name: str, config: Config) -> Pipeline:
    covariance = Covariances(estimator=config.covariance_estimator)

    if name == "mdm":
        return Pipeline(
            [
                ("covariances", covariance),
                ("classifier", MDM(metric=config.metric)),
            ]
        )

    if name == "ts_lr":
        classifier = LogisticRegression(
            C=config.logistic_c,
            max_iter=config.logistic_max_iter,
            solver="lbfgs",
            random_state=config.random_state,
        )
        return Pipeline(
            [
                ("covariances", covariance),
                ("tangent_space", TangentSpace(metric=config.metric)),
                ("classifier", classifier),
            ]
        )

    raise ValueError(f"Unknown model: {name}")


def predict(model: Pipeline, X: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    y_pred = np.asarray(model.predict(X), dtype=int)
    y_proba: Optional[np.ndarray] = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = np.asarray(model.predict_proba(X), dtype=float)
        except (AttributeError, NotImplementedError):
            y_proba = None
    return y_pred, y_proba


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
    command_names: List[str],
) -> Dict[str, Any]:
    labels = np.arange(len(class_names))
    target_names = [
        f"{label} -> {command}"
        for label, command in zip(class_names, command_names)
    ]

    result: Dict[str, Any] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels),
    }

    if y_proba is not None:
        try:
            result["roc_auc_ovr_macro"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="macro"
            )
            result["roc_auc_ovr_weighted"] = roc_auc_score(
                y_true, y_proba, multi_class="ovr", average="weighted"
            )
        except ValueError:
            result["roc_auc_ovr_macro"] = None
            result["roc_auc_ovr_weighted"] = None
    else:
        result["roc_auc_ovr_macro"] = None
        result["roc_auc_ovr_weighted"] = None

    return result


def prediction_table(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
    command_names: List[str],
    subjects: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "y_true": y_true,
            "y_pred": y_pred,
            "true_class": [class_names[i] for i in y_true],
            "pred_class": [class_names[i] for i in y_pred],
            "true_command": [command_names[i] for i in y_true],
            "pred_command": [command_names[i] for i in y_pred],
        }
    )
    if subjects is not None:
        table.insert(0, "subject", subjects)
    if y_proba is not None:
        table["confidence"] = np.max(y_proba, axis=1)
        for index, command in enumerate(command_names):
            table[f"proba_{command}"] = y_proba[:, index]
    return table


def save_confusion(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    commands: List[str],
    output_dir: Path,
    prefix: str,
    title: str,
) -> None:
    labels = np.arange(len(commands))
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    pd.DataFrame(matrix, index=commands, columns=commands).to_csv(
        output_dir / f"{prefix}confusion_matrix.csv"
    )

    display = ConfusionMatrixDisplay(matrix, display_labels=commands)
    fig, ax = plt.subplots(figsize=(7, 6))
    display.plot(ax=ax, values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}confusion_matrix.png", dpi=300)
    plt.close(fig)


def save_roc(
    y_true: np.ndarray,
    y_proba: Optional[np.ndarray],
    classes: List[str],
    commands: List[str],
    output_dir: Path,
    prefix: str,
    title: str,
) -> None:
    if y_proba is None:
        return

    labels = np.arange(len(classes))
    y_binary = label_binarize(y_true, classes=labels)
    rows: List[Dict[str, Any]] = []

    fig, ax = plt.subplots(figsize=(7, 6))
    for index, (class_name, command) in enumerate(zip(classes, commands)):
        fpr, tpr, _ = roc_curve(y_binary[:, index], y_proba[:, index])
        class_auc = auc(fpr, tpr)
        rows.append(
            {
                "class_index": index,
                "class_name": class_name,
                "command": command,
                "auc_ovr": class_auc,
            }
        )
        ax.plot(fpr, tpr, label=f"{command} AUC={class_auc:.3f}")

    ax.plot([0, 1], [0, 1], linestyle="--", label="chance")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}roc_curves_ovr.png", dpi=300)
    plt.close(fig)

    pd.DataFrame(rows).to_csv(
        output_dir / f"{prefix}roc_auc_per_class.csv", index=False
    )


def coverage_accuracy_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
) -> pd.DataFrame:
    if y_proba is None:
        return pd.DataFrame()

    confidence = np.max(y_proba, axis=1)
    rows: List[Dict[str, Any]] = []
    for threshold in np.linspace(0.25, 0.95, 29):
        accepted = confidence >= threshold
        count = int(np.sum(accepted))
        rows.append(
            {
                "threshold": threshold,
                "coverage": count / len(y_true),
                "accepted_accuracy": (
                    accuracy_score(y_true[accepted], y_pred[accepted])
                    if count > 0
                    else np.nan
                ),
                "n_accepted": count,
                "n_total": len(y_true),
            }
        )
    return pd.DataFrame(rows)


def save_coverage_curve(
    curve: pd.DataFrame,
    output_dir: Path,
    prefix: str,
    title: str,
) -> None:
    if curve.empty:
        return
    curve.to_csv(output_dir / f"{prefix}coverage_vs_accuracy.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(curve["coverage"], curve["accepted_accuracy"], marker="o")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accuracy on accepted predictions")
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}coverage_vs_accuracy.png", dpi=300)
    plt.close(fig)


def save_reports(metrics: Dict[str, Any], output_dir: Path, prefix: str = "") -> None:
    report = pd.DataFrame(metrics["classification_report"]).transpose()
    report.to_csv(output_dir / f"{prefix}classification_report.csv")
    (output_dir / f"{prefix}classification_report.txt").write_text(
        report.to_string(), encoding="utf-8"
    )


def run_single(
    model_name: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    class_names: List[str],
    command_names: List[str],
    config: Config,
    output_dir: Path,
    subjects_test: Optional[np.ndarray] = None,
    save_model: bool = True,
) -> Dict[str, Any]:
    ensure_dir(output_dir)
    model = build_model(model_name, config)
    model.fit(X_train, y_train)
    y_pred, y_proba = predict(model, X_test)

    metrics = compute_metrics(
        y_test, y_pred, y_proba, class_names, command_names
    )
    save_json(metrics, output_dir / "metrics.json")

    prediction_table(
        y_test,
        y_pred,
        y_proba,
        class_names,
        command_names,
        subjects_test,
    ).to_csv(output_dir / "predictions.csv", index=False)

    save_reports(metrics, output_dir)
    save_confusion(
        y_test,
        y_pred,
        command_names,
        output_dir,
        prefix="",
        title=f"{model_name.upper()} confusion matrix",
    )
    save_roc(
        y_test,
        y_proba,
        class_names,
        command_names,
        output_dir,
        prefix="",
        title=f"{model_name.upper()} one-vs-rest ROC curves",
    )
    save_coverage_curve(
        coverage_accuracy_curve(y_test, y_pred, y_proba),
        output_dir,
        prefix="",
        title=f"{model_name.upper()} coverage vs accepted accuracy",
    )

    if save_model:
        joblib.dump(model, output_dir / f"{model_name}_model.joblib")

    return {
        "metrics": metrics,
        "y_pred": y_pred,
        "y_proba": y_proba,
    }


def run_pooled(
    model_name: str,
    data: Dict[str, Any],
    config: Config,
    root: Path,
) -> Dict[str, Any]:
    print(f"\nRunning pooled {model_name.upper()}...")
    result = run_single(
        model_name,
        data["X_train"],
        data["y_train"],
        data["X_test"],
        data["y_test"],
        data["class_names"],
        data["command_names"],
        config,
        root / model_name / "pooled",
        subjects_test=data.get("subjects_test"),
    )
    metrics = result["metrics"]
    print(f"Accuracy:          {metrics['accuracy']:.4f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"Macro-F1:          {metrics['macro_f1']:.4f}")
    print(f"Cohen's kappa:     {metrics['cohen_kappa']:.4f}")
    if metrics.get("roc_auc_ovr_macro") is not None:
        print(f"Macro ROC-AUC OVR: {metrics['roc_auc_ovr_macro']:.4f}")
    return result


def run_subjectwise(
    model_name: str,
    data: Dict[str, Any],
    config: Config,
    root: Path,
) -> Dict[str, Any]:
    if "subjects_train" not in data or "subjects_test" not in data:
        raise KeyError(
            "Subject-wise evaluation requires subjects_train and subjects_test."
        )

    subjects_train = data["subjects_train"]
    subjects_test = data["subjects_test"]
    subjects = sorted(set(subjects_train).intersection(set(subjects_test)))
    output_dir = root / model_name / "subjectwise"
    ensure_dir(output_dir)

    rows: List[Dict[str, Any]] = []
    true_all: List[np.ndarray] = []
    pred_all: List[np.ndarray] = []
    proba_all: List[np.ndarray] = []
    prediction_frames: List[pd.DataFrame] = []
    all_probabilities = True

    print(f"\nRunning subject-wise {model_name.upper()}...")

    for subject in subjects:
        train_mask = subjects_train == subject
        test_mask = subjects_test == subject
        subject_dir = output_dir / f"subject_{subject}"

        result = run_single(
            model_name,
            data["X_train"][train_mask],
            data["y_train"][train_mask],
            data["X_test"][test_mask],
            data["y_test"][test_mask],
            data["class_names"],
            data["command_names"],
            config,
            subject_dir,
            subjects_test=subjects_test[test_mask],
        )

        metrics = result["metrics"]
        rows.append(
            {
                "subject": subject,
                "n_train": int(np.sum(train_mask)),
                "n_test": int(np.sum(test_mask)),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "cohen_kappa": metrics["cohen_kappa"],
                "roc_auc_ovr_macro": metrics.get("roc_auc_ovr_macro"),
            }
        )

        frame = prediction_table(
            data["y_test"][test_mask],
            result["y_pred"],
            result["y_proba"],
            data["class_names"],
            data["command_names"],
            subjects_test[test_mask],
        )
        prediction_frames.append(frame)

        true_all.append(data["y_test"][test_mask])
        pred_all.append(result["y_pred"])
        if result["y_proba"] is None:
            all_probabilities = False
        else:
            proba_all.append(result["y_proba"])

        print(
            f"Subject {subject}: accuracy={metrics['accuracy']:.4f}, "
            f"macro-F1={metrics['macro_f1']:.4f}, "
            f"kappa={metrics['cohen_kappa']:.4f}"
        )

    per_subject = pd.DataFrame(rows)
    per_subject.to_csv(output_dir / "per_subject_metrics.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        output_dir / "aggregate_predictions.csv", index=False
    )

    y_true = np.concatenate(true_all)
    y_pred = np.concatenate(pred_all)
    y_proba = np.concatenate(proba_all) if all_probabilities else None

    aggregate = compute_metrics(
        y_true,
        y_pred,
        y_proba,
        data["class_names"],
        data["command_names"],
    )
    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "cohen_kappa",
        "roc_auc_ovr_macro",
    ]
    aggregate["per_subject_mean"] = {
        column: per_subject[column].mean() for column in metric_columns
    }
    aggregate["per_subject_std"] = {
        column: per_subject[column].std() for column in metric_columns
    }
    save_json(aggregate, output_dir / "aggregate_metrics.json")
    save_reports(aggregate, output_dir, prefix="aggregate_")
    save_confusion(
        y_true,
        y_pred,
        data["command_names"],
        output_dir,
        prefix="aggregate_",
        title=f"Subject-wise {model_name.upper()} confusion matrix",
    )
    save_roc(
        y_true,
        y_proba,
        data["class_names"],
        data["command_names"],
        output_dir,
        prefix="aggregate_",
        title=f"Subject-wise {model_name.upper()} ROC curves",
    )
    save_coverage_curve(
        coverage_accuracy_curve(y_true, y_pred, y_proba),
        output_dir,
        prefix="aggregate_",
        title=f"Subject-wise {model_name.upper()} coverage vs accuracy",
    )

    print(f"\nSubject-wise {model_name.upper()} aggregate results")
    print(f"Accuracy:          {aggregate['accuracy']:.4f}")
    print(f"Balanced accuracy: {aggregate['balanced_accuracy']:.4f}")
    print(f"Macro-F1:          {aggregate['macro_f1']:.4f}")
    print(f"Cohen's kappa:     {aggregate['cohen_kappa']:.4f}")
    if aggregate.get("roc_auc_ovr_macro") is not None:
        print(f"Macro ROC-AUC OVR: {aggregate['roc_auc_ovr_macro']:.4f}")

    print("\nPer-subject mean ± std")
    for column in metric_columns:
        print(
            f"{column}: {aggregate['per_subject_mean'][column]:.4f} "
            f"± {aggregate['per_subject_std'][column]:.4f}"
        )

    return {"aggregate_metrics": aggregate, "per_subject_metrics": per_subject}


def summary_row(model: str, mode: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model": model,
        "evaluation_mode": mode,
        "accuracy": metrics["accuracy"],
        "balanced_accuracy": metrics["balanced_accuracy"],
        "macro_f1": metrics["macro_f1"],
        "cohen_kappa": metrics["cohen_kappa"],
        "roc_auc_ovr_macro": metrics.get("roc_auc_ovr_macro"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Riemannian EEG baselines for four-class Motor Imagery."
    )
    parser.add_argument(
        "--data_path",
        type=Path,
        default=Path("processed/bciciv2a_csp_ready.npz"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/baseline_riemannian"),
    )
    parser.add_argument(
        "--mode",
        choices=["pooled", "subjectwise", "both"],
        default="both",
    )
    parser.add_argument(
        "--models",
        choices=["mdm", "ts_lr", "both"],
        default="both",
    )
    parser.add_argument("--covariance_estimator", default="oas")
    parser.add_argument("--metric", default="riemann")
    parser.add_argument("--logistic_c", type=float, default=1.0)
    parser.add_argument("--random_state", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    config = Config(
        covariance_estimator=args.covariance_estimator,
        metric=args.metric,
        logistic_c=args.logistic_c,
        random_state=args.random_state,
    )
    data = load_data(args.data_path)

    print("\n" + "=" * 72)
    print("RIEMANNIAN EEG BASELINES")
    print("=" * 72)
    print(f"Input:             {args.data_path}")
    print(f"X_train:           {data['X_train'].shape}")
    print(f"X_test:            {data['X_test'].shape}")
    print(f"Classes:           {data['class_names']}")
    print(f"Commands:          {data['command_names']}")
    print(f"Covariance est.:   {config.covariance_estimator}")
    print(f"Metric:            {config.metric}")
    print("=" * 72)

    save_json(
        {
            "data_path": args.data_path,
            "mode": args.mode,
            "models": args.models,
            "config": asdict(config),
            "class_names": data["class_names"],
            "command_names": data["command_names"],
            "X_train_shape": data["X_train"].shape,
            "X_test_shape": data["X_test"].shape,
        },
        args.output_dir / "config.json",
    )

    model_names = ["mdm", "ts_lr"] if args.models == "both" else [args.models]
    summary_rows: List[Dict[str, Any]] = []

    for model_name in model_names:
        if args.mode in ["pooled", "both"]:
            pooled = run_pooled(model_name, data, config, args.output_dir)
            summary_rows.append(summary_row(model_name, "pooled", pooled["metrics"]))

        if args.mode in ["subjectwise", "both"]:
            subjectwise = run_subjectwise(model_name, data, config, args.output_dir)
            summary_rows.append(
                summary_row(
                    model_name,
                    "subjectwise",
                    subjectwise["aggregate_metrics"],
                )
            )

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.output_dir / "riemannian_model_summary.csv", index=False)
    print("\nRiemannian model summary")
    print(summary.to_string(index=False))
    print(f"\nResults saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
