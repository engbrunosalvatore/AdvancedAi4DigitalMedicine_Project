# ======================================================================
# 6-FBCSP CLASSIFIER ABLATION FOR BCI COMPETITION IV-2a
# ======================================================================
# Project:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# This script implements an EEG-specific Motor Imagery pipeline:
#
#   Filter Bank -> CSP -> Mutual Information Feature Selection -> Classifier
#
# Classifiers compared:
#   1. LDA
#   2. Logistic Regression
#   3. XGBoost
#
# Goal:
# Compare whether the main performance gain comes from the EEG-specific
# FBCSP representation or from the final classifier.
#
# Recommended input:
#   processed/bciciv2a_csp_ready.npz
#
# Recommended usage:
#   python 6-baseline_fbcsp.py --data_path processed/bciciv2a_csp_ready.npz --mode both --classifiers all
#
# Optional:
#   python 6-baseline_fbcsp.py --mode pooled --classifiers lda,logistic_regression,xgboost
#   python 6-baseline_fbcsp.py --mode both --save_models
#
# Notes:
# - The input file should NOT be sample-wise standardized.
# - CSP/Riemannian/FBCSP methods rely on covariance structure.
# - Model files are not saved unless --save_models is explicitly used.
# ======================================================================

from __future__ import annotations

import argparse
import json
import re
import warnings
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from mne.decoding import CSP

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize


# ----------------------------------------------------------------------
# OPTIONAL XGBOOST IMPORT
# ----------------------------------------------------------------------

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ----------------------------------------------------------------------
# PROJECT CONFIGURATION
# ----------------------------------------------------------------------

DEFAULT_CLASS_NAMES = np.array(["left_hand", "right_hand", "feet", "tongue"])
DEFAULT_COMMAND_NAMES = np.array(["LEFT", "RIGHT", "STOP", "CONFIRM"])

LABEL_TO_COMMAND = {
    "left_hand": "LEFT",
    "right_hand": "RIGHT",
    "feet": "STOP",
    "tongue": "CONFIRM",
}


@dataclass
class FBCSPConfig:
    """
    Configuration for the FBCSP feature extractor.

    The bands are selected inside the 8-30 Hz mu/beta range, which is
    physiologically relevant for Motor Imagery ERD/ERS patterns.
    """

    sfreq: float = 250.0
    n_csp_components: int = 4
    k_features: int = 12
    filter_order: int = 4
    random_state: int = 42
    bands: Tuple[Tuple[float, float], ...] = (
        (8.0, 12.0),
        (12.0, 16.0),
        (16.0, 20.0),
        (20.0, 24.0),
        (24.0, 28.0),
        (28.0, 30.0),
    )


CLASSIFIER_DISPLAY_NAMES = {
    "lda": "FBCSP + LDA",
    "logistic_regression": "FBCSP + Logistic Regression",
    "xgboost": "FBCSP + XGBoost",
}


# ----------------------------------------------------------------------
# GENERAL UTILITIES
# ----------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def sanitize_filename(value: Any) -> str:
    text = str(value)
    text = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text)
    return text.strip("_") or "unknown"


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [to_jsonable(v) for v in obj]
    return obj


def save_json(obj: Dict[str, Any], path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(to_jsonable(obj), f, indent=4)


def decode_string_array(arr: np.ndarray) -> List[str]:
    arr = np.ravel(arr)
    out: List[str] = []

    for item in arr:
        if isinstance(item, bytes):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))

    return out


def load_npz_dataset(data_path: Path) -> Dict[str, Any]:
    """
    Load the .npz file generated by 4-split_and_preprocess.py.
    """

    if not data_path.exists():
        raise FileNotFoundError(
            f"File not found: {data_path}. "
            "Run 4-split_and_preprocess.py first."
        )

    data = np.load(data_path, allow_pickle=True)

    required = ["X_train", "y_train", "X_test", "y_test"]
    missing = [key for key in required if key not in data.files]

    if missing:
        raise KeyError(
            f"Missing required keys in {data_path}: {missing}. "
            f"Available keys: {data.files}"
        )

    return {key: data[key] for key in data.files}


def get_class_and_command_names(data: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """
    Recover class_names and command_names from the .npz file.
    """

    if "class_names" in data and len(np.ravel(data["class_names"])) > 0:
        class_names = decode_string_array(data["class_names"])
    else:
        class_names = [str(x) for x in DEFAULT_CLASS_NAMES]

    if "command_names" in data and len(np.ravel(data["command_names"])) > 0:
        command_names = decode_string_array(data["command_names"])
    else:
        command_names = [LABEL_TO_COMMAND.get(label, label) for label in class_names]

    return class_names, command_names


def validate_data(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> None:
    """
    Basic consistency checks.
    """

    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError(
            "Expected X_train and X_test with shape "
            "(n_trials, n_channels, n_samples). "
            f"Got {X_train.shape} and {X_test.shape}."
        )

    if X_train.shape[1:] != X_test.shape[1:]:
        raise ValueError(
            f"Train/test trial shapes differ: "
            f"{X_train.shape[1:]} vs {X_test.shape[1:]}"
        )

    if X_train.shape[0] != len(y_train):
        raise ValueError("X_train and y_train have inconsistent lengths.")

    if X_test.shape[0] != len(y_test):
        raise ValueError("X_test and y_test have inconsistent lengths.")

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training labels contain fewer than 2 classes.")


def parse_classifier_list(value: str) -> List[str]:
    """
    Parse classifier argument.

    Accepted:
        all
        lda
        logistic_regression
        xgboost
        lda,logistic_regression,xgboost
    """

    valid = ["lda", "logistic_regression", "xgboost"]

    value = value.strip().lower()

    if value == "all":
        selected = valid
    else:
        selected = [x.strip().lower() for x in value.split(",") if x.strip()]

    unknown = [x for x in selected if x not in valid]
    if unknown:
        raise ValueError(
            f"Unknown classifiers: {unknown}. "
            f"Valid classifiers are: {valid} or 'all'."
        )

    if "xgboost" in selected and not XGBOOST_AVAILABLE:
        warnings.warn(
            "XGBoost was requested but is not installed. "
            "Install it with `pip install xgboost` or remove it from --classifiers. "
            "Skipping XGBoost.",
            RuntimeWarning,
        )
        selected = [x for x in selected if x != "xgboost"]

    if not selected:
        raise ValueError("No valid classifier selected.")

    return selected


# ----------------------------------------------------------------------
# FBCSP TRANSFORMER
# ----------------------------------------------------------------------

class FilterBankCSP(BaseEstimator, TransformerMixin):
    """
    Extract FBCSP features.

    For each frequency sub-band:
    1. band-pass filter the EEG trials;
    2. fit CSP on the training set;
    3. transform trials into CSP log-power features;
    4. concatenate features across all sub-bands.

    Input:
        X shape = (n_trials, n_channels, n_samples)

    Output:
        features shape = (n_trials, n_bands * n_csp_components)
    """

    def __init__(
        self,
        sfreq: float = 250.0,
        bands: Tuple[Tuple[float, float], ...] = ((8.0, 12.0), (12.0, 16.0)),
        n_csp_components: int = 4,
        filter_order: int = 4,
        csp_reg: Optional[str] = None,
    ):
        self.sfreq = sfreq
        self.bands = bands
        self.n_csp_components = n_csp_components
        self.filter_order = filter_order
        self.csp_reg = csp_reg

    def _bandpass(self, X: np.ndarray, low: float, high: float) -> np.ndarray:
        nyquist = self.sfreq / 2.0

        if low <= 0 or high >= nyquist or low >= high:
            raise ValueError(
                f"Invalid band ({low}, {high}) for sfreq={self.sfreq}. "
                f"Nyquist frequency is {nyquist}."
            )

        sos = butter(
            N=self.filter_order,
            Wn=[low / nyquist, high / nyquist],
            btype="bandpass",
            output="sos",
        )

        return sosfiltfilt(sos, X, axis=-1)

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.csps_: List[CSP] = []
        self.feature_names_: List[str] = []

        for low, high in self.bands:
            X_band = self._bandpass(X, low, high)

            csp = CSP(
                n_components=self.n_csp_components,
                reg=self.csp_reg,
                log=True,
                norm_trace=False,
                transform_into="average_power",
            )

            csp.fit(X_band, y)
            self.csps_.append(csp)

            for comp_idx in range(self.n_csp_components):
                self.feature_names_.append(
                    f"band_{low:g}_{high:g}_csp_{comp_idx}"
                )

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "csps_"):
            raise RuntimeError(
                "FilterBankCSP must be fitted before calling transform()."
            )

        features_per_band = []

        for csp, (low, high) in zip(self.csps_, self.bands):
            X_band = self._bandpass(X, low, high)
            features_per_band.append(csp.transform(X_band))

        return np.concatenate(features_per_band, axis=1)

    def get_feature_names_out(self) -> np.ndarray:
        if not hasattr(self, "feature_names_"):
            raise RuntimeError(
                "FilterBankCSP must be fitted before feature names are available."
            )

        return np.array(self.feature_names_)


# ----------------------------------------------------------------------
# MODEL BUILDING
# ----------------------------------------------------------------------

def build_classifier(
    classifier_name: str,
    n_classes: int,
    random_state: int,
):
    """
    Build the final classifier used after FBCSP and feature selection.
    """

    if classifier_name == "lda":
        classifier = LinearDiscriminantAnalysis(
            solver="lsqr",
            shrinkage="auto",
        )

        params = {
            "solver": "lsqr",
            "shrinkage": "auto",
        }

        return classifier, params

    if classifier_name == "logistic_regression":
        classifier = LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=random_state,
        )

        params = {
            "penalty": "l2",
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 2000,
            "random_state": random_state,
        }

        return classifier, params

    if classifier_name == "xgboost":
        if not XGBOOST_AVAILABLE:
            raise ImportError(
                "XGBoost is not installed. Install it with `pip install xgboost`."
            )

        params = {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "num_class": n_classes,
            "n_estimators": 300,
            "max_depth": 3,
            "learning_rate": 0.03,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 5.0,
            "reg_alpha": 0.0,
            "tree_method": "hist",
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": 0,
        }

        classifier = XGBClassifier(**params)

        return classifier, params

    raise ValueError(f"Unknown classifier: {classifier_name}")


def build_fbcsp_pipeline(
    config: FBCSPConfig,
    classifier_name: str,
    n_classes: int,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """
    Build the full pipeline:

        FBCSP -> SelectKBest(mutual information) -> classifier
    """

    n_total_features = len(config.bands) * config.n_csp_components
    k = min(config.k_features, n_total_features)

    fbcsp = FilterBankCSP(
        sfreq=config.sfreq,
        bands=config.bands,
        n_csp_components=config.n_csp_components,
        filter_order=config.filter_order,
    )

    mi_func = partial(
        mutual_info_classif,
        discrete_features=False,
        random_state=config.random_state,
    )

    selector = SelectKBest(score_func=mi_func, k=k)

    classifier, classifier_params = build_classifier(
        classifier_name=classifier_name,
        n_classes=n_classes,
        random_state=config.random_state,
    )

    pipeline = Pipeline(
        steps=[
            ("fbcsp", fbcsp),
            ("feature_selection", selector),
            ("classifier", classifier),
        ]
    )

    pipeline_params = {
        "classifier_name": classifier_name,
        "classifier_display_name": CLASSIFIER_DISPLAY_NAMES[classifier_name],
        "classifier_params": classifier_params,
        "n_total_fbcsp_features": n_total_features,
        "k_selected_features": k,
    }

    return pipeline, pipeline_params


# ----------------------------------------------------------------------
# METRICS AND PLOTS
# ----------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
    command_names: List[str],
) -> Dict[str, Any]:
    labels = np.arange(len(class_names))
    target_names = [
        f"{label}->{cmd}" for label, cmd in zip(class_names, command_names)
    ]

    out: Dict[str, Any] = {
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
            out["roc_auc_ovr_macro"] = roc_auc_score(
                y_true,
                y_proba,
                multi_class="ovr",
                average="macro",
            )
            out["roc_auc_ovr_weighted"] = roc_auc_score(
                y_true,
                y_proba,
                multi_class="ovr",
                average="weighted",
            )
        except ValueError:
            out["roc_auc_ovr_macro"] = None
            out["roc_auc_ovr_weighted"] = None

    return out


def save_classification_report_txt(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    command_names: List[str],
    output_path: Path,
) -> None:
    labels = np.arange(len(class_names))
    target_names = [
        f"{label}->{cmd}" for label, cmd in zip(class_names, command_names)
    ]

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=target_names,
        zero_division=0,
    )

    output_path.write_text(report, encoding="utf-8")


def save_confusion_matrix_outputs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    command_names: List[str],
    output_dir: Path,
    title: str,
    prefix: str = "",
) -> None:
    labels = np.arange(len(command_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_df = pd.DataFrame(cm, index=command_names, columns=command_names)
    cm_df.to_csv(output_dir / f"{prefix}confusion_matrix.csv")

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=command_names,
    )

    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, values_format="d", colorbar=True)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}confusion_matrix.png", dpi=300)
    plt.close(fig)


def save_roc_curves(
    y_true: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
    command_names: List[str],
    output_dir: Path,
    title: str,
    prefix: str = "",
) -> None:
    if y_proba is None:
        return

    labels = np.arange(len(class_names))
    y_bin = label_binarize(y_true, classes=labels)

    rows = []
    fig, ax = plt.subplots(figsize=(7, 6))

    for i, (label, command) in enumerate(zip(class_names, command_names)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_proba[:, i])
        class_auc = auc(fpr, tpr)

        rows.append({
            "class_index": i,
            "class_name": label,
            "command": command,
            "auc_ovr": class_auc,
        })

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
        output_dir / f"{prefix}roc_auc_per_class.csv",
        index=False,
    )


def compute_coverage_vs_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
) -> pd.DataFrame:
    """
    Preliminary confidence-based coverage analysis.

    Confidence = maximum predicted class probability.
    A prediction is accepted if confidence >= threshold.
    """

    if y_proba is None:
        return pd.DataFrame()

    confidence = np.max(y_proba, axis=1)
    thresholds = np.linspace(0.25, 0.95, 29)

    rows = []

    for threshold in thresholds:
        accepted = confidence >= threshold
        coverage = float(np.mean(accepted))

        if np.sum(accepted) > 0:
            accepted_accuracy = accuracy_score(y_true[accepted], y_pred[accepted])
        else:
            accepted_accuracy = np.nan

        rows.append({
            "threshold": float(threshold),
            "coverage": coverage,
            "accepted_accuracy": accepted_accuracy,
            "n_accepted": int(np.sum(accepted)),
            "n_total": int(len(y_true)),
        })

    return pd.DataFrame(rows)


def save_coverage_plot(df: pd.DataFrame, output_path: Path, title: str) -> None:
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["coverage"], df["accepted_accuracy"], marker="o")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accuracy on accepted predictions")
    ax.set_title(title)
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_model_comparison_plot(df: pd.DataFrame, output_path: Path, title: str) -> None:
    if df.empty:
        return

    metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "cohen_kappa",
        "roc_auc_ovr_macro",
    ]

    available_metrics = [m for m in metrics if m in df.columns]

    plot_df = df.melt(
        id_vars=["classifier"],
        value_vars=available_metrics,
        var_name="metric",
        value_name="value",
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    classifiers = plot_df["classifier"].unique()
    x_labels = available_metrics
    x = np.arange(len(x_labels))
    width = 0.8 / max(len(classifiers), 1)

    for idx, classifier in enumerate(classifiers):
        subset = plot_df[plot_df["classifier"] == classifier]
        values = [
            subset.loc[subset["metric"] == metric, "value"].values[0]
            if metric in subset["metric"].values else np.nan
            for metric in x_labels
        ]

        ax.bar(
            x + idx * width - (len(classifiers) - 1) * width / 2,
            values,
            width,
            label=classifier,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
# INTERPRETABILITY OUTPUTS
# ----------------------------------------------------------------------

def save_feature_outputs(
    model: Pipeline,
    output_dir: Path,
    class_names: List[str],
    command_names: List[str],
) -> None:
    """
    Save FBCSP feature scores and classifier-level coefficients/importances.
    """

    fbcsp: FilterBankCSP = model.named_steps["fbcsp"]
    selector: SelectKBest = model.named_steps["feature_selection"]
    classifier = model.named_steps["classifier"]

    feature_names = fbcsp.get_feature_names_out()
    scores = selector.scores_
    support = selector.get_support()
    selected_feature_names = feature_names[support]

    feature_df = pd.DataFrame({
        "feature_name": feature_names,
        "mutual_information_score": scores,
        "selected": support,
    }).sort_values("mutual_information_score", ascending=False)

    feature_df.to_csv(output_dir / "fbcsp_feature_scores.csv", index=False)

    selected_df = pd.DataFrame({
        "selected_feature_name": selected_feature_names,
    })
    selected_df.to_csv(output_dir / "selected_features.csv", index=False)

    # Linear classifier coefficients: LDA and Logistic Regression.
    if hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_)

        if coef.ndim == 1:
            coef = coef.reshape(1, -1)

        rows = []

        for class_idx in range(coef.shape[0]):
            class_name = class_names[class_idx] if class_idx < len(class_names) else f"class_{class_idx}"
            command = command_names[class_idx] if class_idx < len(command_names) else class_name

            for feat_idx, feat_name in enumerate(selected_feature_names):
                value = coef[class_idx, feat_idx]
                rows.append({
                    "class_index": class_idx,
                    "class_name": class_name,
                    "command": command,
                    "feature_name": feat_name,
                    "coefficient": value,
                    "abs_coefficient": abs(value),
                })

        pd.DataFrame(rows).to_csv(output_dir / "classifier_coefficients.csv", index=False)

    # Tree-based feature importance: XGBoost.
    if hasattr(classifier, "feature_importances_"):
        importances = np.asarray(classifier.feature_importances_)

        importance_df = pd.DataFrame({
            "feature_name": selected_feature_names,
            "importance": importances,
        }).sort_values("importance", ascending=False)

        importance_df.to_csv(output_dir / "xgboost_feature_importances.csv", index=False)

    # CSP patterns and filters per band.
    patterns_dir = output_dir / "csp_patterns"
    ensure_dir(patterns_dir)

    for low_high, csp in zip(fbcsp.bands, fbcsp.csps_):
        low, high = low_high
        np.save(patterns_dir / f"patterns_band_{low:g}_{high:g}.npy", csp.patterns_)
        np.save(patterns_dir / f"filters_band_{low:g}_{high:g}.npy", csp.filters_)


# ----------------------------------------------------------------------
# PREDICTION SAVING
# ----------------------------------------------------------------------

def predict_with_probability(
    model: Pipeline,
    X: np.ndarray,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    y_pred = model.predict(X).astype(int)

    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X)
    else:
        y_proba = None

    return y_pred, y_proba


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
    command_names: List[str],
    output_path: Path,
    subjects: Optional[np.ndarray] = None,
) -> None:
    df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "true_class": [class_names[int(i)] for i in y_true],
        "pred_class": [class_names[int(i)] for i in y_pred],
        "true_command": [command_names[int(i)] for i in y_true],
        "pred_command": [command_names[int(i)] for i in y_pred],
        "correct": y_true == y_pred,
    })

    if subjects is not None:
        df.insert(0, "subject", np.ravel(subjects))

    if y_proba is not None:
        df["confidence"] = np.max(y_proba, axis=1)

        for idx, command in enumerate(command_names):
            df[f"proba_{command}"] = y_proba[:, idx]

    df.to_csv(output_path, index=False)


# ----------------------------------------------------------------------
# SINGLE MODEL RUN
# ----------------------------------------------------------------------

def run_single_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: FBCSPConfig,
    classifier_name: str,
    class_names: List[str],
    command_names: List[str],
    output_dir: Path,
    subjects_test: Optional[np.ndarray] = None,
    save_model: bool = False,
    save_features: bool = True,
) -> Dict[str, Any]:
    """
    Train and evaluate one FBCSP pipeline with one final classifier.
    """

    ensure_dir(output_dir)

    n_classes = len(class_names)

    model, pipeline_params = build_fbcsp_pipeline(
        config=config,
        classifier_name=classifier_name,
        n_classes=n_classes,
    )

    display_name = CLASSIFIER_DISPLAY_NAMES[classifier_name]

    print(f"\nTraining {display_name}...")
    model.fit(X_train, y_train)

    y_pred, y_proba = predict_with_probability(model, X_test)

    metrics = compute_metrics(
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        class_names=class_names,
        command_names=command_names,
    )

    run_config = {
        "display_name": display_name,
        "classifier_name": classifier_name,
        "pipeline_params": pipeline_params,
        "fbcsp_config": {
            "sfreq": config.sfreq,
            "bands": config.bands,
            "n_csp_components": config.n_csp_components,
            "k_features": config.k_features,
            "filter_order": config.filter_order,
            "random_state": config.random_state,
        },
        "class_names": class_names,
        "command_names": command_names,
    }

    save_json(run_config, output_dir / "config.json")
    save_json(metrics, output_dir / "metrics.json")

    save_predictions(
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        class_names=class_names,
        command_names=command_names,
        output_path=output_dir / "predictions.csv",
        subjects=subjects_test,
    )

    save_classification_report_txt(
        y_true=y_test,
        y_pred=y_pred,
        class_names=class_names,
        command_names=command_names,
        output_path=output_dir / "classification_report.txt",
    )

    save_confusion_matrix_outputs(
        y_true=y_test,
        y_pred=y_pred,
        command_names=command_names,
        output_dir=output_dir,
        title=f"Confusion Matrix - {display_name}",
    )

    save_roc_curves(
        y_true=y_test,
        y_proba=y_proba,
        class_names=class_names,
        command_names=command_names,
        output_dir=output_dir,
        title=f"One-vs-Rest ROC Curves - {display_name}",
    )

    coverage_df = compute_coverage_vs_accuracy(y_test, y_pred, y_proba)

    if not coverage_df.empty:
        coverage_df.to_csv(output_dir / "coverage_vs_accuracy.csv", index=False)
        save_coverage_plot(
            coverage_df,
            output_dir / "coverage_vs_accuracy.png",
            title=f"Coverage vs Accepted Accuracy - {display_name}",
        )

    if save_features:
        save_feature_outputs(
            model=model,
            output_dir=output_dir,
            class_names=class_names,
            command_names=command_names,
        )

    if save_model:
        joblib.dump(model, output_dir / f"{classifier_name}_fbcsp_model.joblib")

    return {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "metrics": metrics,
        "display_name": display_name,
    }


# ----------------------------------------------------------------------
# POOLED EVALUATION
# ----------------------------------------------------------------------

def run_pooled_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: FBCSPConfig,
    classifiers: List[str],
    class_names: List[str],
    command_names: List[str],
    output_dir: Path,
    subjects_test: Optional[np.ndarray] = None,
    save_models: bool = False,
) -> pd.DataFrame:
    """
    Train pooled models across all subjects.
    """

    pooled_root = output_dir / "pooled"
    ensure_dir(pooled_root)

    rows = []

    for classifier_name in classifiers:
        model_dir = pooled_root / classifier_name

        result = run_single_model(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            config=config,
            classifier_name=classifier_name,
            class_names=class_names,
            command_names=command_names,
            output_dir=model_dir,
            subjects_test=subjects_test,
            save_model=save_models,
            save_features=True,
        )

        metrics = result["metrics"]

        row = {
            "mode": "pooled",
            "classifier": classifier_name,
            "display_name": result["display_name"],
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "cohen_kappa": metrics["cohen_kappa"],
            "roc_auc_ovr_macro": metrics.get("roc_auc_ovr_macro"),
            "roc_auc_ovr_weighted": metrics.get("roc_auc_ovr_weighted"),
        }

        rows.append(row)

        print(f"\nPooled results - {result['display_name']}")
        print(f"Accuracy:          {row['accuracy']:.4f}")
        print(f"Balanced accuracy: {row['balanced_accuracy']:.4f}")
        print(f"Macro-F1:          {row['macro_f1']:.4f}")
        print(f"Cohen's kappa:     {row['cohen_kappa']:.4f}")

        if row["roc_auc_ovr_macro"] is not None:
            print(f"Macro ROC-AUC OVR: {row['roc_auc_ovr_macro']:.4f}")

    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(pooled_root / "pooled_model_comparison.csv", index=False)

    save_json(
        {"pooled_model_comparison": rows},
        pooled_root / "pooled_model_comparison.json",
    )

    save_model_comparison_plot(
        df=comparison_df,
        output_path=pooled_root / "pooled_model_comparison.png",
        title="Pooled FBCSP Classifier Comparison",
    )

    return comparison_df


# ----------------------------------------------------------------------
# SUBJECT-WISE EVALUATION
# ----------------------------------------------------------------------

def run_subjectwise_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    subjects_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    subjects_test: np.ndarray,
    config: FBCSPConfig,
    classifiers: List[str],
    class_names: List[str],
    command_names: List[str],
    output_dir: Path,
    save_models: bool = False,
) -> pd.DataFrame:
    """
    Train one model per subject for each classifier.

    This is important for MI-EEG because discriminative patterns are often
    strongly subject-specific.
    """

    subjectwise_root = output_dir / "subjectwise"
    ensure_dir(subjectwise_root)

    subjects_train = np.ravel(subjects_train)
    subjects_test = np.ravel(subjects_test)

    common_subjects = sorted(
        set(subjects_train.tolist()).intersection(set(subjects_test.tolist()))
    )

    if not common_subjects:
        raise ValueError("No common subjects found between train and test.")

    summary_rows = []

    for classifier_name in classifiers:
        classifier_dir = subjectwise_root / classifier_name
        ensure_dir(classifier_dir)

        all_true = []
        all_pred = []
        all_proba = []
        all_subjects = []
        per_subject_rows = []

        display_name = CLASSIFIER_DISPLAY_NAMES[classifier_name]

        print("\n" + "-" * 70)
        print(f"Subject-wise evaluation: {display_name}")
        print("-" * 70)

        for subject in common_subjects:
            train_mask = subjects_train == subject
            test_mask = subjects_test == subject

            subject_dir = classifier_dir / f"subject_{sanitize_filename(subject)}"

            result = run_single_model(
                X_train=X_train[train_mask],
                y_train=y_train[train_mask],
                X_test=X_test[test_mask],
                y_test=y_test[test_mask],
                config=config,
                classifier_name=classifier_name,
                class_names=class_names,
                command_names=command_names,
                output_dir=subject_dir,
                subjects_test=subjects_test[test_mask],
                save_model=save_models,
                save_features=False,
            )

            metrics = result["metrics"]

            per_subject_rows.append({
                "subject": subject,
                "classifier": classifier_name,
                "display_name": display_name,
                "n_train": int(np.sum(train_mask)),
                "n_test": int(np.sum(test_mask)),
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "cohen_kappa": metrics["cohen_kappa"],
                "roc_auc_ovr_macro": metrics.get("roc_auc_ovr_macro"),
                "roc_auc_ovr_weighted": metrics.get("roc_auc_ovr_weighted"),
            })

            all_true.append(y_test[test_mask])
            all_pred.append(result["y_pred"])
            all_subjects.append(subjects_test[test_mask])

            if result["y_proba"] is not None:
                all_proba.append(result["y_proba"])

        per_subject_df = pd.DataFrame(per_subject_rows)
        per_subject_df.to_csv(classifier_dir / "per_subject_metrics.csv", index=False)

        y_true_all = np.concatenate(all_true)
        y_pred_all = np.concatenate(all_pred)
        subjects_all = np.concatenate(all_subjects)

        if len(all_proba) == len(common_subjects):
            y_proba_all = np.concatenate(all_proba)
        else:
            y_proba_all = None

        aggregate_metrics = compute_metrics(
            y_true=y_true_all,
            y_pred=y_pred_all,
            y_proba=y_proba_all,
            class_names=class_names,
            command_names=command_names,
        )

        aggregate_metrics["per_subject_mean"] = {
            "accuracy": per_subject_df["accuracy"].mean(),
            "balanced_accuracy": per_subject_df["balanced_accuracy"].mean(),
            "macro_f1": per_subject_df["macro_f1"].mean(),
            "cohen_kappa": per_subject_df["cohen_kappa"].mean(),
            "roc_auc_ovr_macro": per_subject_df["roc_auc_ovr_macro"].mean(),
        }

        aggregate_metrics["per_subject_std"] = {
            "accuracy": per_subject_df["accuracy"].std(),
            "balanced_accuracy": per_subject_df["balanced_accuracy"].std(),
            "macro_f1": per_subject_df["macro_f1"].std(),
            "cohen_kappa": per_subject_df["cohen_kappa"].std(),
            "roc_auc_ovr_macro": per_subject_df["roc_auc_ovr_macro"].std(),
        }

        save_json(aggregate_metrics, classifier_dir / "aggregate_metrics.json")

        save_predictions(
            y_true=y_true_all,
            y_pred=y_pred_all,
            y_proba=y_proba_all,
            class_names=class_names,
            command_names=command_names,
            output_path=classifier_dir / "aggregate_predictions.csv",
            subjects=subjects_all,
        )

        save_confusion_matrix_outputs(
            y_true=y_true_all,
            y_pred=y_pred_all,
            command_names=command_names,
            output_dir=classifier_dir,
            title=f"Aggregate Confusion Matrix - Subject-wise {display_name}",
            prefix="aggregate_",
        )

        save_roc_curves(
            y_true=y_true_all,
            y_proba=y_proba_all,
            class_names=class_names,
            command_names=command_names,
            output_dir=classifier_dir,
            title=f"Aggregate ROC Curves - Subject-wise {display_name}",
            prefix="aggregate_",
        )

        coverage_df = compute_coverage_vs_accuracy(y_true_all, y_pred_all, y_proba_all)

        if not coverage_df.empty:
            coverage_df.to_csv(
                classifier_dir / "aggregate_coverage_vs_accuracy.csv",
                index=False,
            )
            save_coverage_plot(
                coverage_df,
                classifier_dir / "aggregate_coverage_vs_accuracy.png",
                title=f"Aggregate Coverage vs Accuracy - Subject-wise {display_name}",
            )

        summary_row = {
            "mode": "subjectwise_aggregate",
            "classifier": classifier_name,
            "display_name": display_name,
            "accuracy": aggregate_metrics["accuracy"],
            "balanced_accuracy": aggregate_metrics["balanced_accuracy"],
            "macro_f1": aggregate_metrics["macro_f1"],
            "cohen_kappa": aggregate_metrics["cohen_kappa"],
            "roc_auc_ovr_macro": aggregate_metrics.get("roc_auc_ovr_macro"),
            "roc_auc_ovr_weighted": aggregate_metrics.get("roc_auc_ovr_weighted"),
            "per_subject_mean_accuracy": aggregate_metrics["per_subject_mean"]["accuracy"],
            "per_subject_std_accuracy": aggregate_metrics["per_subject_std"]["accuracy"],
            "per_subject_mean_macro_f1": aggregate_metrics["per_subject_mean"]["macro_f1"],
            "per_subject_std_macro_f1": aggregate_metrics["per_subject_std"]["macro_f1"],
        }

        summary_rows.append(summary_row)

        print(f"\nSubject-wise aggregate results - {display_name}")
        print(f"Accuracy:          {summary_row['accuracy']:.4f}")
        print(f"Balanced accuracy: {summary_row['balanced_accuracy']:.4f}")
        print(f"Macro-F1:          {summary_row['macro_f1']:.4f}")
        print(f"Cohen's kappa:     {summary_row['cohen_kappa']:.4f}")

        if summary_row["roc_auc_ovr_macro"] is not None:
            print(f"Macro ROC-AUC OVR: {summary_row['roc_auc_ovr_macro']:.4f}")

        print(
            f"Per-subject accuracy mean ± std: "
            f"{summary_row['per_subject_mean_accuracy']:.4f} ± "
            f"{summary_row['per_subject_std_accuracy']:.4f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(
        subjectwise_root / "subjectwise_model_comparison.csv",
        index=False,
    )

    save_json(
        {"subjectwise_model_comparison": summary_rows},
        subjectwise_root / "subjectwise_model_comparison.json",
    )

    save_model_comparison_plot(
        df=summary_df,
        output_path=subjectwise_root / "subjectwise_model_comparison.png",
        title="Subject-wise FBCSP Classifier Comparison",
    )

    return summary_df


# ----------------------------------------------------------------------
# ARGPARSE
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "FBCSP + feature selection + classifier ablation for "
            "4-class Motor Imagery EEG."
        )
    )

    parser.add_argument(
        "--data_path",
        type=str,
        default="processed/bciciv2a_csp_ready.npz",
        help="Path to CSP-ready .npz file generated by 4-split_and_preprocess.py.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/baseline_fbcsp",
        help="Directory where FBCSP results will be saved.",
    )

    parser.add_argument(
        "--mode",
        type=str,
        choices=["pooled", "subjectwise", "both"],
        default="both",
        help="Evaluation mode: pooled, subjectwise, or both.",
    )

    parser.add_argument(
        "--classifiers",
        type=str,
        default="all",
        help=(
            "Classifiers to run: all, lda, logistic_regression, xgboost, "
            "or comma-separated list such as lda,logistic_regression,xgboost."
        ),
    )

    parser.add_argument(
        "--sfreq",
        type=float,
        default=250.0,
        help="Sampling frequency in Hz.",
    )

    parser.add_argument(
        "--n_csp_components",
        type=int,
        default=4,
        help="Number of CSP components per frequency band.",
    )

    parser.add_argument(
        "--k_features",
        type=int,
        default=12,
        help="Number of selected FBCSP features.",
    )

    parser.add_argument(
        "--filter_order",
        type=int,
        default=4,
        help="Butterworth filter order.",
    )

    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--save_models",
        action="store_true",
        help=(
            "If enabled, save fitted models as .joblib files. "
            "These files should not be pushed to GitHub."
        ),
    )

    return parser.parse_args()


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    classifiers = parse_classifier_list(args.classifiers)

    data = load_npz_dataset(data_path)

    X_train = data["X_train"]
    y_train = np.ravel(data["y_train"]).astype(int)
    X_test = data["X_test"]
    y_test = np.ravel(data["y_test"]).astype(int)

    validate_data(X_train, y_train, X_test, y_test)

    class_names, command_names = get_class_and_command_names(data)

    sfreq = float(np.ravel(data["sfreq"])[0]) if "sfreq" in data else args.sfreq

    config = FBCSPConfig(
        sfreq=sfreq,
        n_csp_components=args.n_csp_components,
        k_features=args.k_features,
        filter_order=args.filter_order,
        random_state=args.random_state,
    )

    print("\n" + "=" * 70)
    print("FBCSP CLASSIFIER ABLATION")
    print("=" * 70)
    print(f"Data path:       {data_path}")
    print(f"Output dir:      {output_dir}")
    print(f"Mode:            {args.mode}")
    print(f"Classifiers:     {classifiers}")
    print(f"X_train shape:   {X_train.shape}")
    print(f"X_test shape:    {X_test.shape}")
    print(f"Classes:         {class_names}")
    print(f"Commands:        {command_names}")
    print(f"Sampling freq:   {config.sfreq}")
    print(f"Bands:           {config.bands}")
    print(f"CSP components:  {config.n_csp_components} per band")
    print(f"K features:      {min(config.k_features, len(config.bands) * config.n_csp_components)}")
    print(f"Save models:     {args.save_models}")
    print("=" * 70 + "\n")

    global_config = {
        "data_path": str(data_path),
        "output_dir": str(output_dir),
        "mode": args.mode,
        "classifiers": classifiers,
        "sfreq": config.sfreq,
        "bands": config.bands,
        "n_csp_components": config.n_csp_components,
        "k_features": min(config.k_features, len(config.bands) * config.n_csp_components),
        "filter_order": config.filter_order,
        "random_state": config.random_state,
        "class_names": class_names,
        "command_names": command_names,
        "methodological_reference": (
            "Ang et al., 2012 - Filter Bank Common Spatial Pattern Algorithm "
            "on BCI Competition IV Datasets 2a and 2b"
        ),
        "interpretation": (
            "Classifier ablation on top of a fixed FBCSP representation. "
            "This separates the contribution of EEG-specific feature extraction "
            "from the contribution of the final decision model."
        ),
    }

    save_json(global_config, output_dir / "config.json")

    summary_frames = []

    if args.mode in {"pooled", "both"}:
        pooled_df = run_pooled_models(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            config=config,
            classifiers=classifiers,
            class_names=class_names,
            command_names=command_names,
            output_dir=output_dir,
            subjects_test=data.get("subjects_test"),
            save_models=args.save_models,
        )

        summary_frames.append(pooled_df)

    subject_keys_available = "subjects_train" in data and "subjects_test" in data

    if args.mode in {"subjectwise", "both"}:
        if not subject_keys_available:
            print(
                "Subject-wise mode requested, but subjects_train/subjects_test "
                "were not found in the input .npz. Skipping subject-wise analysis."
            )
        else:
            subjectwise_df = run_subjectwise_models(
                X_train=X_train,
                y_train=y_train,
                subjects_train=data["subjects_train"],
                X_test=X_test,
                y_test=y_test,
                subjects_test=data["subjects_test"],
                config=config,
                classifiers=classifiers,
                class_names=class_names,
                command_names=command_names,
                output_dir=output_dir,
                save_models=args.save_models,
            )

            summary_frames.append(subjectwise_df)

    if summary_frames:
        global_summary_df = pd.concat(summary_frames, axis=0, ignore_index=True)
        global_summary_df.to_csv(output_dir / "global_model_comparison.csv", index=False)

        save_json(
            {"global_model_comparison": global_summary_df.to_dict(orient="records")},
            output_dir / "global_model_comparison.json",
        )

    print(f"\nResults saved in: {output_dir.resolve()}")


# ----------------------------------------------------------------------
# ENTRY POINT
# ----------------------------------------------------------------------

if __name__ == "__main__":
    main()