# ======================================================================
# FBCSP BASELINE FOR BCI COMPETITION IV-2a
# ======================================================================
# Project:
# Robust and interpretable 4-class Motor Imagery EEG decoding for
# high-level assistive command selection.
#
# Questo script implementa una baseline classica EEG-specific:
#
#   Filter Bank -> CSP -> Feature Selection -> LDA
#
# Riferimento metodologico principale:
# Ang et al., 2012 - Filter Bank Common Spatial Pattern Algorithm on
# BCI Competition IV Datasets 2a and 2b.
#
# Input consigliato:
#   processed/bciciv2a_csp_ready.npz
#
# Output:
#   results/baseline_fbcsp/
#
# Uso:
#   python 6-baseline_fbcsp.py --data_path processed/bciciv2a_csp_ready.npz --mode both
# ======================================================================

from __future__ import annotations

import argparse
import json
import re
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
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
    roc_curve,
    auc,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import label_binarize


# ----------------------------------------------------------------------
# CONFIGURAZIONE SCIENTIFICA DEL PROGETTO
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
    Configurazione della baseline FBCSP.

    Le sottobande sono scelte dentro 8-30 Hz, coerentemente con il preprocessing
    CSP-ready già generato. Coprono mu e beta, cioè le bande più rilevanti per
    Motor Imagery EEG.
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


# ----------------------------------------------------------------------
# UTILITY GENERALI
# ----------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def sanitize_filename(value: Any) -> str:
    """Rende una stringa sicura per nomi di file/cartelle."""
    text = str(value)
    text = re.sub(r"[^a-zA-Z0-9_.-]+", "_", text)
    return text.strip("_") or "unknown"


def to_jsonable(obj: Any) -> Any:
    """Converte numpy/pandas types in tipi serializzabili in JSON."""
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
    """Converte array numpy di stringhe/bytes/object in lista di stringhe."""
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
    Carica il file .npz prodotto da 4-split_and_preprocess.py.
    """
    if not data_path.exists():
        raise FileNotFoundError(f"File not found: {data_path}")

    data = np.load(data_path, allow_pickle=True)

    required = ["X_train", "y_train", "X_test", "y_test"]
    missing = [key for key in required if key not in data.files]
    if missing:
        raise KeyError(
            f"Missing required keys in {data_path}: {missing}. "
            f"Available keys: {data.files}"
        )

    out: Dict[str, Any] = {key: data[key] for key in data.files}
    return out


def get_class_and_command_names(data: Dict[str, Any]) -> Tuple[List[str], List[str]]:
    """
    Recupera class_names e command_names dal file .npz, con fallback robusti.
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


def validate_data(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> None:
    """
    Controlli minimi di consistenza per evitare errori silenziosi.
    """
    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError(
            "Expected X_train and X_test with shape "
            "(n_trials, n_channels, n_samples). "
            f"Got {X_train.shape} and {X_test.shape}."
        )

    if X_train.shape[1:] != X_test.shape[1:]:
        raise ValueError(
            f"Train/test trial shapes differ: {X_train.shape[1:]} vs {X_test.shape[1:]}"
        )

    if X_train.shape[0] != len(y_train):
        raise ValueError("X_train and y_train have inconsistent lengths.")

    if X_test.shape[0] != len(y_test):
        raise ValueError("X_test and y_test have inconsistent lengths.")

    if len(np.unique(y_train)) < 2:
        raise ValueError("Training labels contain fewer than 2 classes.")


# ----------------------------------------------------------------------
# TRANSFORMER FBCSP
# ----------------------------------------------------------------------

class FilterBankCSP(BaseEstimator, TransformerMixin):
    """
    Estrae feature FBCSP.

    Per ogni sottobanda:
    1. filtra i trial EEG;
    2. addestra CSP sul training set;
    3. trasforma i trial in log-varianze CSP;
    4. concatena le feature di tutte le sottobande.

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
                self.feature_names_.append(f"band_{low:g}_{high:g}_csp_{comp_idx}")

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "csps_"):
            raise RuntimeError("FilterBankCSP must be fitted before calling transform().")

        features_per_band = []
        for csp, (low, high) in zip(self.csps_, self.bands):
            X_band = self._bandpass(X, low, high)
            features_per_band.append(csp.transform(X_band))

        return np.concatenate(features_per_band, axis=1)

    def get_feature_names_out(self) -> np.ndarray:
        if not hasattr(self, "feature_names_"):
            raise RuntimeError("FilterBankCSP must be fitted before feature names are available.")
        return np.array(self.feature_names_)


# ----------------------------------------------------------------------
# MODELLO
# ----------------------------------------------------------------------

def build_fbcsp_pipeline(config: FBCSPConfig) -> Pipeline:
    """
    Costruisce la pipeline:
    FBCSP -> SelectKBest(mutual information) -> LDA shrinkage.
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

    classifier = LinearDiscriminantAnalysis(
        solver="lsqr",
        shrinkage="auto",
    )

    return Pipeline(
        steps=[
            ("fbcsp", fbcsp),
            ("feature_selection", selector),
            ("classifier", classifier),
        ]
    )


# ----------------------------------------------------------------------
# METRICHE E PLOT
# ----------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
    command_names: List[str],
) -> Dict[str, Any]:
    labels = np.arange(len(class_names))
    target_names = [f"{label}->{cmd}" for label, cmd in zip(class_names, command_names)]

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
    target_names = [f"{label}->{cmd}" for label, cmd in zip(class_names, command_names)]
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
    prefix: str = "",
) -> None:
    labels = np.arange(len(command_names))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    cm_df = pd.DataFrame(cm, index=command_names, columns=command_names)
    cm_df.to_csv(output_dir / f"{prefix}confusion_matrix.csv")

    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=command_names)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp.plot(ax=ax, values_format="d")
    ax.set_title("FBCSP confusion matrix")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}confusion_matrix.png", dpi=300)
    plt.close(fig)


def save_roc_curves(
    y_true: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
    command_names: List[str],
    output_dir: Path,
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
    ax.set_title("FBCSP one-vs-rest ROC curves")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix}roc_curves_ovr.png", dpi=300)
    plt.close(fig)

    pd.DataFrame(rows).to_csv(output_dir / f"{prefix}roc_auc_per_class.csv", index=False)


def compute_coverage_vs_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
) -> pd.DataFrame:
    """
    Curva preliminare per reject option.

    Confidence = massima probabilità predetta.
    Una predizione è accettata se confidence >= threshold.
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


def save_coverage_plot(df: pd.DataFrame, output_path: Path) -> None:
    if df.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(df["coverage"], df["accepted_accuracy"], marker="o")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accuracy on accepted predictions")
    ax.set_title("Coverage vs accepted accuracy")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------
# INTERPRETABILITY LEGGERA: FEATURE E CSP PATTERNS
# ----------------------------------------------------------------------

def save_feature_outputs(
    model: Pipeline,
    output_dir: Path,
    class_names: List[str],
    command_names: List[str],
) -> None:
    """
    Salva informazioni utili per interpretabilità:
    - score mutual information delle feature FBCSP;
    - feature selezionate;
    - coefficienti LDA;
    - CSP patterns/filters per ogni banda.
    """
    fbcsp: FilterBankCSP = model.named_steps["fbcsp"]
    selector: SelectKBest = model.named_steps["feature_selection"]
    classifier: LinearDiscriminantAnalysis = model.named_steps["classifier"]

    feature_names = fbcsp.get_feature_names_out()
    scores = selector.scores_
    support = selector.get_support()

    feature_df = pd.DataFrame({
        "feature_name": feature_names,
        "mutual_information_score": scores,
        "selected": support,
    }).sort_values("mutual_information_score", ascending=False)
    feature_df.to_csv(output_dir / "fbcsp_feature_scores.csv", index=False)

    selected_feature_names = feature_names[support]

    if hasattr(classifier, "coef_"):
        rows = []
        coef = classifier.coef_
        for class_idx, (label, command) in enumerate(zip(class_names, command_names)):
            for feat_idx, feat_name in enumerate(selected_feature_names):
                value = coef[class_idx, feat_idx]
                rows.append({
                    "class_index": class_idx,
                    "class_name": label,
                    "command": command,
                    "feature_name": feat_name,
                    "lda_coef": value,
                    "abs_lda_coef": abs(value),
                })
        pd.DataFrame(rows).to_csv(output_dir / "lda_coefficients.csv", index=False)

    patterns_dir = output_dir / "csp_patterns"
    ensure_dir(patterns_dir)

    for band_idx, ((low, high), csp) in enumerate(zip(fbcsp.bands, fbcsp.csps_)):
        np.save(patterns_dir / f"patterns_band_{low:g}_{high:g}.npy", csp.patterns_)
        np.save(patterns_dir / f"filters_band_{low:g}_{high:g}.npy", csp.filters_)


# ----------------------------------------------------------------------
# TRAIN/EVALUATION
# ----------------------------------------------------------------------

def predict_with_probability(model: Pipeline, X: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X) if hasattr(model, "predict_proba") else None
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
        "true_class": [class_names[i] for i in y_true],
        "pred_class": [class_names[i] for i in y_pred],
        "true_command": [command_names[i] for i in y_true],
        "pred_command": [command_names[i] for i in y_pred],
        "correct": y_true == y_pred,
    })

    if subjects is not None:
        df.insert(0, "subject", subjects)

    if y_proba is not None:
        df["confidence"] = np.max(y_proba, axis=1)
        for idx, command in enumerate(command_names):
            df[f"proba_{command}"] = y_proba[:, idx]

    df.to_csv(output_path, index=False)


def run_single_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    config: FBCSPConfig,
    class_names: List[str],
    command_names: List[str],
    output_dir: Path,
    subjects_test: Optional[np.ndarray] = None,
    save_model: bool = True,
    save_features: bool = True,
) -> Dict[str, Any]:
    """
    Addestra e valuta una singola pipeline FBCSP.
    """
    ensure_dir(output_dir)

    model = build_fbcsp_pipeline(config)
    model.fit(X_train, y_train)

    y_pred, y_proba = predict_with_probability(model, X_test)

    metrics = compute_metrics(
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba,
        class_names=class_names,
        command_names=command_names,
    )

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
    )

    save_roc_curves(
        y_true=y_test,
        y_proba=y_proba,
        class_names=class_names,
        command_names=command_names,
        output_dir=output_dir,
    )

    coverage_df = compute_coverage_vs_accuracy(y_test, y_pred, y_proba)
    if not coverage_df.empty:
        coverage_df.to_csv(output_dir / "coverage_vs_accuracy.csv", index=False)
        save_coverage_plot(coverage_df, output_dir / "coverage_vs_accuracy.png")

    if save_features:
        save_feature_outputs(
            model=model,
            output_dir=output_dir,
            class_names=class_names,
            command_names=command_names,
        )

    if save_model:
        joblib.dump(model, output_dir / "fbcsp_lda_model.joblib")

    return {
        "model": model,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "metrics": metrics,
    }


def run_subjectwise_models(
    X_train: np.ndarray,
    y_train: np.ndarray,
    subjects_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    subjects_test: np.ndarray,
    config: FBCSPConfig,
    class_names: List[str],
    command_names: List[str],
    output_dir: Path,
) -> Dict[str, Any]:
    """
    Addestra un modello separato per ogni soggetto.

    Questo è importante per MI-EEG perché le feature discriminative sono spesso
    fortemente soggetto-specifiche.
    """
    ensure_dir(output_dir)

    subjects_train = np.ravel(subjects_train)
    subjects_test = np.ravel(subjects_test)

    common_subjects = sorted(set(subjects_train.tolist()).intersection(set(subjects_test.tolist())))

    rows = []
    all_true = []
    all_pred = []
    all_proba = []
    all_subjects = []

    for subject in common_subjects:
        train_mask = subjects_train == subject
        test_mask = subjects_test == subject

        subject_dir = output_dir / f"subject_{sanitize_filename(subject)}"

        result = run_single_model(
            X_train=X_train[train_mask],
            y_train=y_train[train_mask],
            X_test=X_test[test_mask],
            y_test=y_test[test_mask],
            config=config,
            class_names=class_names,
            command_names=command_names,
            output_dir=subject_dir,
            subjects_test=subjects_test[test_mask],
            save_model=True,
            save_features=False,
        )

        metrics = result["metrics"]
        rows.append({
            "subject": subject,
            "n_train": int(np.sum(train_mask)),
            "n_test": int(np.sum(test_mask)),
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "cohen_kappa": metrics["cohen_kappa"],
            "roc_auc_ovr_macro": metrics.get("roc_auc_ovr_macro"),
        })

        all_true.append(y_test[test_mask])
        all_pred.append(result["y_pred"])
        all_subjects.append(subjects_test[test_mask])

        if result["y_proba"] is not None:
            all_proba.append(result["y_proba"])

    per_subject_df = pd.DataFrame(rows)
    per_subject_df.to_csv(output_dir / "per_subject_metrics.csv", index=False)

    y_true_all = np.concatenate(all_true)
    y_pred_all = np.concatenate(all_pred)
    subjects_all = np.concatenate(all_subjects)
    y_proba_all = np.concatenate(all_proba) if len(all_proba) == len(common_subjects) else None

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
    }
    aggregate_metrics["per_subject_std"] = {
        "accuracy": per_subject_df["accuracy"].std(),
        "balanced_accuracy": per_subject_df["balanced_accuracy"].std(),
        "macro_f1": per_subject_df["macro_f1"].std(),
        "cohen_kappa": per_subject_df["cohen_kappa"].std(),
    }

    save_json(aggregate_metrics, output_dir / "aggregate_metrics.json")

    save_predictions(
        y_true=y_true_all,
        y_pred=y_pred_all,
        y_proba=y_proba_all,
        class_names=class_names,
        command_names=command_names,
        output_path=output_dir / "aggregate_predictions.csv",
        subjects=subjects_all,
    )

    save_confusion_matrix_outputs(
        y_true=y_true_all,
        y_pred=y_pred_all,
        command_names=command_names,
        output_dir=output_dir,
        prefix="aggregate_",
    )

    save_roc_curves(
        y_true=y_true_all,
        y_proba=y_proba_all,
        class_names=class_names,
        command_names=command_names,
        output_dir=output_dir,
        prefix="aggregate_",
    )

    coverage_df = compute_coverage_vs_accuracy(y_true_all, y_pred_all, y_proba_all)
    if not coverage_df.empty:
        coverage_df.to_csv(output_dir / "aggregate_coverage_vs_accuracy.csv", index=False)
        save_coverage_plot(coverage_df, output_dir / "aggregate_coverage_vs_accuracy.png")

    return {
        "per_subject_metrics": per_subject_df,
        "aggregate_metrics": aggregate_metrics,
    }


# ----------------------------------------------------------------------
# ARGPARSE E MAIN
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FBCSP + feature selection + LDA baseline for 4-class MI EEG."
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
    parser.add_argument("--sfreq", type=float, default=250.0, help="Sampling frequency in Hz.")
    parser.add_argument("--n_csp_components", type=int, default=4, help="CSP components per band.")
    parser.add_argument("--k_features", type=int, default=12, help="Number of selected FBCSP features.")
    parser.add_argument("--filter_order", type=int, default=4, help="Butterworth filter order.")
    parser.add_argument("--random_state", type=int, default=42, help="Random seed.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    data_path = Path(args.data_path)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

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
    print("FBCSP BASELINE")
    print("=" * 70)
    print(f"Data path:      {data_path}")
    print(f"Output dir:     {output_dir}")
    print(f"X_train shape:  {X_train.shape}")
    print(f"X_test shape:   {X_test.shape}")
    print(f"Classes:        {class_names}")
    print(f"Commands:       {command_names}")
    print(f"Sampling freq:  {config.sfreq}")
    print(f"Bands:          {config.bands}")
    print(f"CSP components: {config.n_csp_components} per band")
    print(f"K features:     {min(config.k_features, len(config.bands) * config.n_csp_components)}")
    print("=" * 70 + "\n")

    save_json(
        {
            "data_path": str(data_path),
            "output_dir": str(output_dir),
            "sfreq": config.sfreq,
            "bands": config.bands,
            "n_csp_components": config.n_csp_components,
            "k_features": min(config.k_features, len(config.bands) * config.n_csp_components),
            "filter_order": config.filter_order,
            "random_state": config.random_state,
            "class_names": class_names,
            "command_names": command_names,
            "methodological_reference": "Ang et al., 2012 - Filter Bank Common Spatial Pattern Algorithm on BCI Competition IV Datasets 2a and 2b",
        },
        output_dir / "config.json",
    )

    if args.mode in {"pooled", "both"}:
        pooled_dir = output_dir / "pooled"
        pooled_result = run_single_model(
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            config=config,
            class_names=class_names,
            command_names=command_names,
            output_dir=pooled_dir,
            subjects_test=data.get("subjects_test"),
            save_model=True,
            save_features=True,
        )

        m = pooled_result["metrics"]
        print("Pooled FBCSP results")
        print(f"Accuracy:          {m['accuracy']:.4f}")
        print(f"Balanced accuracy: {m['balanced_accuracy']:.4f}")
        print(f"Macro-F1:          {m['macro_f1']:.4f}")
        print(f"Cohen's kappa:     {m['cohen_kappa']:.4f}")
        if m.get("roc_auc_ovr_macro") is not None:
            print(f"Macro ROC-AUC OVR: {m['roc_auc_ovr_macro']:.4f}")
        print()

    subject_keys_available = "subjects_train" in data and "subjects_test" in data

    if args.mode in {"subjectwise", "both"}:
        if not subject_keys_available:
            print(
                "Subject-wise mode requested, but subjects_train/subjects_test "
                "were not found in the input .npz. Skipping subject-wise analysis."
            )
        else:
            subjectwise_dir = output_dir / "subjectwise"
            subjectwise_result = run_subjectwise_models(
                X_train=X_train,
                y_train=y_train,
                subjects_train=data["subjects_train"],
                X_test=X_test,
                y_test=y_test,
                subjects_test=data["subjects_test"],
                config=config,
                class_names=class_names,
                command_names=command_names,
                output_dir=subjectwise_dir,
            )

            agg = subjectwise_result["aggregate_metrics"]
            print("Subject-wise FBCSP aggregate results")
            print(f"Accuracy:          {agg['accuracy']:.4f}")
            print(f"Balanced accuracy: {agg['balanced_accuracy']:.4f}")
            print(f"Macro-F1:          {agg['macro_f1']:.4f}")
            print(f"Cohen's kappa:     {agg['cohen_kappa']:.4f}")
            if agg.get("roc_auc_ovr_macro") is not None:
                print(f"Macro ROC-AUC OVR: {agg['roc_auc_ovr_macro']:.4f}")

            print("\nPer-subject mean ± std")
            print(
                f"Accuracy:          {agg['per_subject_mean']['accuracy']:.4f} ± "
                f"{agg['per_subject_std']['accuracy']:.4f}"
            )
            print(
                f"Balanced accuracy: {agg['per_subject_mean']['balanced_accuracy']:.4f} ± "
                f"{agg['per_subject_std']['balanced_accuracy']:.4f}"
            )
            print(
                f"Macro-F1:          {agg['per_subject_mean']['macro_f1']:.4f} ± "
                f"{agg['per_subject_std']['macro_f1']:.4f}"
            )
            print(
                f"Cohen's kappa:     {agg['per_subject_mean']['cohen_kappa']:.4f} ± "
                f"{agg['per_subject_std']['cohen_kappa']:.4f}"
            )

    print(f"\nResults saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
