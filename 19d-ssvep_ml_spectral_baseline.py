# ======================================================================
# 19d-SSVEP MACHINE LEARNING SPECTRAL BASELINE
# ======================================================================
# Project:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# This script implements a classical / machine-learning SSVEP baseline:
#
#   EEG trial -> FFT spectral features -> classifier -> target prediction
#
# Classifiers:
#   1. Logistic Regression
#   2. XGBoost, if installed
#
# Main goal:
# Provide a non-deep-learning SSVEP baseline before EEGNet and SSVEPformer.
#
# Recommended first run:
#   python 19d-ssvep_ml_spectral_baseline.py --dataset Nakanishi2015 --data_dir ssvep_processed_nakanishi2015 --classifiers all
#
# Notes:
# - This script does not train SSVEPformer.
# - It uses frequency-domain features designed for SSVEP.
# - It automatically prints what it loads, what it extracts, and what it saves.
# ======================================================================


from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ----------------------------------------------------------------------
# DEFAULT TARGET FREQUENCIES
# ----------------------------------------------------------------------

DEFAULT_TARGET_FREQUENCIES = {
    "MAMEM1": [6.66, 7.50, 8.57, 10.00, 12.00],
    "Nakanishi2015": [
        9.25, 9.75, 10.25, 10.75,
        11.25, 11.75, 12.25, 12.75,
        13.25, 13.75, 14.25, 14.75,
    ],
    "Wang2016": [8.0 + 0.2 * i for i in range(40)],
}


# ----------------------------------------------------------------------
# PRINT UTILITIES
# ----------------------------------------------------------------------

def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_subheader(title: str) -> None:
    print("\n" + "-" * 80)
    print(title)
    print("-" * 80)


def print_kv(key: str, value: Any) -> None:
    print(f"{key:<38}: {value}")


def elapsed(start_time: float) -> str:
    return f"{time.time() - start_time:.2f} s"


def describe_array(name: str, arr: np.ndarray) -> None:
    print_subheader(f"Array summary: {name}")
    print_kv("shape", arr.shape)
    print_kv("dtype", arr.dtype)

    if np.issubdtype(arr.dtype, np.number):
        print_kv("min", f"{np.nanmin(arr):.6f}")
        print_kv("max", f"{np.nanmax(arr):.6f}")
        print_kv("mean", f"{np.nanmean(arr):.6f}")
        print_kv("std", f"{np.nanstd(arr):.6f}")


def describe_labels(
    name: str,
    y: np.ndarray,
    class_names: List[str],
) -> None:
    print_subheader(f"Label distribution: {name}")

    values, counts = np.unique(y, return_counts=True)

    for value, count in zip(values, counts):
        value_int = int(value)
        if 0 <= value_int < len(class_names):
            label_name = class_names[value_int]
        else:
            label_name = f"class_{value_int}"

        print(f"label {value_int:<3} | {label_name:<12} : {count} trials")

    print_kv("total labels", len(y))


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(obj: Dict[str, Any], path: Path) -> None:
    def convert(value: Any) -> Any:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, dict):
            return {str(k): convert(v) for k, v in value.items()}
        if isinstance(value, list):
            return [convert(v) for v in value]
        if isinstance(value, tuple):
            return [convert(v) for v in value]
        return value

    with path.open("w", encoding="utf-8") as f:
        json.dump(convert(obj), f, indent=4)


# ----------------------------------------------------------------------
# ARGUMENTS
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SSVEP spectral machine-learning baseline."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default="Nakanishi2015",
        choices=["MAMEM1", "Nakanishi2015", "Wang2016"],
        help="Dataset name used for defaults and output naming.",
    )

    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Directory containing the processed SSVEP .npz file.",
    )

    parser.add_argument(
        "--data_path",
        type=str,
        default=None,
        help="Exact .npz file path. If provided, it overrides --data_dir.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/baseline_ssvep_ml",
        help="Root directory for saved results.",
    )

    parser.add_argument(
        "--classifiers",
        type=str,
        default="all",
        help="Classifiers to run: all, logistic_regression, xgboost.",
    )

    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Test size used only if the input file does not already contain train/test arrays.",
    )

    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed.",
    )

    parser.add_argument(
        "--sfreq",
        type=float,
        default=250.0,
        help="Sampling frequency fallback if not found in the .npz file.",
    )

    parser.add_argument(
        "--harmonics",
        type=int,
        default=3,
        help="Number of SSVEP harmonics used as spectral features.",
    )

    parser.add_argument(
        "--window_hz",
        type=float,
        default=0.25,
        help="Frequency window around each target/harmonic used for averaging spectral power.",
    )

    parser.add_argument(
        "--target_freqs",
        type=str,
        default=None,
        help="Optional comma-separated target frequencies, e.g. 9.25,9.75,10.25.",
    )

    return parser.parse_args()


# ----------------------------------------------------------------------
# FILE DISCOVERY AND LOADING
# ----------------------------------------------------------------------

def find_candidate_npz_files(data_dir: Path) -> List[Path]:
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    return sorted(data_dir.rglob("*.npz"))


def npz_keys(path: Path) -> List[str]:
    with np.load(path, allow_pickle=True) as data:
        return list(data.files)


def score_npz_candidate(path: Path) -> int:
    keys = set(npz_keys(path))

    score = 0

    if {"X_train", "y_train", "X_test", "y_test"}.issubset(keys):
        score += 100

    if {"X", "y"}.issubset(keys):
        score += 80

    if {"data", "labels"}.issubset(keys):
        score += 60

    lower_name = path.name.lower()

    if "processed" in lower_name:
        score += 10
    if "ssvep" in lower_name:
        score += 10
    if "dataset" in lower_name:
        score += 5

    return score


def select_data_file(args: argparse.Namespace) -> Path:
    print_header("STEP 1 - SELECTING INPUT DATA FILE")

    if args.data_path is not None:
        data_path = Path(args.data_path)
        print_kv("Using explicit --data_path", data_path)

        if not data_path.exists():
            raise FileNotFoundError(f"Input file not found: {data_path}")

        return data_path

    if args.data_dir is not None:
        data_dir = Path(args.data_dir)
    else:
        default_dirs = {
            "MAMEM1": Path("ssvep_processed"),
            "Nakanishi2015": Path("ssvep_processed_nakanishi2015"),
            "Wang2016": Path("ssvep_processed_wang2016"),
        }
        data_dir = default_dirs[args.dataset]

    print_kv("Dataset", args.dataset)
    print_kv("Data directory", data_dir.resolve())

    candidates = find_candidate_npz_files(data_dir)

    if not candidates:
        raise FileNotFoundError(f"No .npz files found in {data_dir}")

    print("\nCandidate .npz files found:")
    scored_candidates = []

    for idx, path in enumerate(candidates):
        score = score_npz_candidate(path)
        scored_candidates.append((score, path))

        try:
            keys = npz_keys(path)
        except Exception as exc:
            keys = [f"Could not read keys: {exc}"]

        print(f"\n[{idx}] {path}")
        print(f"    score: {score}")
        print(f"    keys : {keys}")

    scored_candidates.sort(key=lambda x: x[0], reverse=True)
    selected = scored_candidates[0][1]

    print_subheader("Selected input file")
    print_kv("Selected file", selected)
    print_kv("Absolute path", selected.resolve())
    print_kv("Selection score", scored_candidates[0][0])

    return selected


def load_npz_as_dict(path: Path) -> Dict[str, Any]:
    print_header("STEP 2 - LOADING DATA")

    print_kv("Input file", path)
    print_kv("Absolute path", path.resolve())

    data = np.load(path, allow_pickle=True)

    print("\nKeys available in selected .npz:")
    for key in data.files:
        print(f"  - {key}")

    out = {key: data[key] for key in data.files}

    return out


# ----------------------------------------------------------------------
# DATA EXTRACTION
# ----------------------------------------------------------------------

def first_existing_key(data: Dict[str, Any], keys: List[str]) -> Optional[str]:
    for key in keys:
        if key in data:
            return key
    return None


def decode_string_array(arr: np.ndarray) -> List[str]:
    arr = np.ravel(arr)
    out = []

    for item in arr:
        if isinstance(item, bytes):
            out.append(item.decode("utf-8"))
        else:
            out.append(str(item))

    return out


def extract_train_test_arrays(
    data: Dict[str, Any],
    test_size: float,
    random_state: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """
    Supports two cases:
    1. File already has X_train, y_train, X_test, y_test.
    2. File has X and y; script creates a stratified split.
    """

    print_header("STEP 3 - EXTRACTING TRAIN/TEST ARRAYS")

    if {"X_train", "y_train", "X_test", "y_test"}.issubset(set(data.keys())):
        print("Detected existing train/test split in the .npz file.")

        X_train = data["X_train"]
        y_train = np.ravel(data["y_train"])
        X_test = data["X_test"]
        y_test = np.ravel(data["y_test"])

        split_description = "existing_train_test_split"

    else:
        x_key = first_existing_key(data, ["X", "x", "data", "epochs", "X_all"])
        y_key = first_existing_key(data, ["y", "labels", "targets", "y_all"])

        if x_key is None or y_key is None:
            raise KeyError(
                "Could not find either X_train/y_train/X_test/y_test or X/y-like keys. "
                f"Available keys: {list(data.keys())}"
            )

        print("No train/test split detected. Creating stratified split.")
        print_kv("X key", x_key)
        print_kv("y key", y_key)
        print_kv("test_size", test_size)
        print_kv("random_state", random_state)

        X = data[x_key]
        y = np.ravel(data[y_key])

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        split_description = "stratified_random_split"

    describe_array("X_train", X_train)
    describe_array("X_test", X_test)

    print_kv("y_train shape", y_train.shape)
    print_kv("y_test shape", y_test.shape)

    return X_train, y_train, X_test, y_test, split_description


def normalize_labels(
    y_train_raw: np.ndarray,
    y_test_raw: np.ndarray,
    data: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, List[str], LabelEncoder]:
    """
    Converts labels to integer indices 0..K-1.
    """

    print_header("STEP 4 - NORMALIZING LABELS")

    y_all_raw = np.concatenate([np.ravel(y_train_raw), np.ravel(y_test_raw)])

    encoder = LabelEncoder()
    encoder.fit(y_all_raw)

    y_train = encoder.transform(y_train_raw)
    y_test = encoder.transform(y_test_raw)

    if "class_names" in data:
        class_names = decode_string_array(data["class_names"])
        if len(class_names) != len(encoder.classes_):
            print(
                "WARNING: class_names length does not match encoded classes. "
                "Using LabelEncoder classes instead."
            )
            class_names = [str(x) for x in encoder.classes_]
    else:
        class_names = [str(x) for x in encoder.classes_]

    print_kv("Original label classes", list(encoder.classes_))
    print_kv("Encoded class names", class_names)
    print_kv("Number of classes", len(class_names))

    describe_labels("y_train", y_train, class_names)
    describe_labels("y_test", y_test, class_names)

    return y_train.astype(int), y_test.astype(int), class_names, encoder


def infer_sfreq(data: Dict[str, Any], fallback: float) -> float:
    for key in ["sfreq", "sampling_frequency", "fs", "sample_rate"]:
        if key in data:
            value = float(np.ravel(data[key])[0])
            print_kv("Sampling frequency source", key)
            return value

    print_kv("Sampling frequency source", "fallback argument")
    return float(fallback)


def parse_float_list(value: str) -> List[float]:
    return [float(x.strip()) for x in value.split(",") if x.strip()]


def try_parse_float_from_string(value: str) -> Optional[float]:
    match = re.search(r"[-+]?\d*\.\d+|[-+]?\d+", str(value))

    if match is None:
        return None

    try:
        return float(match.group(0))
    except ValueError:
        return None


def infer_target_frequencies(
    args: argparse.Namespace,
    data: Dict[str, Any],
    class_names: List[str],
) -> List[float]:
    print_header("STEP 5 - INFERRING TARGET FREQUENCIES")

    n_classes = len(class_names)

    if args.target_freqs is not None:
        freqs = parse_float_list(args.target_freqs)
        print_kv("Target frequency source", "--target_freqs")
    else:
        freqs = []

        for key in [
            "target_frequencies",
            "target_freqs",
            "frequencies",
            "freqs",
            "stimulus_frequencies",
            "stim_freqs",
        ]:
            if key in data:
                candidate = np.ravel(data[key]).astype(float).tolist()

                if len(candidate) == n_classes:
                    freqs = candidate
                    print_kv("Target frequency source", key)
                    break

        if not freqs:
            parsed = []

            for name in class_names:
                value = try_parse_float_from_string(name)
                if value is not None:
                    parsed.append(value)

            if len(parsed) == n_classes and min(parsed) >= 5.0:
                freqs = parsed
                print_kv("Target frequency source", "class_names")
            else:
                freqs = DEFAULT_TARGET_FREQUENCIES[args.dataset]
                print_kv("Target frequency source", f"default {args.dataset}")

    if len(freqs) != n_classes:
        raise ValueError(
            f"Number of target frequencies ({len(freqs)}) does not match "
            f"number of classes ({n_classes}). Frequencies: {freqs}"
        )

    print("\nTarget frequencies:")
    for idx, freq in enumerate(freqs):
        print(f"class {idx:<3} | {class_names[idx]:<12} | {freq:.4f} Hz")

    return [float(f) for f in freqs]


# ----------------------------------------------------------------------
# SPECTRAL FEATURE EXTRACTION
# ----------------------------------------------------------------------

class SSVEPFrequencyFeatureExtractor:
    """
    Extracts log-power spectral features around target frequencies and harmonics.

    For each trial:
        FFT is computed along time.
        For each target frequency f and harmonic h:
            power is averaged around h*f within +/- window_hz.
        Features are kept per channel.

    Output:
        n_trials x (n_channels * n_targets * n_harmonics_valid)
    """

    def __init__(
        self,
        sfreq: float,
        target_frequencies: List[float],
        harmonics: int = 3,
        window_hz: float = 0.25,
    ):
        self.sfreq = float(sfreq)
        self.target_frequencies = [float(f) for f in target_frequencies]
        self.harmonics = int(harmonics)
        self.window_hz = float(window_hz)

    def fit(self, X: np.ndarray) -> "SSVEPFrequencyFeatureExtractor":
        if X.ndim != 3:
            raise ValueError(f"Expected X with 3 dimensions, got {X.shape}")

        self.n_channels_ = X.shape[1]
        self.n_samples_ = X.shape[2]
        self.freq_grid_ = np.fft.rfftfreq(self.n_samples_, d=1.0 / self.sfreq)
        self.nyquist_ = self.sfreq / 2.0

        self.feature_specs_ = []
        self.feature_names_ = []

        for target_idx, target_freq in enumerate(self.target_frequencies):
            for harmonic in range(1, self.harmonics + 1):
                harmonic_freq = target_freq * harmonic

                if harmonic_freq >= self.nyquist_:
                    continue

                freq_mask = np.abs(self.freq_grid_ - harmonic_freq) <= self.window_hz

                if not np.any(freq_mask):
                    nearest_idx = int(np.argmin(np.abs(self.freq_grid_ - harmonic_freq)))
                    freq_indices = np.array([nearest_idx])
                else:
                    freq_indices = np.where(freq_mask)[0]

                self.feature_specs_.append(
                    {
                        "target_idx": target_idx,
                        "target_freq": target_freq,
                        "harmonic": harmonic,
                        "harmonic_freq": harmonic_freq,
                        "freq_indices": freq_indices,
                    }
                )

                for ch in range(self.n_channels_):
                    self.feature_names_.append(
                        f"ch{ch:02d}_target{target_idx}_"
                        f"f{target_freq:.2f}_h{harmonic}_"
                        f"{harmonic_freq:.2f}Hz"
                    )

        if not self.feature_specs_:
            raise RuntimeError("No valid frequency features were created.")

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not hasattr(self, "feature_specs_"):
            raise RuntimeError("Feature extractor must be fitted before transform().")

        spectrum = np.fft.rfft(X, axis=-1)
        power = np.log1p(np.abs(spectrum) ** 2)

        features = []

        for spec in self.feature_specs_:
            freq_indices = spec["freq_indices"]
            band_power = power[:, :, freq_indices].mean(axis=-1)
            features.append(band_power)

        X_features = np.concatenate(features, axis=1)

        return X_features.astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.transform(X)

    def get_feature_names(self) -> List[str]:
        if not hasattr(self, "feature_names_"):
            raise RuntimeError("Feature extractor must be fitted first.")

        return list(self.feature_names_)

    def get_feature_summary(self) -> pd.DataFrame:
        rows = []

        for spec in self.feature_specs_:
            rows.append({
                "target_idx": spec["target_idx"],
                "target_freq": spec["target_freq"],
                "harmonic": spec["harmonic"],
                "harmonic_freq": spec["harmonic_freq"],
                "n_fft_bins": len(spec["freq_indices"]),
                "fft_bin_indices": ",".join(str(int(i)) for i in spec["freq_indices"]),
                "fft_bin_frequencies": ",".join(
                    f"{self.freq_grid_[int(i)]:.4f}" for i in spec["freq_indices"]
                ),
            })

        return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# MODELS
# ----------------------------------------------------------------------

def parse_classifiers(value: str) -> List[str]:
    value = value.strip().lower()

    valid = ["logistic_regression", "xgboost"]

    if value == "all":
        selected = valid
    else:
        selected = [x.strip() for x in value.split(",") if x.strip()]

    unknown = [x for x in selected if x not in valid]

    if unknown:
        raise ValueError(f"Unknown classifiers: {unknown}. Valid: {valid} or all.")

    if "xgboost" in selected and not XGBOOST_AVAILABLE:
        print(
            "WARNING: XGBoost is not installed. "
            "Skipping xgboost. Install with: pip install xgboost"
        )
        selected = [x for x in selected if x != "xgboost"]

    if not selected:
        raise ValueError("No classifiers selected.")

    return selected


def build_model(classifier_name: str, n_classes: int, random_state: int):
    if classifier_name == "logistic_regression":
        model = LogisticRegression(
            C=1.0,
            solver="lbfgs",
            max_iter=2000,
            random_state=random_state,
        )

        params = {
            "C": 1.0,
            "solver": "lbfgs",
            "max_iter": 2000,
            "random_state": random_state,
        }

        return model, params

    if classifier_name == "xgboost":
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
            "device": "cuda",
            "random_state": random_state,
            "n_jobs": -1,
            "verbosity": 1,
        }

        model = XGBClassifier(**params)

        return model, params

    raise ValueError(f"Unknown classifier: {classifier_name}")


# ----------------------------------------------------------------------
# METRICS AND SAVING
# ----------------------------------------------------------------------

def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
) -> Dict[str, Any]:
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        ),
    }

    if y_proba is not None:
        try:
            metrics["roc_auc_ovr_macro"] = roc_auc_score(
                y_true,
                y_proba,
                multi_class="ovr",
                average="macro",
            )
        except ValueError:
            metrics["roc_auc_ovr_macro"] = None

    return metrics


def save_confusion_matrices(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    output_dir: Path,
    title: str,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = confusion_matrix(y_true, y_pred, normalize="true")

    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(
        output_dir / "confusion_matrix.csv"
    )

    pd.DataFrame(cm_norm, index=class_names, columns=class_names).to_csv(
        output_dir / "confusion_matrix_normalized.csv"
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(cm, display_labels=class_names)
    disp.plot(ax=ax, values_format="d", colorbar=True)
    ax.set_title(title)
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay(cm_norm, display_labels=class_names)
    disp.plot(ax=ax, values_format=".2f", colorbar=True)
    ax.set_title(title + " - normalized")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix_normalized.png", dpi=300)
    plt.close(fig)


def save_model_comparison_plot(df: pd.DataFrame, output_path: Path) -> None:
    metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "cohen_kappa",
        "roc_auc_ovr_macro",
    ]

    available = [m for m in metrics if m in df.columns]

    if not available:
        return

    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(available))
    width = 0.8 / max(len(df), 1)

    for idx, row in df.iterrows():
        values = [row[m] if pd.notna(row[m]) else 0.0 for m in available]

        ax.bar(
            x + idx * width - (len(df) - 1) * width / 2,
            values,
            width,
            label=row["classifier"],
        )

    ax.set_xticks(x)
    ax.set_xticklabels(available, rotation=30, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("SSVEP Spectral ML Baseline Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray],
    class_names: List[str],
    target_frequencies: List[float],
    output_path: Path,
) -> None:
    df = pd.DataFrame({
        "y_true": y_true,
        "y_pred": y_pred,
        "true_class": [class_names[int(i)] for i in y_true],
        "pred_class": [class_names[int(i)] for i in y_pred],
        "true_frequency": [target_frequencies[int(i)] for i in y_true],
        "pred_frequency": [target_frequencies[int(i)] for i in y_pred],
        "correct": y_true == y_pred,
    })

    if y_proba is not None:
        df["confidence"] = np.max(y_proba, axis=1)

        for idx, class_name in enumerate(class_names):
            df[f"proba_{class_name}"] = y_proba[:, idx]

    df.to_csv(output_path, index=False)


def print_results(display_name: str, metrics: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print(f"RESULTS - {display_name}")
    print("=" * 80)

    print(f"Accuracy:           {metrics['accuracy']:.4f}")
    print(f"Balanced Accuracy:  {metrics['balanced_accuracy']:.4f}")
    print(f"Macro F1-score:     {metrics['macro_f1']:.4f}")
    print(f"Cohen's Kappa:      {metrics['cohen_kappa']:.4f}")

    if metrics.get("roc_auc_ovr_macro") is not None:
        print(f"ROC-AUC macro OvR:  {metrics['roc_auc_ovr_macro']:.4f}")

    print("\nConfusion matrix:")
    print(np.array(metrics["confusion_matrix"]))


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main() -> None:
    script_start = time.time()
    args = parse_args()

    print_header("19d-SSVEP MACHINE LEARNING SPECTRAL BASELINE")
    print("This script trains classical ML classifiers on SSVEP spectral features.")
    print("Input representation: EEG trial -> FFT log-power around target frequencies and harmonics.")
    print("This is a non-deep-learning baseline before EEGNet and SSVEPformer.")

    classifiers = parse_classifiers(args.classifiers)

    output_root = Path(args.output_dir) / args.dataset
    ensure_dir(output_root)

    print_header("STEP 0 - RUN CONFIGURATION")
    print_kv("Dataset", args.dataset)
    print_kv("Output root", output_root.resolve())
    print_kv("Classifiers", classifiers)
    print_kv("XGBoost available", XGBOOST_AVAILABLE)
    print_kv("Harmonics", args.harmonics)
    print_kv("Frequency window Hz", args.window_hz)
    print_kv("Random state", args.random_state)

    # --------------------------------------------------------------
    # 1. Select and load data
    # --------------------------------------------------------------
    data_path = select_data_file(args)
    data = load_npz_as_dict(data_path)

    # --------------------------------------------------------------
    # 2. Extract train/test arrays
    # --------------------------------------------------------------
    X_train, y_train_raw, X_test, y_test_raw, split_description = extract_train_test_arrays(
        data=data,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError(
            "Expected SSVEP arrays with shape (n_trials, n_channels, n_samples). "
            f"Got {X_train.shape} and {X_test.shape}."
        )

    # --------------------------------------------------------------
    # 3. Labels and frequencies
    # --------------------------------------------------------------
    y_train, y_test, class_names, label_encoder = normalize_labels(
        y_train_raw=y_train_raw,
        y_test_raw=y_test_raw,
        data=data,
    )

    sfreq = infer_sfreq(data, args.sfreq)
    print_kv("Sampling frequency", sfreq)

    target_frequencies = infer_target_frequencies(
        args=args,
        data=data,
        class_names=class_names,
    )

    # --------------------------------------------------------------
    # 4. Feature extraction
    # --------------------------------------------------------------
    print_header("STEP 6 - EXTRACTING SSVEP SPECTRAL FEATURES")

    extractor = SSVEPFrequencyFeatureExtractor(
        sfreq=sfreq,
        target_frequencies=target_frequencies,
        harmonics=args.harmonics,
        window_hz=args.window_hz,
    )

    feature_start = time.time()

    print("Fitting spectral feature extractor on X_train...")
    X_train_features = extractor.fit_transform(X_train)

    print("Transforming X_test with the same spectral feature extractor...")
    X_test_features = extractor.transform(X_test)

    print(f"Feature extraction completed in {elapsed(feature_start)}.")

    describe_array("X_train_features", X_train_features)
    describe_array("X_test_features", X_test_features)

    feature_names = extractor.get_feature_names()

    print_subheader("Feature extraction details")
    print_kv("n_channels", X_train.shape[1])
    print_kv("n_samples", X_train.shape[2])
    print_kv("n_target_frequencies", len(target_frequencies))
    print_kv("n_harmonics requested", args.harmonics)
    print_kv("n_feature_specs", len(extractor.feature_specs_))
    print_kv("n_total_features", len(feature_names))

    extractor.get_feature_summary().to_csv(
        output_root / "spectral_feature_summary.csv",
        index=False,
    )

    pd.DataFrame({"feature_name": feature_names}).to_csv(
        output_root / "spectral_feature_names.csv",
        index=False,
    )

    # --------------------------------------------------------------
    # 5. Standardization for ML classifiers
    # --------------------------------------------------------------
    print_header("STEP 7 - STANDARDIZING SPECTRAL FEATURES")

    scaler = StandardScaler()

    print("Fitting StandardScaler on training spectral features only...")
    X_train_scaled = scaler.fit_transform(X_train_features)

    print("Applying the same scaler to test spectral features...")
    X_test_scaled = scaler.transform(X_test_features)

    describe_array("X_train_scaled", X_train_scaled)
    describe_array("X_test_scaled", X_test_scaled)

    # --------------------------------------------------------------
    # 6. Train and evaluate models
    # --------------------------------------------------------------
    n_classes = len(class_names)
    comparison_rows = []

    for classifier_name in classifiers:
        display_name = f"SSVEP Spectral Features + {classifier_name}"

        model_dir = output_root / classifier_name
        ensure_dir(model_dir)

        model, model_params = build_model(
            classifier_name=classifier_name,
            n_classes=n_classes,
            random_state=args.random_state,
        )

        print_header(f"STEP 8 - TRAINING MODEL: {display_name}")
        print_kv("classifier", classifier_name)
        print_kv("train feature shape", X_train_scaled.shape)
        print_kv("test feature shape", X_test_scaled.shape)
        print("Model parameters:")
        print(json.dumps(model_params, indent=4))

        train_start = time.time()
        model.fit(X_train_scaled, y_train)
        print(f"Training completed in {elapsed(train_start)}.")

        print_header(f"STEP 9 - EVALUATING MODEL: {display_name}")

        eval_start = time.time()

        print("Generating hard predictions with model.predict(...)")
        y_pred = model.predict(X_test_scaled).astype(int)

        if hasattr(model, "predict_proba"):
            print("Generating class probabilities with model.predict_proba(...)")
            y_proba = model.predict_proba(X_test_scaled)
        else:
            y_proba = None

        print_kv("y_pred shape", y_pred.shape)
        if y_proba is not None:
            print_kv("y_proba shape", y_proba.shape)

        metrics = compute_metrics(
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            class_names=class_names,
        )

        print(f"Evaluation completed in {elapsed(eval_start)}.")
        print_results(display_name, metrics)

        print_header(f"STEP 10 - SAVING RESULTS FOR {classifier_name}")
        print_kv("Model output directory", model_dir.resolve())

        metrics_row = {
            "dataset": args.dataset,
            "split": split_description,
            "classifier": classifier_name,
            "display_name": display_name,
            "accuracy": metrics["accuracy"],
            "balanced_accuracy": metrics["balanced_accuracy"],
            "macro_f1": metrics["macro_f1"],
            "cohen_kappa": metrics["cohen_kappa"],
            "roc_auc_ovr_macro": metrics.get("roc_auc_ovr_macro"),
            "n_classes": n_classes,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
            "n_features": int(X_train_scaled.shape[1]),
        }

        pd.DataFrame([metrics_row]).to_csv(model_dir / "metrics.csv", index=False)
        save_json(metrics, model_dir / "metrics.json")

        report_text = classification_report(
            y_test,
            y_pred,
            target_names=class_names,
            zero_division=0,
        )

        (model_dir / "classification_report.txt").write_text(
            report_text,
            encoding="utf-8",
        )

        report_df = pd.DataFrame(metrics["classification_report"]).transpose()
        report_df.to_csv(model_dir / "classification_report.csv")

        save_confusion_matrices(
            y_true=y_test,
            y_pred=y_pred,
            class_names=class_names,
            output_dir=model_dir,
            title=f"Confusion Matrix - {display_name}",
        )

        save_predictions(
            y_true=y_test,
            y_pred=y_pred,
            y_proba=y_proba,
            class_names=class_names,
            target_frequencies=target_frequencies,
            output_path=model_dir / "predictions.csv",
        )

        run_config = {
            "dataset": args.dataset,
            "data_path": str(data_path),
            "split_description": split_description,
            "classifier": classifier_name,
            "model_params": model_params,
            "sfreq": sfreq,
            "target_frequencies": target_frequencies,
            "harmonics": args.harmonics,
            "window_hz": args.window_hz,
            "n_features": int(X_train_scaled.shape[1]),
            "class_names": class_names,
            "label_encoder_classes": [str(x) for x in label_encoder.classes_],
            "representation": (
                "FFT log-power features around target frequencies and harmonics, "
                "standardized using training-set statistics only."
            ),
        }

        save_json(run_config, model_dir / "config.json")

        print("Saved:")
        print(f"  - {model_dir / 'metrics.csv'}")
        print(f"  - {model_dir / 'metrics.json'}")
        print(f"  - {model_dir / 'classification_report.txt'}")
        print(f"  - {model_dir / 'classification_report.csv'}")
        print(f"  - {model_dir / 'confusion_matrix.csv'}")
        print(f"  - {model_dir / 'confusion_matrix.png'}")
        print(f"  - {model_dir / 'confusion_matrix_normalized.csv'}")
        print(f"  - {model_dir / 'confusion_matrix_normalized.png'}")
        print(f"  - {model_dir / 'predictions.csv'}")
        print(f"  - {model_dir / 'config.json'}")

        comparison_rows.append(metrics_row)

    # --------------------------------------------------------------
    # 7. Global comparison
    # --------------------------------------------------------------
    print_header("STEP 11 - SAVING GLOBAL COMPARISON")

    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(output_root / "model_comparison.csv", index=False)

    save_json(
        {"model_comparison": comparison_rows},
        output_root / "model_comparison.json",
    )

    save_model_comparison_plot(
        comparison_df,
        output_root / "model_comparison.png",
    )

    global_config = {
        "dataset": args.dataset,
        "data_path": str(data_path),
        "output_root": str(output_root),
        "split_description": split_description,
        "classifiers": classifiers,
        "sfreq": sfreq,
        "target_frequencies": target_frequencies,
        "harmonics": args.harmonics,
        "window_hz": args.window_hz,
        "feature_type": "target-frequency and harmonic FFT log-power",
        "standardization": "StandardScaler fitted on training spectral features only.",
    }

    save_json(global_config, output_root / "config.json")

    print("Global comparison table:")
    print(comparison_df)

    print_header("DONE")
    print(f"All results saved in: {output_root.resolve()}")
    print(f"Total runtime: {elapsed(script_start)}")


if __name__ == "__main__":
    main()