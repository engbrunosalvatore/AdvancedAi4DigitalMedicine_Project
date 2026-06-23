"""
11-explainability_analysis.py

Step 11 - Unified explainability analysis for the EEG/BCI classical models.

This script reads saved artifacts and does not tune or retrain models.

It produces:

1) FBCSP native explainability
   - selected CSP feature ranking
   - frequency-band importance
   - mu/beta summary
   - optional saved CSP pattern summaries, if pattern arrays exist

2) Riemannian TS-LR native explainability
   - Logistic Regression coefficients in tangent space
   - tangent feature ranking
   - channel-pair importance
   - channel importance
   - 22 x 22 channel-pair importance matrix

3) Optional SHAP for TS-LR
   - colorful SHAP summary / beeswarm plots per class
   - SHAP bar plots per class
   - global SHAP feature importance
   - local SHAP examples

4) Optional LIME for TS-LR
   - local explanations for representative examples

Important:
- SHAP/LIME are applied to final tangent-space features, never to raw EEG samples.
- The saved TS-LR model is not retrained.
- Background samples for SHAP/LIME come from training data only.
- Test data are used only for explaining already evaluated predictions.

Run native-only:
    python 11-explainability_analysis.py

Run with LIME:
    python 11-explainability_analysis.py --enable_lime

Run with SHAP and LIME:
    python 11-explainability_analysis.py --enable_shap --enable_lime

Outputs:
    results/explainability/
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
DEFAULT_COMMAND_NAMES = ["LEFT", "RIGHT", "STOP", "CONFIRM"]


# =============================================================================
# Generic utilities
# =============================================================================


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def read_json_if_exists(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def decode_strings(values: np.ndarray) -> List[str]:
    out: List[str] = []
    for value in np.ravel(values):
        out.append(value.decode("utf-8") if isinstance(value, bytes) else str(value))
    return out


def load_metadata(data_path: Path, config_path: Path) -> Dict[str, Any]:
    if not data_path.exists():
        raise FileNotFoundError(f"Missing processed data file: {data_path}")

    data = np.load(data_path, allow_pickle=True)
    config = read_json_if_exists(config_path)

    if "channel_names" in data.files:
        channel_names = decode_strings(data["channel_names"])
    else:
        channel_names = [f"ch_{i}" for i in range(int(data["X_train"].shape[1]))]

    class_names = config.get("class_names", DEFAULT_CLASS_NAMES)
    command_names = config.get("command_names", DEFAULT_COMMAND_NAMES)

    if "class_names" in data.files and not config.get("class_names"):
        class_names = decode_strings(data["class_names"])
    if "command_names" in data.files and not config.get("command_names"):
        command_names = decode_strings(data["command_names"])

    return {
        "channel_names": channel_names,
        "class_names": class_names,
        "command_names": command_names,
    }


def load_arrays(data_path: Path) -> Dict[str, np.ndarray]:
    if not data_path.exists():
        raise FileNotFoundError(f"Missing processed data file: {data_path}")
    data = np.load(data_path, allow_pickle=True)
    required = ["X_train", "y_train", "X_test", "y_test"]
    missing = [key for key in required if key not in data.files]
    if missing:
        raise KeyError(f"Missing arrays in {data_path}: {missing}")
    return {
        "X_train": np.asarray(data["X_train"], dtype=np.float64),
        "y_train": np.asarray(data["y_train"], dtype=int).ravel(),
        "X_test": np.asarray(data["X_test"], dtype=np.float64),
        "y_test": np.asarray(data["y_test"], dtype=int).ravel(),
    }


def save_bar(
    frame: pd.DataFrame,
    label_col: str,
    value_col: str,
    output_path: Path,
    title: str,
    ylabel: str,
    top_n: Optional[int] = None,
    horizontal: bool = False,
) -> None:
    plot_data = frame.copy()
    if top_n is not None:
        plot_data = plot_data.head(top_n)

    fig, ax = plt.subplots(figsize=(10, 6))
    labels = plot_data[label_col].astype(str).to_numpy()
    values = plot_data[value_col].to_numpy()

    if horizontal:
        ax.barh(labels[::-1], values[::-1])
        ax.set_xlabel(ylabel)
    else:
        ax.bar(labels, values)
        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=45)

    ax.set_title(title)
    ax.grid(axis="x" if horizontal else "y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_matrix(matrix: pd.DataFrame, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(matrix.to_numpy())
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_xticklabels(matrix.columns, rotation=90, fontsize=8)
    ax.set_yticklabels(matrix.index, fontsize=8)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def subsample_indices(n: int, max_n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if n <= max_n:
        return np.arange(n)
    return np.sort(rng.choice(n, size=max_n, replace=False))


def print_table(title: str, frame: pd.DataFrame, max_rows: int = 20) -> None:
    print(f"\n{title}")
    print("-" * min(72, max(20, len(title))))
    if frame.empty:
        print("(empty)")
    else:
        print(frame.head(max_rows).to_string(index=False))


# =============================================================================
# FBCSP native explainability
# =============================================================================


def band_family(low_hz: int, high_hz: int) -> str:
    if high_hz <= 13:
        return "mu"
    if low_hz >= 13:
        return "beta"
    return "mu_beta_transition"


def parse_fbcsp_feature_name(name: str) -> Dict[str, Any]:
    match = re.fullmatch(r"band_(\d+)_(\d+)_csp_(\d+)", str(name))
    if not match:
        raise ValueError(f"Unexpected FBCSP feature name: {name}")
    low, high, comp = map(int, match.groups())
    return {
        "band_low_hz": low,
        "band_high_hz": high,
        "band": f"{low}-{high} Hz",
        "band_family": band_family(low, high),
        "csp_component": comp,
    }


def load_fbcsp_feature_scores(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing FBCSP feature score file: {path}")

    df = pd.read_csv(path)
    required = {"feature_name", "mutual_information_score", "selected"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Missing columns in {path}: {sorted(missing)}")

    parsed = pd.DataFrame([parse_fbcsp_feature_name(x) for x in df["feature_name"]])
    df = pd.concat([df, parsed], axis=1)
    df["selected"] = df["selected"].astype(bool)
    df = df.sort_values(
        ["selected", "mutual_information_score"], ascending=[False, False]
    ).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df


def summarize_fbcsp_bands(features: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    groups = features.groupby(["band", "band_low_hz", "band_high_hz", "band_family"])
    for (band, low, high, family), group in groups:
        selected = group[group["selected"]]
        rows.append(
            {
                "band": band,
                "band_low_hz": low,
                "band_high_hz": high,
                "band_family": family,
                "n_features": len(group),
                "n_selected": int(selected.shape[0]),
                "selected_fraction": float(selected.shape[0] / len(group)),
                "mean_mi_all": float(group["mutual_information_score"].mean()),
                "max_mi_all": float(group["mutual_information_score"].max()),
                "selected_total_mi": float(selected["mutual_information_score"].sum()),
                "selected_mean_mi": float(selected["mutual_information_score"].mean()) if not selected.empty else 0.0,
                "selected_max_mi": float(selected["mutual_information_score"].max()) if not selected.empty else 0.0,
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(
        ["n_selected", "selected_total_mi", "max_mi_all"],
        ascending=False,
    ).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def summarize_fbcsp_families(features: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for family, group in features.groupby("band_family"):
        selected = group[group["selected"]]
        rows.append(
            {
                "band_family": family,
                "n_features": len(group),
                "n_selected": int(selected.shape[0]),
                "selected_fraction": float(selected.shape[0] / len(group)),
                "selected_total_mi": float(selected["mutual_information_score"].sum()),
                "selected_mean_mi": float(selected["mutual_information_score"].mean()) if not selected.empty else 0.0,
                "mean_mi_all": float(group["mutual_information_score"].mean()),
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(["n_selected", "selected_total_mi"], ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    return out


def find_csp_array(pattern_dir: Path, kind: str, low: int, high: int) -> Optional[Path]:
    candidates = [
        pattern_dir / f"{kind}_band_{low}_{high}.npy",
        pattern_dir / f"{kind}_{low}_{high}.npy",
        pattern_dir / f"band_{low}_{high}_{kind}.npy",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def summarize_csp_patterns(
    selected_features: pd.DataFrame,
    pattern_dir: Path,
    channel_names: List[str],
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    warnings_out: List[str] = []
    pattern_rows: List[Dict[str, Any]] = []
    channel_rows: List[Dict[str, Any]] = []

    if not pattern_dir.exists():
        warnings_out.append(
            f"CSP pattern directory not found: {pattern_dir}. "
            "Spatial CSP pattern summaries skipped."
        )
        return pd.DataFrame(), pd.DataFrame(), warnings_out

    for _, feature in selected_features.iterrows():
        low = int(feature["band_low_hz"])
        high = int(feature["band_high_hz"])
        comp = int(feature["csp_component"])
        path = find_csp_array(pattern_dir, "patterns", low, high)

        if path is None:
            warnings_out.append(f"Missing CSP patterns for band {low}-{high} Hz.")
            continue

        arr = np.load(path)
        if arr.ndim != 2 or comp >= arr.shape[0] or arr.shape[1] != len(channel_names):
            warnings_out.append(f"Cannot use {path}; shape {arr.shape}, component {comp}.")
            continue

        vector = np.asarray(arr[comp], dtype=float)
        abs_vector = np.abs(vector)
        total_abs = float(abs_vector.sum())
        top_idx = int(np.argmax(abs_vector))

        pattern_rows.append(
            {
                "feature_name": feature["feature_name"],
                "band": feature["band"],
                "band_family": feature["band_family"],
                "csp_component": comp,
                "mutual_information_score": float(feature["mutual_information_score"]),
                "pattern_file": str(path),
                "pattern_l1_norm": total_abs,
                "pattern_l2_norm": float(np.linalg.norm(vector)),
                "top_channel": channel_names[top_idx],
                "top_channel_abs_weight": float(abs_vector[top_idx]),
            }
        )

        for channel, signed_weight, abs_weight in zip(channel_names, vector, abs_vector):
            channel_rows.append(
                {
                    "feature_name": feature["feature_name"],
                    "band": feature["band"],
                    "band_family": feature["band_family"],
                    "csp_component": comp,
                    "channel": channel,
                    "pattern_weight": float(signed_weight),
                    "abs_pattern_weight": float(abs_weight),
                    "normalized_abs_pattern_weight": float(abs_weight / total_abs) if total_abs > 0 else 0.0,
                    "mi_weighted_abs_pattern": float(abs_weight * feature["mutual_information_score"]),
                }
            )

    return pd.DataFrame(pattern_rows), pd.DataFrame(channel_rows), warnings_out


def save_fbcsp_outputs(
    output_dir: Path,
    feature_scores_path: Path,
    pattern_dir: Path,
    channel_names: List[str],
    top_n: int,
) -> Dict[str, Any]:
    ensure_dir(output_dir)

    fbcsp_features = load_fbcsp_feature_scores(feature_scores_path)
    fbcsp_selected = fbcsp_features[fbcsp_features["selected"]].copy()
    fbcsp_bands = summarize_fbcsp_bands(fbcsp_features)
    fbcsp_families = summarize_fbcsp_families(fbcsp_features)

    fbcsp_features.to_csv(output_dir / "fbcsp_all_features_ranked.csv", index=False)
    fbcsp_selected.to_csv(output_dir / "fbcsp_selected_features.csv", index=False)
    fbcsp_bands.to_csv(output_dir / "fbcsp_band_importance.csv", index=False)
    fbcsp_families.to_csv(output_dir / "fbcsp_band_family_importance.csv", index=False)

    save_bar(
        fbcsp_bands.sort_values("band_low_hz"),
        "band",
        "selected_total_mi",
        output_dir / "fbcsp_band_selected_mi.png",
        "FBCSP selected MI by band",
        "Selected MI sum",
    )
    save_bar(
        fbcsp_bands.sort_values("band_low_hz"),
        "band",
        "n_selected",
        output_dir / "fbcsp_band_selected_count.png",
        "FBCSP selected feature count by band",
        "Selected feature count",
    )

    csp_patterns, csp_channel_long, csp_warnings = summarize_csp_patterns(
        fbcsp_selected,
        pattern_dir,
        channel_names,
    )

    if not csp_patterns.empty:
        csp_patterns.to_csv(output_dir / "fbcsp_csp_pattern_summary.csv", index=False)

    if not csp_channel_long.empty:
        csp_channel_long.to_csv(output_dir / "fbcsp_csp_pattern_channel_importance_long.csv", index=False)
        csp_channel_summary = (
            csp_channel_long.groupby("channel", as_index=False)
            .agg(
                abs_pattern_weight=("abs_pattern_weight", "sum"),
                normalized_abs_pattern_weight=("normalized_abs_pattern_weight", "sum"),
                mi_weighted_abs_pattern=("mi_weighted_abs_pattern", "sum"),
            )
            .sort_values("mi_weighted_abs_pattern", ascending=False)
            .reset_index(drop=True)
        )
        csp_channel_summary.insert(0, "rank", np.arange(1, len(csp_channel_summary) + 1))
        csp_channel_summary.to_csv(output_dir / "fbcsp_csp_pattern_channel_importance.csv", index=False)
        save_bar(
            csp_channel_summary,
            "channel",
            "mi_weighted_abs_pattern",
            output_dir / "fbcsp_csp_pattern_channel_importance.png",
            "FBCSP channel importance from saved CSP patterns",
            "MI-weighted abs pattern",
        )
    else:
        csp_channel_summary = pd.DataFrame()

    return {
        "features": fbcsp_features,
        "selected": fbcsp_selected,
        "bands": fbcsp_bands,
        "families": fbcsp_families,
        "csp_patterns": csp_patterns,
        "csp_channel_summary": csp_channel_summary,
        "warnings": csp_warnings,
    }


# =============================================================================
# TS-LR native explainability
# =============================================================================


def tangent_feature_mapping(channel_names: List[str]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    k = 0
    for i, ch_i in enumerate(channel_names):
        for j in range(i, len(channel_names)):
            ch_j = channel_names[j]
            rows.append(
                {
                    "feature_index": k,
                    "feature_name": f"{ch_i}-{ch_j}",
                    "channel_i": ch_i,
                    "channel_j": ch_j,
                    "channel_i_index": i,
                    "channel_j_index": j,
                    "is_diagonal": i == j,
                }
            )
            k += 1
    return pd.DataFrame(rows)


def get_classifier(model: Any) -> Any:
    if hasattr(model, "named_steps") and "classifier" in model.named_steps:
        return model.named_steps["classifier"]
    if hasattr(model, "steps"):
        return model.steps[-1][1]
    raise TypeError("Model is not a scikit-learn-like pipeline with a classifier.")


def transform_ts_lr_features(model: Any, X: np.ndarray) -> np.ndarray:
    if not hasattr(model, "named_steps"):
        raise TypeError("TS-LR model must be a pipeline with named_steps.")
    if "covariances" not in model.named_steps or "tangent_space" not in model.named_steps:
        raise TypeError("TS-LR pipeline must contain covariances and tangent_space steps.")
    covs = model.named_steps["covariances"].transform(X)
    feats = model.named_steps["tangent_space"].transform(covs)
    return np.asarray(feats, dtype=float)


def ts_lr_native(model: Any, channel_names: List[str], command_names: List[str]) -> Dict[str, pd.DataFrame]:
    clf = get_classifier(model)
    if not hasattr(clf, "coef_"):
        raise TypeError("TS-LR final classifier has no coef_ attribute.")

    coef = np.asarray(clf.coef_, dtype=float)
    intercept = np.asarray(getattr(clf, "intercept_", np.zeros(coef.shape[0])), dtype=float)
    mapping = tangent_feature_mapping(channel_names)

    if coef.shape[1] != len(mapping):
        raise ValueError(
            f"Coefficient dimension {coef.shape[1]} does not match upper-triangle mapping {len(mapping)}."
        )

    coef_frames: List[pd.DataFrame] = []
    for class_index in range(coef.shape[0]):
        tmp = mapping.copy()
        tmp.insert(0, "class_index", class_index)
        tmp.insert(1, "command", command_names[class_index] if class_index < len(command_names) else str(class_index))
        tmp["coefficient"] = coef[class_index]
        tmp["abs_coefficient"] = np.abs(coef[class_index])
        tmp["intercept"] = intercept[class_index] if class_index < len(intercept) else np.nan
        coef_frames.append(tmp)

    coefficients = pd.concat(coef_frames, ignore_index=True)

    importance = mapping.copy()
    importance["mean_abs_coefficient"] = np.mean(np.abs(coef), axis=0)
    importance["max_abs_coefficient"] = np.max(np.abs(coef), axis=0)
    importance["l2_coefficient"] = np.linalg.norm(coef, axis=0)
    importance["mean_signed_coefficient"] = np.mean(coef, axis=0)
    importance = importance.sort_values("mean_abs_coefficient", ascending=False).reset_index(drop=True)
    importance.insert(0, "rank", np.arange(1, len(importance) + 1))

    channel_rows: List[Dict[str, Any]] = []
    for channel in channel_names:
        related = importance[(importance["channel_i"] == channel) | (importance["channel_j"] == channel)]
        diagonal = importance[(importance["channel_i"] == channel) & (importance["channel_j"] == channel)]
        channel_rows.append(
            {
                "channel": channel,
                "n_related_tangent_features": int(len(related)),
                "diagonal_importance": float(diagonal["mean_abs_coefficient"].sum()),
                "sum_pair_importance": float(related["mean_abs_coefficient"].sum()),
                "mean_pair_importance": float(related["mean_abs_coefficient"].mean()),
                "max_pair_importance": float(related["mean_abs_coefficient"].max()),
            }
        )

    channel_importance = pd.DataFrame(channel_rows)
    total = float(channel_importance["sum_pair_importance"].sum())
    channel_importance["normalized_sum_pair_importance"] = (
        channel_importance["sum_pair_importance"] / total if total > 0 else 0.0
    )
    channel_importance = channel_importance.sort_values("sum_pair_importance", ascending=False).reset_index(drop=True)
    channel_importance.insert(0, "rank", np.arange(1, len(channel_importance) + 1))

    matrix = pd.DataFrame(
        np.zeros((len(channel_names), len(channel_names))),
        index=channel_names,
        columns=channel_names,
    )
    for _, row in importance.iterrows():
        value = float(row["mean_abs_coefficient"])
        matrix.loc[row["channel_i"], row["channel_j"]] = value
        matrix.loc[row["channel_j"], row["channel_i"]] = value

    return {
        "coefficients": coefficients,
        "feature_importance": importance,
        "channel_importance": channel_importance,
        "importance_matrix": matrix,
    }


def save_ts_lr_native_outputs(
    output_dir: Path,
    ts_lr_model_path: Path,
    channel_names: List[str],
    command_names: List[str],
    top_n: int,
) -> Dict[str, Any]:
    ensure_dir(output_dir)

    if not ts_lr_model_path.exists():
        raise FileNotFoundError(f"Missing TS-LR model: {ts_lr_model_path}")

    model = joblib.load(ts_lr_model_path)
    outputs = ts_lr_native(model, channel_names, command_names)

    outputs["coefficients"].to_csv(output_dir / "ts_lr_coefficients.csv", index=False)
    outputs["feature_importance"].to_csv(output_dir / "ts_lr_feature_importance.csv", index=False)
    outputs["feature_importance"].to_csv(output_dir / "ts_lr_channel_pair_importance.csv", index=False)
    outputs["channel_importance"].to_csv(output_dir / "ts_lr_channel_importance.csv", index=False)
    outputs["importance_matrix"].to_csv(output_dir / "ts_lr_channel_pair_importance_matrix.csv")

    save_bar(
        outputs["feature_importance"],
        "feature_name",
        "mean_abs_coefficient",
        output_dir / "ts_lr_top_tangent_features.png",
        f"Top {top_n} TS-LR tangent features",
        "Mean abs coefficient",
        top_n=top_n,
        horizontal=True,
    )
    save_bar(
        outputs["channel_importance"],
        "channel",
        "sum_pair_importance",
        output_dir / "ts_lr_channel_importance.png",
        "TS-LR channel importance",
        "Sum pair importance",
    )
    save_matrix(
        outputs["importance_matrix"],
        output_dir / "ts_lr_channel_pair_importance_matrix.png",
        "TS-LR channel-pair importance",
    )

    outputs["model"] = model
    return outputs


# =============================================================================
# SHAP for TS-LR
# =============================================================================


def choose_examples(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> List[Tuple[str, Optional[int]]]:
    confidence = np.max(y_proba, axis=1)
    correct = np.where(y_true == y_pred)[0]
    errors = np.where(y_true != y_pred)[0]

    examples: List[Tuple[str, Optional[int]]] = []

    examples.append(
        (
            "correct_high_confidence",
            int(correct[np.argmax(confidence[correct])]) if len(correct) else None,
        )
    )
    examples.append(
        (
            "correct_low_confidence",
            int(correct[np.argmin(confidence[correct])]) if len(correct) else None,
        )
    )
    examples.append(
        (
            "error_high_confidence",
            int(errors[np.argmax(confidence[errors])]) if len(errors) else None,
        )
    )
    return examples


def normalize_shap_values(values: Any, n_classes: int) -> np.ndarray:
    """
    Returns [n_classes, n_samples, n_features].

    Handles common SHAP formats:
    - list[class] -> [n_samples, n_features]
    - Explanation.values [n_samples, n_features, n_classes]
    - ndarray [n_classes, n_samples, n_features]
    """
    if isinstance(values, list):
        return np.asarray(values, dtype=float)

    if hasattr(values, "values"):
        values = values.values

    arr = np.asarray(values, dtype=float)

    if arr.ndim == 2:
        return arr[np.newaxis, :, :]

    if arr.ndim == 3:
        if arr.shape[0] == n_classes:
            return arr
        if arr.shape[-1] == n_classes:
            return np.moveaxis(arr, -1, 0)

    raise ValueError(f"Unsupported SHAP shape: {arr.shape}")


def run_shap_ts_lr(
    classifier: Any,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    y_explain: np.ndarray,
    feature_names: List[str],
    command_names: List[str],
    output_dir: Path,
    top_n: int,
) -> Tuple[List[str], Dict[str, pd.DataFrame]]:
    ensure_dir(output_dir)

    if not module_available("shap"):
        return ["SHAP not installed; skipped."], {}

    try:
        import shap  # type: ignore

        explainer = shap.LinearExplainer(classifier, X_background)
        raw_values = explainer(X_explain)
        shap_values = normalize_shap_values(raw_values, len(command_names))
    except Exception as exc:
        return [f"SHAP failed: {exc}"], {}

    by_class_rows: List[Dict[str, Any]] = []
    generated_plots: List[str] = []

    for class_index in range(shap_values.shape[0]):
        command = command_names[class_index] if class_index < len(command_names) else str(class_index)
        class_values = shap_values[class_index]
        mean_abs = np.mean(np.abs(class_values), axis=0)
        mean_signed = np.mean(class_values, axis=0)
        order = np.argsort(mean_abs)[::-1]

        for rank, feature_index in enumerate(order, start=1):
            by_class_rows.append(
                {
                    "class_index": class_index,
                    "command": command,
                    "rank": rank,
                    "feature_index": int(feature_index),
                    "feature_name": feature_names[int(feature_index)],
                    "mean_abs_shap": float(mean_abs[feature_index]),
                    "mean_signed_shap": float(mean_signed[feature_index]),
                }
            )

        # Colorful SHAP summary / beeswarm plot.
        plt.figure()
        shap.summary_plot(
            class_values,
            X_explain,
            feature_names=feature_names,
            max_display=top_n,
            show=False,
        )
        plt.tight_layout()
        beeswarm_path = output_dir / f"shap_beeswarm_{command}.png"
        plt.savefig(beeswarm_path, dpi=300, bbox_inches="tight")
        plt.close()
        generated_plots.append(str(beeswarm_path))

        # Class-wise SHAP bar plot.
        plt.figure()
        shap.summary_plot(
            class_values,
            X_explain,
            feature_names=feature_names,
            plot_type="bar",
            max_display=top_n,
            show=False,
        )
        plt.tight_layout()
        bar_path = output_dir / f"shap_bar_{command}.png"
        plt.savefig(bar_path, dpi=300, bbox_inches="tight")
        plt.close()
        generated_plots.append(str(bar_path))

    by_class = pd.DataFrame(by_class_rows)
    by_class.to_csv(output_dir / "shap_importance_by_class.csv", index=False)

    global_imp = (
        by_class.groupby(["feature_index", "feature_name"], as_index=False)
        .agg(mean_abs_shap=("mean_abs_shap", "mean"), max_abs_shap=("mean_abs_shap", "max"))
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    global_imp.insert(0, "rank", np.arange(1, len(global_imp) + 1))
    global_imp.to_csv(output_dir / "shap_global_importance.csv", index=False)

    save_bar(
        global_imp,
        "feature_name",
        "mean_abs_shap",
        output_dir / "shap_global_importance_top.png",
        "TS-LR SHAP global importance",
        "Mean absolute SHAP",
        top_n=top_n,
        horizontal=True,
    )
    generated_plots.append(str(output_dir / "shap_global_importance_top.png"))

    # Local examples as CSV.
    y_proba = classifier.predict_proba(X_explain)
    y_pred = np.argmax(y_proba, axis=1)
    local_rows: List[Dict[str, Any]] = []

    for example_type, idx in choose_examples(y_explain, y_pred, y_proba):
        if idx is None:
            continue
        predicted_class = int(y_pred[idx])
        vals = shap_values[predicted_class, idx]
        order = np.argsort(np.abs(vals))[::-1][:top_n]

        for rank, feature_idx in enumerate(order, start=1):
            local_rows.append(
                {
                    "example_type": example_type,
                    "example_index_within_explained_subset": int(idx),
                    "rank": rank,
                    "true_command": command_names[int(y_explain[idx])],
                    "pred_command": command_names[predicted_class],
                    "confidence": float(np.max(y_proba[idx])),
                    "feature_name": feature_names[int(feature_idx)],
                    "feature_value": float(X_explain[idx, feature_idx]),
                    "shap_value_for_predicted_class": float(vals[feature_idx]),
                    "abs_shap_value": float(abs(vals[feature_idx])),
                }
            )

    local_examples = pd.DataFrame(local_rows)
    if not local_examples.empty:
        local_examples.to_csv(output_dir / "shap_local_examples.csv", index=False)

    messages = [
        "SHAP completed for TS-LR tangent-space features.",
        f"Generated colorful SHAP beeswarm plots in {output_dir}.",
    ]

    frames = {
        "shap_importance_by_class": by_class,
        "shap_global_importance": global_imp,
        "shap_local_examples": local_examples,
        "shap_generated_plots": pd.DataFrame({"plot_path": generated_plots}),
    }
    return messages, frames


# =============================================================================
# LIME for TS-LR
# =============================================================================


def run_lime_ts_lr(
    classifier: Any,
    X_background: np.ndarray,
    X_explain: np.ndarray,
    y_explain: np.ndarray,
    feature_names: List[str],
    command_names: List[str],
    output_dir: Path,
    top_n: int,
    random_state: int,
) -> Tuple[List[str], Dict[str, pd.DataFrame]]:
    ensure_dir(output_dir)

    if not module_available("lime"):
        return ["LIME not installed; skipped."], {}

    try:
        from lime.lime_tabular import LimeTabularExplainer  # type: ignore

        explainer = LimeTabularExplainer(
            training_data=X_background,
            feature_names=feature_names,
            class_names=command_names,
            mode="classification",
            discretize_continuous=True,
            random_state=random_state,
        )
    except Exception as exc:
        return [f"LIME setup failed: {exc}"], {}

    y_proba = classifier.predict_proba(X_explain)
    y_pred = np.argmax(y_proba, axis=1)
    rows: List[Dict[str, Any]] = []

    for example_type, idx in choose_examples(y_explain, y_pred, y_proba):
        if idx is None:
            continue

        predicted_class = int(y_pred[idx])
        try:
            explanation = explainer.explain_instance(
                X_explain[idx],
                classifier.predict_proba,
                num_features=top_n,
                labels=[predicted_class],
            )
            weights = explanation.as_list(label=predicted_class)
        except Exception as exc:
            rows.append({"example_type": example_type, "error": str(exc)})
            continue

        html_path = output_dir / f"lime_{example_type}_{command_names[predicted_class]}.html"
        try:
            explanation.save_to_file(str(html_path), labels=[predicted_class])
        except Exception:
            html_path = Path("")

        for rank, (rule, weight) in enumerate(weights, start=1):
            rows.append(
                {
                    "example_type": example_type,
                    "example_index_within_explained_subset": int(idx),
                    "rank": rank,
                    "true_command": command_names[int(y_explain[idx])],
                    "pred_command": command_names[predicted_class],
                    "confidence": float(np.max(y_proba[idx])),
                    "lime_rule": rule,
                    "lime_weight_for_predicted_class": float(weight),
                    "html_file": str(html_path) if str(html_path) else "",
                }
            )

    local_examples = pd.DataFrame(rows)
    if not local_examples.empty:
        local_examples.to_csv(output_dir / "lime_local_examples.csv", index=False)

    return ["LIME completed for TS-LR tangent-space features."], {"lime_local_examples": local_examples}


# =============================================================================
# Summary
# =============================================================================


def save_summary(
    path: Path,
    fbcsp_outputs: Dict[str, Any],
    ts_outputs: Dict[str, Any],
    warnings_list: List[str],
    explainer_messages: List[str],
    shap_frames: Dict[str, pd.DataFrame],
    lime_frames: Dict[str, pd.DataFrame],
) -> None:
    fbcsp_features = fbcsp_outputs["features"]
    fbcsp_bands = fbcsp_outputs["bands"]
    fbcsp_families = fbcsp_outputs["families"]
    csp_patterns = fbcsp_outputs["csp_patterns"]
    csp_channel_summary = fbcsp_outputs["csp_channel_summary"]
    ts_importance = ts_outputs["feature_importance"]
    ts_channels = ts_outputs["channel_importance"]

    selected = fbcsp_features[fbcsp_features["selected"]].head(12)

    lines: List[str] = [
        "EXPLAINABILITY ANALYSIS SUMMARY",
        "=" * 72,
        "",
        "Scope:",
        "- Reads saved artifacts only; no training, tuning, or threshold selection is performed.",
        "- Explanations describe model behavior and feature usage, not causal brain mechanisms.",
        "- SHAP/LIME, when enabled, are applied to final tangent-space features, not raw EEG samples.",
        "",
        "FBCSP native explainability:",
        f"- Total FBCSP features: {len(fbcsp_features)}.",
        f"- Selected FBCSP features: {int(fbcsp_features['selected'].sum())}.",
        "",
        "Top selected FBCSP features:",
        selected[["rank", "feature_name", "band", "band_family", "csp_component", "mutual_information_score"]].to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "FBCSP band importance:",
        fbcsp_bands.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "FBCSP mu/beta family summary:",
        fbcsp_families.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
    ]

    if not csp_patterns.empty:
        lines.append(f"Saved CSP pattern arrays were usable for {len(csp_patterns)} selected features.")
        if not csp_channel_summary.empty:
            lines.extend(
                [
                    "Top channels from saved CSP patterns:",
                    csp_channel_summary.head(12).to_string(index=False, float_format=lambda x: f"{x:.6f}"),
                    "",
                ]
            )
    else:
        lines.extend(
            [
                "CSP pattern arrays were not available or not usable; CSP topomap-level interpretation was skipped.",
                "",
            ]
        )

    lines.extend(
        [
            "TS-LR native explainability:",
            "- Logistic Regression coefficients were extracted in tangent space.",
            "- Tangent features were mapped to upper-triangular channel-pair labels.",
            "- These are tangent-space coordinates, not raw covariances or causal connectivity.",
            "",
            "Top TS-LR channel-pair features:",
            ts_importance.head(12)[["rank", "feature_index", "feature_name", "channel_i", "channel_j", "is_diagonal", "mean_abs_coefficient"]].to_string(index=False, float_format=lambda x: f"{x:.6f}"),
            "",
            "Top TS-LR channels:",
            ts_channels.head(12)[["rank", "channel", "sum_pair_importance", "diagonal_importance", "normalized_sum_pair_importance"]].to_string(index=False, float_format=lambda x: f"{x:.6f}"),
            "",
            "SHAP/LIME status:",
        ]
    )
    lines.extend([f"- {message}" for message in explainer_messages] if explainer_messages else ["- Not requested."])

    if "shap_global_importance" in shap_frames:
        lines.extend(
            [
                "",
                "Top global SHAP features:",
                shap_frames["shap_global_importance"].head(12).to_string(index=False, float_format=lambda x: f"{x:.6f}"),
            ]
        )

    if "shap_local_examples" in shap_frames and not shap_frames["shap_local_examples"].empty:
        lines.extend(
            [
                "",
                "Top SHAP local example rows:",
                shap_frames["shap_local_examples"].head(15).to_string(index=False, float_format=lambda x: f"{x:.6f}"),
            ]
        )

    if "lime_local_examples" in lime_frames and not lime_frames["lime_local_examples"].empty:
        lines.extend(
            [
                "",
                "Top LIME local example rows:",
                lime_frames["lime_local_examples"].head(15).to_string(index=False, float_format=lambda x: f"{x:.6f}"),
            ]
        )

    lines.extend(["", "Warnings/notes:"])
    lines.extend([f"- {warning}" for warning in warnings_list] if warnings_list else ["- None."])

    path.write_text("\n".join(lines), encoding="utf-8")


# =============================================================================
# CLI
# =============================================================================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 11 explainability analysis for classical EEG/BCI models.")
    parser.add_argument("--data_path", type=Path, default=Path("processed/bciciv2a_csp_ready.npz"))
    parser.add_argument("--fbcsp_feature_scores", type=Path, default=Path("results/baseline_fbcsp/pooled/fbcsp_feature_scores.csv"))
    parser.add_argument("--fbcsp_pattern_dir", type=Path, default=Path("results/baseline_fbcsp/pooled/csp_patterns"))
    parser.add_argument("--ts_lr_model", type=Path, default=Path("results/baseline_riemannian/ts_lr/pooled/ts_lr_model.joblib"))
    parser.add_argument("--riemannian_config", type=Path, default=Path("results/baseline_riemannian/config.json"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/explainability"))
    parser.add_argument("--top_n", type=int, default=20)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--enable_shap", action="store_true")
    parser.add_argument("--enable_lime", action="store_true")
    parser.add_argument("--max_background", type=int, default=100)
    parser.add_argument("--max_explain", type=int, default=120)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    fbcsp_dir = args.output_dir / "fbcsp" / "native"
    ts_dir = args.output_dir / "ts_lr" / "native"
    shap_dir = args.output_dir / "ts_lr" / "shap"
    lime_dir = args.output_dir / "ts_lr" / "lime"

    ensure_dir(args.output_dir)
    ensure_dir(fbcsp_dir)
    ensure_dir(ts_dir)

    print("\n" + "=" * 72)
    print("STEP 11 - EXPLAINABILITY ANALYSIS")
    print("=" * 72)
    print(f"FBCSP feature scores: {args.fbcsp_feature_scores}")
    print(f"TS-LR model:          {args.ts_lr_model}")
    print(f"Output directory:     {args.output_dir}")
    print(f"SHAP enabled:         {args.enable_shap}")
    print(f"LIME enabled:         {args.enable_lime}")

    metadata = load_metadata(args.data_path, args.riemannian_config)
    channel_names = metadata["channel_names"]
    command_names = metadata["command_names"]

    warnings_list: List[str] = []
    explainer_messages: List[str] = []
    shap_frames: Dict[str, pd.DataFrame] = {}
    lime_frames: Dict[str, pd.DataFrame] = {}

    # -------------------------------------------------------------------------
    # FBCSP native explainability
    # -------------------------------------------------------------------------
    fbcsp_outputs = save_fbcsp_outputs(
        fbcsp_dir,
        args.fbcsp_feature_scores,
        args.fbcsp_pattern_dir,
        channel_names,
        args.top_n,
    )
    warnings_list.extend(fbcsp_outputs["warnings"])

    # -------------------------------------------------------------------------
    # TS-LR native explainability
    # -------------------------------------------------------------------------
    ts_outputs = save_ts_lr_native_outputs(
        ts_dir,
        args.ts_lr_model,
        channel_names,
        command_names,
        args.top_n,
    )
    ts_model = ts_outputs["model"]

    # -------------------------------------------------------------------------
    # Optional SHAP/LIME on TS-LR tangent-space features
    # -------------------------------------------------------------------------
    if args.enable_shap or args.enable_lime:
        try:
            arrays = load_arrays(args.data_path)

            print("\nTransforming EEG trials to TS-LR tangent-space features...")
            X_train_feat = transform_ts_lr_features(ts_model, arrays["X_train"])
            X_test_feat = transform_ts_lr_features(ts_model, arrays["X_test"])

            classifier = get_classifier(ts_model)
            ordered_features = (
                ts_outputs["feature_importance"]
                .sort_values("feature_index")["feature_name"]
                .tolist()
            )

            background_idx = subsample_indices(len(X_train_feat), args.max_background, args.random_state)
            explain_idx = subsample_indices(len(X_test_feat), args.max_explain, args.random_state + 1)

            X_background = X_train_feat[background_idx]
            X_explain = X_test_feat[explain_idx]
            y_explain = arrays["y_test"][explain_idx]

            print(f"Background samples for explainers: {len(X_background)}")
            print(f"Test samples explained:            {len(X_explain)}")

            if args.enable_shap:
                messages, frames = run_shap_ts_lr(
                    classifier,
                    X_background,
                    X_explain,
                    y_explain,
                    ordered_features,
                    command_names,
                    shap_dir,
                    args.top_n,
                )
                explainer_messages.extend(messages)
                shap_frames.update(frames)

            if args.enable_lime:
                messages, frames = run_lime_ts_lr(
                    classifier,
                    X_background,
                    X_explain,
                    y_explain,
                    ordered_features,
                    command_names,
                    lime_dir,
                    args.top_n,
                    args.random_state,
                )
                explainer_messages.extend(messages)
                lime_frames.update(frames)

        except Exception as exc:
            explainer_messages.append(f"Optional SHAP/LIME setup failed: {exc}")
    else:
        explainer_messages.append(
            "SHAP/LIME not enabled. Use --enable_shap and/or --enable_lime to run optional post-hoc explanations."
        )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------
    save_summary(
        args.output_dir / "explainability_summary.txt",
        fbcsp_outputs,
        ts_outputs,
        warnings_list,
        explainer_messages,
        shap_frames,
        lime_frames,
    )

    # -------------------------------------------------------------------------
    # Console report: these are the values to inspect and discuss in the report.
    # -------------------------------------------------------------------------
    print_table(
        "Top selected FBCSP features",
        fbcsp_outputs["selected"][["rank", "feature_name", "band", "band_family", "mutual_information_score"]],
        args.top_n,
    )
    print_table(
        "FBCSP band importance",
        fbcsp_outputs["bands"],
        len(fbcsp_outputs["bands"]),
    )
    print_table(
        "FBCSP mu/beta family summary",
        fbcsp_outputs["families"],
        len(fbcsp_outputs["families"]),
    )

    if not fbcsp_outputs["csp_channel_summary"].empty:
        print_table(
            "Top FBCSP channels from saved CSP patterns",
            fbcsp_outputs["csp_channel_summary"],
            args.top_n,
        )
    else:
        print("\nCSP pattern summary")
        print("-" * 72)
        print("No usable saved CSP pattern arrays found. This is not fatal.")

    print_table(
        "Top TS-LR tangent-space features",
        ts_outputs["feature_importance"][["rank", "feature_name", "channel_i", "channel_j", "is_diagonal", "mean_abs_coefficient"]],
        args.top_n,
    )
    print_table(
        "Top TS-LR channels",
        ts_outputs["channel_importance"][["rank", "channel", "sum_pair_importance", "diagonal_importance", "normalized_sum_pair_importance"]],
        args.top_n,
    )

    if "shap_global_importance" in shap_frames:
        print_table(
            "Top global SHAP features",
            shap_frames["shap_global_importance"],
            args.top_n,
        )
    if "shap_local_examples" in shap_frames and not shap_frames["shap_local_examples"].empty:
        print_table(
            "SHAP local examples",
            shap_frames["shap_local_examples"],
            args.top_n,
        )
    if "lime_local_examples" in lime_frames and not lime_frames["lime_local_examples"].empty:
        print_table(
            "LIME local examples",
            lime_frames["lime_local_examples"],
            args.top_n,
        )

    print("\nSHAP/LIME status")
    print("-" * 72)
    for message in explainer_messages:
        print(f"- {message}")

    if warnings_list:
        print("\nWarnings/notes")
        print("-" * 72)
        for warning in warnings_list:
            print(f"- {warning}")

    print("\nKey output files")
    print("-" * 72)
    key_files = [
        fbcsp_dir / "fbcsp_selected_features.csv",
        fbcsp_dir / "fbcsp_band_importance.csv",
        ts_dir / "ts_lr_feature_importance.csv",
        ts_dir / "ts_lr_channel_importance.csv",
        ts_dir / "ts_lr_channel_pair_importance_matrix.png",
        args.output_dir / "explainability_summary.txt",
    ]
    if args.enable_shap:
        key_files.extend(
            [
                shap_dir / "shap_beeswarm_LEFT.png",
                shap_dir / "shap_beeswarm_RIGHT.png",
                shap_dir / "shap_beeswarm_STOP.png",
                shap_dir / "shap_beeswarm_CONFIRM.png",
                shap_dir / "shap_global_importance.csv",
            ]
        )
    if args.enable_lime:
        key_files.append(lime_dir / "lime_local_examples.csv")

    for file_path in key_files:
        print(f"- {file_path}")

    print(f"\nResults saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        main()
 