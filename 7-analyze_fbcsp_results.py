# ======================================================================
# FBCSP RESULTS ANALYSIS AND SUMMARY
# ======================================================================
# This script consolidates the results obtained so far in the project:
# - raw-flatten Logistic Regression baseline
# - pooled FBCSP + feature selection + LDA
# - subject-wise FBCSP + feature selection + LDA
#
# It creates clean summary tables and figures for the report.
#
# Expected inputs:
# - results/baseline_simple/metrics.csv
# - results/baseline_fbcsp/pooled/metrics.json
# - results/baseline_fbcsp/pooled/fbcsp_feature_scores.csv
# - results/baseline_fbcsp/subjectwise/per_subject_metrics.csv
# - results/baseline_fbcsp/subjectwise/aggregate_metrics.json
# - results/baseline_fbcsp/subjectwise/aggregate_coverage_vs_accuracy.csv
# - results/baseline_fbcsp/subjectwise/aggregate_confusion_matrix.csv
#
# Output directory:
# - results/summary_fbcsp/
# ======================================================================

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# Utility functions
# ----------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def safe_read_csv(path: Path, **kwargs) -> Optional[pd.DataFrame]:
    if not path.exists():
        print(f"[WARNING] Missing file: {path}")
        return None
    return pd.read_csv(path, **kwargs)


def safe_load_json(path: Path) -> Optional[Dict]:
    if not path.exists():
        print(f"[WARNING] Missing file: {path}")
        return None
    return load_json(path)


def save_table(df: pd.DataFrame, path: Path) -> None:
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


# ----------------------------------------------------------------------
# Baseline simple metrics
# ----------------------------------------------------------------------

def load_simple_baseline_metrics(path: Path) -> Dict[str, float]:
    """
    Loads metrics from the simple baseline.

    The script is tolerant to different metrics.csv formats:
    - one-row table with columns accuracy, balanced_accuracy, macro_f1, cohen_kappa
    - two-column table with metric/value
    """
    if not path.exists():
        print(f"[WARNING] Simple baseline metrics not found: {path}")
        return {
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "macro_f1": np.nan,
            "cohen_kappa": np.nan,
            "roc_auc_ovr_macro": np.nan,
        }

    df = pd.read_csv(path)

    # Case 1: metrics are columns in a single-row CSV.
    expected_cols = {"accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa"}
    if expected_cols.issubset(set(df.columns)):
        row = df.iloc[0].to_dict()
        return {
            "accuracy": float(row.get("accuracy", np.nan)),
            "balanced_accuracy": float(row.get("balanced_accuracy", np.nan)),
            "macro_f1": float(row.get("macro_f1", np.nan)),
            "cohen_kappa": float(row.get("cohen_kappa", np.nan)),
            "roc_auc_ovr_macro": np.nan,
        }

    # Case 2: two-column metric/value format.
    lower_cols = [c.lower() for c in df.columns]
    if "metric" in lower_cols and "value" in lower_cols:
        metric_col = df.columns[lower_cols.index("metric")]
        value_col = df.columns[lower_cols.index("value")]
        mapping = dict(zip(df[metric_col], df[value_col]))
        return {
            "accuracy": float(mapping.get("accuracy", np.nan)),
            "balanced_accuracy": float(mapping.get("balanced_accuracy", np.nan)),
            "macro_f1": float(mapping.get("macro_f1", np.nan)),
            "cohen_kappa": float(mapping.get("cohen_kappa", np.nan)),
            "roc_auc_ovr_macro": np.nan,
        }

    print(f"[WARNING] Unknown simple baseline metrics format: {path}")
    print(df.head())
    return {
        "accuracy": np.nan,
        "balanced_accuracy": np.nan,
        "macro_f1": np.nan,
        "cohen_kappa": np.nan,
        "roc_auc_ovr_macro": np.nan,
    }


# ----------------------------------------------------------------------
# Model comparison
# ----------------------------------------------------------------------

def create_model_comparison(
    simple_metrics_path: Path,
    fbcsp_pooled_metrics_path: Path,
    fbcsp_subjectwise_metrics_path: Path,
) -> pd.DataFrame:
    simple = load_simple_baseline_metrics(simple_metrics_path)
    pooled = safe_load_json(fbcsp_pooled_metrics_path)
    subjectwise = safe_load_json(fbcsp_subjectwise_metrics_path)

    rows = []

    rows.append({
        "model": "Raw flatten + Logistic Regression",
        "setting": "pooled cross-session",
        "accuracy": simple.get("accuracy"),
        "balanced_accuracy": simple.get("balanced_accuracy"),
        "macro_f1": simple.get("macro_f1"),
        "cohen_kappa": simple.get("cohen_kappa"),
        "roc_auc_ovr_macro": simple.get("roc_auc_ovr_macro"),
    })

    if pooled is not None:
        rows.append({
            "model": "FBCSP + MI + LDA",
            "setting": "pooled cross-session",
            "accuracy": pooled.get("accuracy"),
            "balanced_accuracy": pooled.get("balanced_accuracy"),
            "macro_f1": pooled.get("macro_f1"),
            "cohen_kappa": pooled.get("cohen_kappa"),
            "roc_auc_ovr_macro": pooled.get("roc_auc_ovr_macro"),
        })

    if subjectwise is not None:
        rows.append({
            "model": "FBCSP + MI + LDA",
            "setting": "subject-wise cross-session",
            "accuracy": subjectwise.get("accuracy"),
            "balanced_accuracy": subjectwise.get("balanced_accuracy"),
            "macro_f1": subjectwise.get("macro_f1"),
            "cohen_kappa": subjectwise.get("cohen_kappa"),
            "roc_auc_ovr_macro": subjectwise.get("roc_auc_ovr_macro"),
        })

    return pd.DataFrame(rows)


def plot_model_comparison(df: pd.DataFrame, output_path: Path) -> None:
    metrics = ["accuracy", "macro_f1", "cohen_kappa", "roc_auc_ovr_macro"]
    available_metrics = [m for m in metrics if m in df.columns]

    plot_df = df.copy()
    plot_df["label"] = plot_df["model"] + "\n" + plot_df["setting"]

    x = np.arange(len(plot_df))
    width = 0.18

    fig, ax = plt.subplots(figsize=(11, 6))

    for i, metric in enumerate(available_metrics):
        offsets = x + (i - (len(available_metrics) - 1) / 2) * width
        ax.bar(offsets, plot_df[metric].astype(float), width=width, label=metric)

    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.0)
    ax.set_title("Model comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["label"], rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {output_path}")


# ----------------------------------------------------------------------
# Per-subject analysis
# ----------------------------------------------------------------------

def summarize_subjectwise(per_subject_path: Path) -> Optional[pd.DataFrame]:
    df = safe_read_csv(per_subject_path)
    if df is None:
        return None

    summary_rows = []
    for metric in ["accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa", "roc_auc_ovr_macro"]:
        if metric in df.columns:
            summary_rows.append({
                "metric": metric,
                "mean": df[metric].mean(),
                "std": df[metric].std(),
                "min": df[metric].min(),
                "max": df[metric].max(),
                "best_subject": df.loc[df[metric].idxmax(), "subject"],
                "worst_subject": df.loc[df[metric].idxmin(), "subject"],
            })

    return pd.DataFrame(summary_rows)


def plot_per_subject_accuracy(per_subject_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(per_subject_df["subject"].astype(str), per_subject_df["accuracy"])
    ax.axhline(0.25, linestyle="--", label="chance level")
    ax.axhline(per_subject_df["accuracy"].mean(), linestyle=":", label="mean accuracy")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Subject-wise FBCSP accuracy")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {output_path}")


# ----------------------------------------------------------------------
# Feature-band summary
# ----------------------------------------------------------------------

def parse_band_from_feature_name(feature_name: str) -> str:
    """
    Parses feature names such as 'band_20_24_csp_2' into '20-24 Hz'.
    """
    parts = feature_name.strip().split("_")
    if len(parts) >= 4 and parts[0] == "band":
        return f"{parts[1]}-{parts[2]} Hz"
    return "unknown"


def create_band_summary(feature_scores_path: Path) -> Optional[pd.DataFrame]:
    df = safe_read_csv(feature_scores_path)
    if df is None:
        return None

    df = df.copy()
    df["band"] = df["feature_name"].apply(parse_band_from_feature_name)

    summary = (
        df.groupby("band")
        .agg(
            n_features=("feature_name", "count"),
            n_selected=("selected", "sum"),
            mean_mi=("mutual_information_score", "mean"),
            max_mi=("mutual_information_score", "max"),
        )
        .reset_index()
        .sort_values(["n_selected", "max_mi"], ascending=False)
    )

    return summary


def plot_band_summary(band_summary_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(band_summary_df["band"], band_summary_df["n_selected"])
    ax.set_xlabel("Frequency band")
    ax.set_ylabel("Number of selected CSP features")
    ax.set_title("Selected FBCSP features by frequency band")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {output_path}")


# ----------------------------------------------------------------------
# Reject option summary
# ----------------------------------------------------------------------

def create_reject_operating_points(coverage_path: Path) -> Optional[pd.DataFrame]:
    df = safe_read_csv(coverage_path)
    if df is None:
        return None

    targets = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    rows = []

    for threshold in targets:
        idx = (df["threshold"] - threshold).abs().idxmin()
        row = df.loc[idx].to_dict()
        rows.append(row)

    return pd.DataFrame(rows)


def plot_coverage_accuracy(coverage_df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(coverage_df["coverage"], coverage_df["accepted_accuracy"], marker="o")
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Accuracy on accepted predictions")
    ax.set_title("Reject option: coverage vs accepted accuracy")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {output_path}")


# ----------------------------------------------------------------------
# Confusion matrix analysis
# ----------------------------------------------------------------------

def create_class_metrics_from_confusion(confusion_path: Path) -> Optional[pd.DataFrame]:
    cm_df = safe_read_csv(confusion_path, index_col=0)
    if cm_df is None:
        return None

    cm = cm_df.to_numpy(dtype=float)
    class_names = list(cm_df.index)

    rows = []
    total = cm.sum()

    for i, cls in enumerate(class_names):
        tp = cm[i, i]
        fn = cm[i, :].sum() - tp
        fp = cm[:, i].sum() - tp
        tn = total - tp - fp - fn

        precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else np.nan

        rows.append({
            "class": cls,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        })

    return pd.DataFrame(rows)


def plot_confusion_matrix(confusion_path: Path, output_path: Path) -> None:
    cm_df = safe_read_csv(confusion_path, index_col=0)
    if cm_df is None:
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm_df.to_numpy())
    ax.set_xticks(np.arange(len(cm_df.columns)))
    ax.set_yticks(np.arange(len(cm_df.index)))
    ax.set_xticklabels(cm_df.columns)
    ax.set_yticklabels(cm_df.index)
    ax.set_xlabel("Predicted command")
    ax.set_ylabel("True command")
    ax.set_title("Subject-wise FBCSP confusion matrix")

    for i in range(cm_df.shape[0]):
        for j in range(cm_df.shape[1]):
            ax.text(j, i, int(cm_df.iloc[i, j]), ha="center", va="center")

    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {output_path}")


# ----------------------------------------------------------------------
# Text summary
# ----------------------------------------------------------------------

def write_text_summary(
    model_comparison: pd.DataFrame,
    per_subject_summary: Optional[pd.DataFrame],
    band_summary: Optional[pd.DataFrame],
    reject_points: Optional[pd.DataFrame],
    class_metrics: Optional[pd.DataFrame],
    output_path: Path,
) -> None:
    lines: List[str] = []

    lines.append("FBCSP RESULTS SUMMARY")
    lines.append("=" * 70)
    lines.append("")

    lines.append("Model comparison:")
    lines.append(model_comparison.to_string(index=False))
    lines.append("")

    if per_subject_summary is not None:
        lines.append("Subject-wise variability:")
        lines.append(per_subject_summary.to_string(index=False))
        lines.append("")

    if band_summary is not None:
        lines.append("Selected FBCSP features by band:")
        lines.append(band_summary.to_string(index=False))
        lines.append("")

    if class_metrics is not None:
        lines.append("Class-wise metrics from aggregate confusion matrix:")
        lines.append(class_metrics.to_string(index=False))
        lines.append("")

    if reject_points is not None:
        lines.append("Reject option operating points:")
        lines.append(reject_points.to_string(index=False))
        lines.append("")

    lines.append("Interpretation notes:")
    lines.append("- Raw-flatten Logistic Regression is close to chance level for the 4-class task.")
    lines.append("- FBCSP substantially improves performance, especially in the subject-wise setting.")
    lines.append("- The pooled-to-subject-wise gap suggests strong subject-specific MI EEG patterns.")
    lines.append("- Selected FBCSP features are concentrated in mu/beta sub-bands, supporting physiological plausibility.")
    lines.append("- The reject option shows a clear coverage-accuracy trade-off, useful for reliable command selection.")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Saved: {output_path}")


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze and summarize FBCSP results."
    )

    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Root results directory.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/summary_fbcsp",
        help="Directory where summary outputs will be saved.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results_dir = Path(args.results_dir)
    output_dir = Path(args.output_dir)
    ensure_dir(output_dir)

    # Input paths
    simple_metrics_path = results_dir / "baseline_simple" / "metrics.csv"
    pooled_metrics_path = results_dir / "baseline_fbcsp" / "pooled" / "metrics.json"
    subjectwise_metrics_path = results_dir / "baseline_fbcsp" / "subjectwise" / "aggregate_metrics.json"
    per_subject_path = results_dir / "baseline_fbcsp" / "subjectwise" / "per_subject_metrics.csv"
    feature_scores_path = results_dir / "baseline_fbcsp" / "pooled" / "fbcsp_feature_scores.csv"
    coverage_path = results_dir / "baseline_fbcsp" / "subjectwise" / "aggregate_coverage_vs_accuracy.csv"
    confusion_path = results_dir / "baseline_fbcsp" / "subjectwise" / "aggregate_confusion_matrix.csv"

    # Model comparison
    model_comparison = create_model_comparison(
        simple_metrics_path=simple_metrics_path,
        fbcsp_pooled_metrics_path=pooled_metrics_path,
        fbcsp_subjectwise_metrics_path=subjectwise_metrics_path,
    )
    save_table(model_comparison, output_dir / "model_comparison.csv")
    plot_model_comparison(model_comparison, output_dir / "model_comparison.png")

    # Per-subject summary
    per_subject_df = safe_read_csv(per_subject_path)
    per_subject_summary = summarize_subjectwise(per_subject_path)
    if per_subject_summary is not None:
        save_table(per_subject_summary, output_dir / "subjectwise_summary.csv")
    if per_subject_df is not None:
        plot_per_subject_accuracy(per_subject_df, output_dir / "subjectwise_accuracy.png")

    # Feature-band summary
    band_summary = create_band_summary(feature_scores_path)
    if band_summary is not None:
        save_table(band_summary, output_dir / "fbcsp_band_summary.csv")
        plot_band_summary(band_summary, output_dir / "fbcsp_band_summary.png")

    # Reject option summary
    coverage_df = safe_read_csv(coverage_path)
    reject_points = create_reject_operating_points(coverage_path)
    if reject_points is not None:
        save_table(reject_points, output_dir / "reject_operating_points.csv")
    if coverage_df is not None:
        plot_coverage_accuracy(coverage_df, output_dir / "coverage_vs_accuracy.png")

    # Confusion matrix analysis
    class_metrics = create_class_metrics_from_confusion(confusion_path)
    if class_metrics is not None:
        save_table(class_metrics, output_dir / "class_metrics_from_confusion.csv")
        plot_confusion_matrix(confusion_path, output_dir / "aggregate_confusion_matrix.png")

    # Text summary
    write_text_summary(
        model_comparison=model_comparison,
        per_subject_summary=per_subject_summary,
        band_summary=band_summary,
        reject_points=reject_points,
        class_metrics=class_metrics,
        output_path=output_dir / "fbcsp_results_summary.txt",
    )

    print("\nFBCSP result summary completed.")
    print(f"Summary directory: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
