"""
9-compare_classical_models.py

Compare the classical EEG/BCI baselines already produced in the repository.

This script does not train or tune models. It only reads saved results from:
    results/baseline_simple
    results/baseline_fbcsp
    results/baseline_riemannian

Outputs:
    results/model_comparison/pooled_model_comparison.csv
    results/model_comparison/subjectwise_model_comparison.csv
    results/model_comparison/per_subject_model_comparison_long.csv
    results/model_comparison/per_subject_model_comparison_wide.csv
    results/model_comparison/subject_difficulty.csv
    results/model_comparison/best_model_by_subject.csv
    results/model_comparison/classical_model_comparison_summary.txt
    results/model_comparison/*.png

Protocol reminder:
    The upstream scripts use session 0train for training and session 1test
    as the held-out test set. This script preserves that protocol by using
    only the saved held-out evaluation metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "cohen_kappa",
    "roc_auc_ovr_macro",
]

MODEL_DISPLAY = {
    "raw_lr": "Raw LR",
    "fbcsp": "FBCSP + MI + LDA",
    "mdm": "Riemannian MDM",
    "ts_lr": "Riemannian TS-LR",
}

MODEL_ORDER = ["Raw LR", "FBCSP + MI + LDA", "Riemannian MDM", "Riemannian TS-LR"]
SUBJECTWISE_MODEL_ORDER = ["FBCSP + MI + LDA", "Riemannian MDM", "Riemannian TS-LR"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required result file: {path}")
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required result file: {path}")
    return pd.read_csv(path)


def metric_row(model: str, evaluation_mode: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "model": model,
        "evaluation_mode": evaluation_mode,
        "accuracy": metrics.get("accuracy"),
        "balanced_accuracy": metrics.get("balanced_accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "cohen_kappa": metrics.get("cohen_kappa", metrics.get("kappa")),
        "roc_auc_ovr_macro": metrics.get("roc_auc_ovr_macro"),
    }


def sort_models(frame: pd.DataFrame, order: List[str]) -> pd.DataFrame:
    output = frame.copy()
    output["model"] = pd.Categorical(output["model"], categories=order, ordered=True)
    output = output.sort_values(["evaluation_mode", "model"]).reset_index(drop=True)
    output["model"] = output["model"].astype(str)
    return output


def load_aggregate_results(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    simple_metrics = read_csv(results_dir / "baseline_simple" / "metrics.csv").iloc[0].to_dict()
    simple_metrics["cohen_kappa"] = simple_metrics.pop("kappa")

    fbcsp_pooled = read_json(results_dir / "baseline_fbcsp" / "pooled" / "metrics.json")
    fbcsp_subjectwise = read_json(
        results_dir / "baseline_fbcsp" / "subjectwise" / "aggregate_metrics.json"
    )

    riemannian_summary = read_csv(
        results_dir / "baseline_riemannian" / "riemannian_model_summary.csv"
    )

    pooled_rows = [
        metric_row(MODEL_DISPLAY["raw_lr"], "pooled", simple_metrics),
        metric_row(MODEL_DISPLAY["fbcsp"], "pooled", fbcsp_pooled),
    ]
    subjectwise_rows = [
        metric_row(MODEL_DISPLAY["fbcsp"], "subjectwise", fbcsp_subjectwise),
    ]

    for _, row in riemannian_summary.iterrows():
        model = MODEL_DISPLAY[str(row["model"])]
        metrics = {column: row.get(column) for column in METRIC_COLUMNS}
        metrics["cohen_kappa"] = row.get("cohen_kappa")
        if row["evaluation_mode"] == "pooled":
            pooled_rows.append(metric_row(model, "pooled", metrics))
        elif row["evaluation_mode"] == "subjectwise":
            subjectwise_rows.append(metric_row(model, "subjectwise", metrics))

    pooled = sort_models(pd.DataFrame(pooled_rows), MODEL_ORDER)
    subjectwise = sort_models(pd.DataFrame(subjectwise_rows), SUBJECTWISE_MODEL_ORDER)
    return pooled, subjectwise


def load_per_subject_results(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    sources = {
        MODEL_DISPLAY["fbcsp"]: results_dir
        / "baseline_fbcsp"
        / "subjectwise"
        / "per_subject_metrics.csv",
        MODEL_DISPLAY["mdm"]: results_dir
        / "baseline_riemannian"
        / "mdm"
        / "subjectwise"
        / "per_subject_metrics.csv",
        MODEL_DISPLAY["ts_lr"]: results_dir
        / "baseline_riemannian"
        / "ts_lr"
        / "subjectwise"
        / "per_subject_metrics.csv",
    }

    frames = []
    for model, path in sources.items():
        frame = read_csv(path)
        frame.insert(1, "model", model)
        frames.append(frame)

    long = pd.concat(frames, ignore_index=True)
    long["model"] = pd.Categorical(
        long["model"], categories=SUBJECTWISE_MODEL_ORDER, ordered=True
    )
    long = long.sort_values(["subject", "model"]).reset_index(drop=True)
    long["model"] = long["model"].astype(str)

    value_columns = ["accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa", "roc_auc_ovr_macro"]
    wide = long.pivot(index="subject", columns="model", values=value_columns)
    wide.columns = [f"{model}_{metric}" for metric, model in wide.columns]
    wide = wide.reset_index()

    return long, wide


def compute_subject_difficulty(per_subject_long: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    difficulty = (
        per_subject_long.groupby("subject", as_index=False)
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            min_accuracy=("accuracy", "min"),
            max_accuracy=("accuracy", "max"),
            mean_macro_f1=("macro_f1", "mean"),
            mean_roc_auc_ovr_macro=("roc_auc_ovr_macro", "mean"),
        )
        .sort_values(["mean_accuracy", "mean_macro_f1"], ascending=[True, True])
        .reset_index(drop=True)
    )
    difficulty.insert(1, "difficulty_rank", np.arange(1, len(difficulty) + 1))

    best = per_subject_long.loc[
        per_subject_long.groupby("subject")["accuracy"].idxmax(),
        ["subject", "model", "accuracy", "macro_f1", "cohen_kappa", "roc_auc_ovr_macro"],
    ].copy()
    best = best.rename(columns={"model": "best_model"})
    best = best.sort_values("subject").reset_index(drop=True)

    return difficulty, best


def save_bar_plot(frame: pd.DataFrame, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.bar(frame["model"], frame["accuracy"], color=["#767676", "#3b73b9", "#5f9e6e", "#b66d3a"][: len(frame)])
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    for index, value in enumerate(frame["accuracy"]):
        ax.text(index, value + 0.015, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_subject_plot(per_subject_long: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    for model in SUBJECTWISE_MODEL_ORDER:
        subset = per_subject_long[per_subject_long["model"] == model]
        ax.plot(subset["subject"], subset["accuracy"], marker="o", label=model)
    ax.set_xlabel("Subject")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks(sorted(per_subject_long["subject"].unique()))
    ax.set_title("Subject-wise accuracy by model")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def save_summary_text(
    pooled: pd.DataFrame,
    subjectwise: pd.DataFrame,
    difficulty: pd.DataFrame,
    best_by_subject: pd.DataFrame,
    output_path: Path,
) -> None:
    best_pooled = pooled.loc[pooled["accuracy"].idxmax()]
    best_subjectwise = subjectwise.loc[subjectwise["accuracy"].idxmax()]
    hard_subjects = difficulty.head(3)

    lines = [
        "CLASSICAL MODEL COMPARISON SUMMARY",
        "=" * 72,
        "",
        "Protocol:",
        "- Upstream evaluations use session 0train for training and session 1test as held-out test.",
        "- This script only reads saved results; it does not train, tune, or select thresholds.",
        "",
        "Pooled cross-session comparison:",
        pooled.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "Subject-wise cross-session comparison:",
        subjectwise.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "Best aggregate models:",
        f"- Pooled: {best_pooled['model']} "
        f"(accuracy={best_pooled['accuracy']:.4f}, macro_f1={best_pooled['macro_f1']:.4f})",
        f"- Subject-wise: {best_subjectwise['model']} "
        f"(accuracy={best_subjectwise['accuracy']:.4f}, macro_f1={best_subjectwise['macro_f1']:.4f})",
        "",
        "Most difficult subjects by mean accuracy across FBCSP, MDM, and TS-LR:",
        hard_subjects.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "Best model by subject:",
        best_by_subject.to_string(index=False, float_format=lambda x: f"{x:.4f}"),
        "",
        "Interpretation notes:",
        "- Subject-wise models outperform pooled models, supporting strong subject-specific MI patterns.",
        "- Riemannian TS-LR is the best classical model in the current saved results.",
        "- Subjects with low mean accuracy should be prioritized in robustness, reject-option, and personalization analyses.",
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare saved classical EEG/BCI baseline results."
    )
    parser.add_argument("--results_dir", type=Path, default=Path("results"))
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/model_comparison"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    pooled, subjectwise = load_aggregate_results(args.results_dir)
    per_subject_long, per_subject_wide = load_per_subject_results(args.results_dir)
    difficulty, best_by_subject = compute_subject_difficulty(per_subject_long)

    pooled.to_csv(args.output_dir / "pooled_model_comparison.csv", index=False)
    subjectwise.to_csv(args.output_dir / "subjectwise_model_comparison.csv", index=False)
    per_subject_long.to_csv(
        args.output_dir / "per_subject_model_comparison_long.csv", index=False
    )
    per_subject_wide.to_csv(
        args.output_dir / "per_subject_model_comparison_wide.csv", index=False
    )
    difficulty.to_csv(args.output_dir / "subject_difficulty.csv", index=False)
    best_by_subject.to_csv(args.output_dir / "best_model_by_subject.csv", index=False)

    save_bar_plot(
        pooled,
        args.output_dir / "pooled_accuracy_comparison.png",
        "Pooled cross-session accuracy",
    )
    save_bar_plot(
        subjectwise,
        args.output_dir / "subjectwise_accuracy_comparison.png",
        "Subject-wise cross-session accuracy",
    )
    save_subject_plot(
        per_subject_long,
        args.output_dir / "per_subject_accuracy_comparison.png",
    )

    save_summary_text(
        pooled,
        subjectwise,
        difficulty,
        best_by_subject,
        args.output_dir / "classical_model_comparison_summary.txt",
    )

    print("\nClassical model comparison")
    print("=" * 72)
    print("\nPooled cross-session")
    print(pooled.to_string(index=False))
    print("\nSubject-wise cross-session")
    print(subjectwise.to_string(index=False))
    print("\nMost difficult subjects")
    print(difficulty.head(3).to_string(index=False))
    print(f"\nResults saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
