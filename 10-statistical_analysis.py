"""
10-statistical_analysis.py

Statistical analysis of the subject-wise classical EEG/BCI model comparison.

This script reads:
    results/model_comparison/per_subject_model_comparison_long.csv

It performs:
    - Friedman tests across FBCSP, MDM, and TS-LR
    - Pairwise Wilcoxon signed-rank tests
    - Holm correction within each metric
    - Bootstrap confidence intervals for mean performance
    - Bootstrap confidence intervals for paired mean differences

The analysis is performed on saved held-out subject-wise results only. It does
not train models, tune hyperparameters, or use the test set for selection.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


MODEL_ORDER = ["FBCSP + MI + LDA", "Riemannian MDM", "Riemannian TS-LR"]
METRICS = ["accuracy", "macro_f1", "cohen_kappa", "roc_auc_ovr_macro"]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def read_per_subject(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required input file: {path}")

    data = pd.read_csv(path)
    required = {"subject", "model", *METRICS}
    missing = required.difference(data.columns)
    if missing:
        raise KeyError(f"Missing columns {sorted(missing)} in {path}")

    expected_models = set(MODEL_ORDER)
    found_models = set(data["model"].unique())
    if expected_models != found_models:
        raise ValueError(
            f"Expected models {sorted(expected_models)}, found {sorted(found_models)}"
        )

    counts = data.groupby("subject")["model"].nunique()
    incomplete = counts[counts != len(MODEL_ORDER)]
    if not incomplete.empty:
        raise ValueError(
            "Each subject must have one row for each model. "
            f"Incomplete subjects: {incomplete.index.tolist()}"
        )

    return data


def metric_matrix(data: pd.DataFrame, metric: str) -> pd.DataFrame:
    matrix = data.pivot(index="subject", columns="model", values=metric)
    matrix = matrix[MODEL_ORDER]
    if matrix.isna().any().any():
        raise ValueError(f"Missing values found in metric matrix for {metric}")
    return matrix


def holm_adjust(p_values: List[float]) -> List[float]:
    n_tests = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(n_tests, dtype=float)
    running_max = 0.0

    for rank, original_index in enumerate(order):
        candidate = (n_tests - rank) * p_values[original_index]
        running_max = max(running_max, candidate)
        adjusted[original_index] = min(running_max, 1.0)

    return adjusted.tolist()


def friedman_tests(data: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float | str | int]] = []
    for metric in METRICS:
        matrix = metric_matrix(data, metric)
        statistic, p_value = stats.friedmanchisquare(
            *[matrix[model].to_numpy() for model in MODEL_ORDER]
        )
        rows.append(
            {
                "metric": metric,
                "n_subjects": len(matrix),
                "n_models": len(MODEL_ORDER),
                "statistic": statistic,
                "p_value": p_value,
            }
        )
    return pd.DataFrame(rows)


def pairwise_wilcoxon(data: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float | str | int]] = []

    for metric in METRICS:
        matrix = metric_matrix(data, metric)
        metric_rows = []
        for model_a, model_b in combinations(MODEL_ORDER, 2):
            values_a = matrix[model_a].to_numpy()
            values_b = matrix[model_b].to_numpy()
            differences = values_a - values_b

            if np.allclose(differences, 0.0):
                statistic = 0.0
                p_value = 1.0
            else:
                statistic, p_value = stats.wilcoxon(
                    values_a,
                    values_b,
                    zero_method="wilcox",
                    alternative="two-sided",
                )

            metric_rows.append(
                {
                    "metric": metric,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_subjects": len(matrix),
                    "mean_a": float(np.mean(values_a)),
                    "mean_b": float(np.mean(values_b)),
                    "mean_difference_a_minus_b": float(np.mean(differences)),
                    "median_difference_a_minus_b": float(np.median(differences)),
                    "wilcoxon_statistic": float(statistic),
                    "p_value": float(p_value),
                }
            )

        adjusted = holm_adjust([float(row["p_value"]) for row in metric_rows])
        for row, p_holm in zip(metric_rows, adjusted):
            row["p_value_holm"] = p_holm
            rows.append(row)

    return pd.DataFrame(rows)


def bootstrap_indices(
    n_subjects: int,
    n_bootstrap: int,
    random_state: int,
) -> np.ndarray:
    rng = np.random.default_rng(random_state)
    return rng.integers(0, n_subjects, size=(n_bootstrap, n_subjects))


def bootstrap_mean_ci(
    data: pd.DataFrame,
    n_bootstrap: int,
    random_state: int,
    alpha: float,
) -> pd.DataFrame:
    rows: List[Dict[str, float | str | int]] = []
    lower_q = 100 * alpha / 2
    upper_q = 100 * (1 - alpha / 2)

    for metric in METRICS:
        matrix = metric_matrix(data, metric)
        indices = bootstrap_indices(len(matrix), n_bootstrap, random_state)
        for model in MODEL_ORDER:
            values = matrix[model].to_numpy()
            boot_means = np.mean(values[indices], axis=1)
            rows.append(
                {
                    "metric": metric,
                    "model": model,
                    "n_subjects": len(values),
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                    "ci_lower": float(np.percentile(boot_means, lower_q)),
                    "ci_upper": float(np.percentile(boot_means, upper_q)),
                    "n_bootstrap": n_bootstrap,
                }
            )

    return pd.DataFrame(rows)


def bootstrap_pairwise_diff_ci(
    data: pd.DataFrame,
    n_bootstrap: int,
    random_state: int,
    alpha: float,
) -> pd.DataFrame:
    rows: List[Dict[str, float | str | int]] = []
    lower_q = 100 * alpha / 2
    upper_q = 100 * (1 - alpha / 2)

    for metric in METRICS:
        matrix = metric_matrix(data, metric)
        indices = bootstrap_indices(len(matrix), n_bootstrap, random_state + 17)
        for model_a, model_b in combinations(MODEL_ORDER, 2):
            differences = matrix[model_a].to_numpy() - matrix[model_b].to_numpy()
            boot_means = np.mean(differences[indices], axis=1)
            rows.append(
                {
                    "metric": metric,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_subjects": len(differences),
                    "mean_difference_a_minus_b": float(np.mean(differences)),
                    "ci_lower": float(np.percentile(boot_means, lower_q)),
                    "ci_upper": float(np.percentile(boot_means, upper_q)),
                    "n_bootstrap": n_bootstrap,
                }
            )

    return pd.DataFrame(rows)


def save_ci_plot(ci: pd.DataFrame, metric: str, output_path: Path) -> None:
    subset = ci[ci["metric"] == metric].copy()
    subset["model"] = pd.Categorical(subset["model"], categories=MODEL_ORDER, ordered=True)
    subset = subset.sort_values("model")

    means = subset["mean"].to_numpy()
    lower = means - subset["ci_lower"].to_numpy()
    upper = subset["ci_upper"].to_numpy() - means
    errors = np.vstack([lower, upper])

    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#3b73b9", "#5f9e6e", "#b66d3a"]
    ax.bar(subset["model"], means, color=colors, yerr=errors, capsize=5)
    ax.set_ylabel(metric)
    ax.set_ylim(0.0, 1.0)
    ax.set_title(f"Subject-wise {metric} with bootstrap 95% CI")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    for index, value in enumerate(means):
        ax.text(index, value + 0.02, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def format_significance(p_value: float) -> str:
    if p_value < 0.001:
        return "p < 0.001"
    return f"p = {p_value:.4f}"


def save_summary(
    friedman: pd.DataFrame,
    wilcoxon: pd.DataFrame,
    ci: pd.DataFrame,
    diff_ci: pd.DataFrame,
    output_path: Path,
) -> None:
    accuracy_ci = ci[ci["metric"] == "accuracy"].copy()
    accuracy_ci = accuracy_ci.sort_values("mean", ascending=False)
    best_accuracy = accuracy_ci.iloc[0]

    ts_vs_fbcsp = wilcoxon[
        (wilcoxon["metric"] == "accuracy")
        & (
            (
                (wilcoxon["model_a"] == "FBCSP + MI + LDA")
                & (wilcoxon["model_b"] == "Riemannian TS-LR")
            )
            | (
                (wilcoxon["model_a"] == "Riemannian TS-LR")
                & (wilcoxon["model_b"] == "FBCSP + MI + LDA")
            )
        )
    ].iloc[0]

    ts_vs_fbcsp_diff = diff_ci[
        (diff_ci["metric"] == "accuracy")
        & (
            (
                (diff_ci["model_a"] == "FBCSP + MI + LDA")
                & (diff_ci["model_b"] == "Riemannian TS-LR")
            )
            | (
                (diff_ci["model_a"] == "Riemannian TS-LR")
                & (diff_ci["model_b"] == "FBCSP + MI + LDA")
            )
        )
    ].iloc[0]

    lines = [
        "STATISTICAL ANALYSIS SUMMARY",
        "=" * 72,
        "",
        "Protocol:",
        "- Uses saved subject-wise held-out results from results/model_comparison.",
        "- No model is trained or tuned in this script.",
        "- Tests are paired across the same 9 subjects.",
        "",
        "Friedman tests across FBCSP, MDM, and TS-LR:",
        friedman.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "Pairwise Wilcoxon signed-rank tests with Holm correction:",
        wilcoxon.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "Bootstrap mean confidence intervals:",
        ci.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "Bootstrap paired mean-difference confidence intervals:",
        diff_ci.to_string(index=False, float_format=lambda x: f"{x:.6f}"),
        "",
        "Key interpretation:",
        f"- Highest mean subject-wise accuracy: {best_accuracy['model']} "
        f"({best_accuracy['mean']:.4f}, 95% CI "
        f"[{best_accuracy['ci_lower']:.4f}, {best_accuracy['ci_upper']:.4f}]).",
        f"- Accuracy Wilcoxon FBCSP vs TS-LR after Holm correction: "
        f"{format_significance(float(ts_vs_fbcsp['p_value_holm']))}.",
        f"- Bootstrap paired accuracy difference for the stored comparison "
        f"({ts_vs_fbcsp_diff['model_a']} minus {ts_vs_fbcsp_diff['model_b']}): "
        f"{ts_vs_fbcsp_diff['mean_difference_a_minus_b']:.4f}, 95% CI "
        f"[{ts_vs_fbcsp_diff['ci_lower']:.4f}, {ts_vs_fbcsp_diff['ci_upper']:.4f}].",
        "",
        "Caution:",
        "- The sample size is 9 subjects, so p-values should be interpreted cautiously.",
        "- Statistical testing complements, but does not replace, clinical and robustness analysis.",
    ]

    output_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Statistical tests for subject-wise classical EEG/BCI models."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("results/model_comparison/per_subject_model_comparison_long.csv"),
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/statistical_analysis"),
    )
    parser.add_argument("--n_bootstrap", type=int, default=10000)
    parser.add_argument("--random_state", type=int, default=42)
    parser.add_argument("--alpha", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)

    data = read_per_subject(args.input)
    friedman = friedman_tests(data)
    wilcoxon = pairwise_wilcoxon(data)
    ci = bootstrap_mean_ci(data, args.n_bootstrap, args.random_state, args.alpha)
    diff_ci = bootstrap_pairwise_diff_ci(
        data,
        args.n_bootstrap,
        args.random_state,
        args.alpha,
    )

    friedman.to_csv(args.output_dir / "friedman_tests.csv", index=False)
    wilcoxon.to_csv(args.output_dir / "pairwise_wilcoxon_holm.csv", index=False)
    ci.to_csv(args.output_dir / "bootstrap_mean_ci.csv", index=False)
    diff_ci.to_csv(args.output_dir / "bootstrap_pairwise_diff_ci.csv", index=False)

    save_ci_plot(ci, "accuracy", args.output_dir / "accuracy_bootstrap_ci.png")
    save_ci_plot(ci, "macro_f1", args.output_dir / "macro_f1_bootstrap_ci.png")
    save_summary(
        friedman,
        wilcoxon,
        ci,
        diff_ci,
        args.output_dir / "statistical_analysis_summary.txt",
    )

    print("\nStatistical analysis")
    print("=" * 72)
    print("\nFriedman tests")
    print(friedman.to_string(index=False))
    print("\nPairwise Wilcoxon tests with Holm correction")
    print(wilcoxon.to_string(index=False))
    print(f"\nResults saved in: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
