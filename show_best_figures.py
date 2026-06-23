"""
show_best_figures.py

Open the most relevant saved plots from the EEG/BCI project and create
contact-sheet overview images for quick inspection.

Run from the project root, for example:
    python show_best_figures.py
    python show_best_figures.py --all
    python show_best_figures.py --save-only

Inputs:
    results/**.png

Outputs:
    results/figures_overview/key_figures_page_*.png
"""

from __future__ import annotations

import argparse
import math
import textwrap
from pathlib import Path
from typing import Iterable, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.image as mpimg


# Curated list: the most useful figures for the report/presentation.
# The script only shows files that actually exist, so it is safe if some
# upstream steps were not run or used slightly different outputs.
KEY_FIGURES: List[Tuple[str, str]] = [
    # Model comparison
    ("Pooled model accuracy comparison", "results/model_comparison/pooled_accuracy_comparison.png"),
    ("Subject-wise model accuracy comparison", "results/model_comparison/subjectwise_accuracy_comparison.png"),
    ("Per-subject accuracy comparison", "results/model_comparison/per_subject_accuracy_comparison.png"),

    # Statistical analysis
    ("Accuracy bootstrap confidence intervals", "results/statistical_analysis/accuracy_bootstrap_ci.png"),
    ("Macro-F1 bootstrap confidence intervals", "results/statistical_analysis/macro_f1_bootstrap_ci.png"),

    # FBCSP
    ("FBCSP pooled confusion matrix", "results/baseline_fbcsp/pooled/confusion_matrix.png"),
    ("FBCSP subject-wise aggregate confusion matrix", "results/baseline_fbcsp/subjectwise/aggregate_confusion_matrix.png"),
    ("FBCSP subject-wise ROC curves", "results/baseline_fbcsp/subjectwise/aggregate_roc_curves_ovr.png"),
    ("FBCSP coverage vs accepted accuracy", "results/baseline_fbcsp/subjectwise/aggregate_coverage_vs_accuracy.png"),

    # Riemannian MDM
    ("MDM pooled confusion matrix", "results/baseline_riemannian/mdm/pooled/confusion_matrix.png"),
    ("MDM subject-wise aggregate confusion matrix", "results/baseline_riemannian/mdm/subjectwise/aggregate_confusion_matrix.png"),
    ("MDM subject-wise coverage vs accepted accuracy", "results/baseline_riemannian/mdm/subjectwise/aggregate_coverage_vs_accuracy.png"),

    # Riemannian TS-LR
    ("TS-LR pooled confusion matrix", "results/baseline_riemannian/ts_lr/pooled/confusion_matrix.png"),
    ("TS-LR pooled ROC curves", "results/baseline_riemannian/ts_lr/pooled/roc_curves_ovr.png"),
    ("TS-LR pooled coverage vs accepted accuracy", "results/baseline_riemannian/ts_lr/pooled/coverage_vs_accuracy.png"),
    ("TS-LR subject-wise aggregate confusion matrix", "results/baseline_riemannian/ts_lr/subjectwise/aggregate_confusion_matrix.png"),
    ("TS-LR subject-wise ROC curves", "results/baseline_riemannian/ts_lr/subjectwise/aggregate_roc_curves_ovr.png"),
    ("TS-LR subject-wise coverage vs accepted accuracy", "results/baseline_riemannian/ts_lr/subjectwise/aggregate_coverage_vs_accuracy.png"),

    # Explainability
    ("FBCSP band importance", "results/explainability/fbcsp/native/fbcsp_band_importance.png"),
    ("FBCSP CSP-pattern channel importance", "results/explainability/fbcsp/native/fbcsp_csp_pattern_channel_importance.png"),
    ("TS-LR top tangent-space feature pairs", "results/explainability/ts_lr/native/ts_lr_top_feature_pairs.png"),
    ("TS-LR channel importance", "results/explainability/ts_lr/native/ts_lr_channel_importance.png"),
    ("TS-LR channel-pair importance matrix", "results/explainability/ts_lr/native/ts_lr_channel_pair_importance_matrix.png"),
]


def existing_key_figures(project_root: Path) -> List[Tuple[str, Path]]:
    figures: List[Tuple[str, Path]] = []
    for title, relative_path in KEY_FIGURES:
        path = project_root / relative_path
        if path.exists():
            figures.append((title, path))
    return figures


def all_png_figures(project_root: Path) -> List[Tuple[str, Path]]:
    results_dir = project_root / "results"
    if not results_dir.exists():
        return []
    paths = sorted(results_dir.rglob("*.png"))
    return [(path.relative_to(project_root).as_posix(), path) for path in paths]


def deduplicate(figures: Iterable[Tuple[str, Path]]) -> List[Tuple[str, Path]]:
    seen = set()
    output: List[Tuple[str, Path]] = []
    for title, path in figures:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            output.append((title, path))
    return output


def chunks(items: List[Tuple[str, Path]], size: int) -> Iterable[List[Tuple[str, Path]]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def short_title(title: str, width: int = 58) -> str:
    return "\n".join(textwrap.wrap(title, width=width))


def save_contact_sheets(
    figures: List[Tuple[str, Path]],
    output_dir: Path,
    per_page: int,
    dpi: int,
) -> List[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: List[Path] = []

    for page_index, page_figures in enumerate(chunks(figures, per_page), start=1):
        n = len(page_figures)
        ncols = 2 if n > 1 else 1
        nrows = math.ceil(n / ncols)
        fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(14, 5.5 * nrows))

        if nrows == 1 and ncols == 1:
            axes_list = [axes]
        else:
            axes_list = list(axes.ravel())

        for ax, (title, path) in zip(axes_list, page_figures):
            try:
                image = mpimg.imread(path)
                ax.imshow(image)
                ax.set_title(short_title(title), fontsize=11)
                ax.axis("off")
            except Exception as exc:  # pragma: no cover - defensive for corrupt images
                ax.text(0.5, 0.5, f"Could not load:\n{path}\n{exc}", ha="center", va="center")
                ax.axis("off")

        for ax in axes_list[len(page_figures) :]:
            ax.axis("off")

        fig.suptitle(f"EEG/BCI project figures — page {page_index}", fontsize=16)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        output_path = output_dir / f"key_figures_page_{page_index:02d}.png"
        fig.savefig(output_path, dpi=dpi)
        saved_paths.append(output_path)
        plt.close(fig)

    return saved_paths


def show_saved_pages(paths: List[Path]) -> None:
    for path in paths:
        image = mpimg.imread(path)
        fig, ax = plt.subplots(figsize=(14, 9))
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(path.name)
        fig.tight_layout()
    plt.show()


def print_figure_list(figures: List[Tuple[str, Path]], project_root: Path) -> None:
    print("\nFigures selected")
    print("=" * 72)
    for index, (title, path) in enumerate(figures, start=1):
        try:
            shown_path = path.relative_to(project_root)
        except ValueError:
            shown_path = path
        print(f"{index:02d}. {title}\n    {shown_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display and save contact sheets with the best saved EEG/BCI figures."
    )
    parser.add_argument(
        "--project_root",
        type=Path,
        default=Path("."),
        help="Project root containing the results/ directory.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("results/figures_overview"),
        help="Directory where contact-sheet PNG files are saved.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Show every PNG under results/, after the curated key figures.",
    )
    parser.add_argument(
        "--per_page",
        type=int,
        default=6,
        help="Number of plots per contact-sheet page.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=180,
        help="Resolution for saved contact-sheet pages.",
    )
    parser.add_argument(
        "--save-only",
        action="store_true",
        help="Save contact sheets but do not open them on screen.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    output_dir = (project_root / args.output_dir).resolve()

    key = existing_key_figures(project_root)
    if args.all:
        figures = deduplicate(key + all_png_figures(project_root))
    else:
        figures = key

    if not figures:
        raise FileNotFoundError(
            "No figures found. Run the baseline, comparison, statistical, and "
            "explainability scripts first, then run this script from the project root."
        )

    print_figure_list(figures, project_root)
    saved = save_contact_sheets(figures, output_dir, args.per_page, args.dpi)

    print("\nContact sheets saved")
    print("=" * 72)
    for path in saved:
        print(path)

    if not args.save_only:
        show_saved_pages(saved)


if __name__ == "__main__":
    main()
