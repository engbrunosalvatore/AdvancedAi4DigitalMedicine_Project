# ======================================================================
# 3B-EXPLORATORY DATA ANALYSIS FOR SSVEP DATASETS
# ======================================================================
# Project:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# This script performs exploratory analysis on the SSVEP datasets used in
# the project:
#   - MAMEM1
#   - Nakanishi2015
#   - Wang2016
#
# Objectives:
# 1. Load SSVEP datasets through MOABB.
# 2. Inspect dataset structure, labels, subjects, sessions and runs.
# 3. Save dataset-level and label-level summary tables.
# 4. Plot class/target distributions.
# 5. Compute PSD with Welch and inspect spectral structure.
# 6. Estimate trial-wise dominant spectral frequency.
# 7. For numeric frequency labels, compute target-frequency and harmonic
#    power summaries.
# 8. Save report-ready CSV files and PNG figures.
#
# Important:
# The model does not receive stimulation frequency as input. The frequency
# label is the target associated with the EEG response. EDA uses labels only
# for descriptive analysis.
#
# Output:
#   results/eda_ssvep/<dataset_name>/
#
# Usage:
#   python 3b-eda_ssvep.py
#
# Quick mode for testing:
#   python 3b-eda_ssvep.py --quick
#
# Full mode:
#   python 3b-eda_ssvep.py --full
# ======================================================================

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from mne.time_frequency import psd_array_welch

from moabb.datasets import MAMEM1, Nakanishi2015, Wang2016
from moabb.paradigms import SSVEP


# ----------------------------------------------------------------------
# CONFIGURATION
# ----------------------------------------------------------------------

OUTPUT_ROOT = Path("results") / "eda_ssvep"

SFREQ_DEFAULT = 250.0

PSD_FMIN = 1.0
PSD_FMAX = 50.0
PSD_N_FFT = 512
PSD_N_PER_SEG = 512
PSD_N_OVERLAP = 256

SSVEP_ANALYSIS_FMIN = 5.0
SSVEP_ANALYSIS_FMAX = 50.0

# MAMEM1 command-level mapping used in the project.
MAMEM1_FREQ_TO_COMMAND = {
    "6.66": "LEFT",
    "7.50": "RIGHT",
    "8.57": "STOP",
    "10.00": "CONFIRM",
    "12.00": "CANCEL",
}

# For large datasets, plotting all curves can be unreadable.
MAX_PSD_LABEL_CURVES = 12


# ----------------------------------------------------------------------
# DATASET REGISTRY
# ----------------------------------------------------------------------

def make_dataset_registry():
    return {
        "MAMEM1": MAMEM1,
        "Nakanishi2015": Nakanishi2015,
        "Wang2016": Wang2016,
    }


# ----------------------------------------------------------------------
# UTILITIES
# ----------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def normalize_label(label) -> str:
    """
    Convert MOABB labels to stable strings.
    """
    if isinstance(label, bytes):
        label = label.decode("utf-8")

    text = str(label)

    # Normalize labels like "7.5" to "7.50" only when possible.
    try:
        value = float(text)
        return f"{value:.2f}"
    except ValueError:
        return text


def parse_numeric_frequency(label: str) -> float:
    """
    Try to parse a label as a frequency in Hz.
    Returns NaN if parsing fails.
    """
    try:
        return float(label)
    except ValueError:
        return np.nan


def get_dataset_sfreq(dataset, fallback: float = SFREQ_DEFAULT) -> float:
    """
    Try to infer sampling frequency from the MOABB dataset object.
    """
    for attr in ["sfreq", "sampling_rate"]:
        if hasattr(dataset, attr):
            value = getattr(dataset, attr)
            try:
                return float(value)
            except Exception:
                pass

    return fallback


def get_dataset_events(dataset) -> dict:
    """
    Try to recover event dictionary from a MOABB dataset.
    """
    for attr in ["event_id", "events"]:
        if hasattr(dataset, attr):
            value = getattr(dataset, attr)
            if isinstance(value, dict):
                return value

    return {}


def set_subject_subset(dataset, subject_limit: Optional[int]) -> list:
    """
    Limit dataset.subject_list if requested.
    """
    subjects = list(dataset.subject_list)

    if subject_limit is not None:
        subjects = subjects[:subject_limit]
        dataset.subject_list = subjects

    return subjects


def save_csv(df: pd.DataFrame, path: Path, index: bool = False) -> None:
    df.to_csv(path, index=index)


# ----------------------------------------------------------------------
# LOADING
# ----------------------------------------------------------------------

def load_ssvep_dataset(dataset_name: str, subject_limit: Optional[int]):
    """
    Load an SSVEP dataset through MOABB.
    """
    registry = make_dataset_registry()

    if dataset_name not in registry:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Available: {list(registry.keys())}"
        )

    dataset_cls = registry[dataset_name]
    dataset = dataset_cls()

    selected_subjects = set_subject_subset(dataset, subject_limit)

    print("\n" + "=" * 80)
    print(f"Loading {dataset_name}")
    print("=" * 80)
    print(f"Selected subjects: {selected_subjects}")

    paradigm = SSVEP()
    X, y, metadata = paradigm.get_data(dataset=dataset)

    y_norm = np.array([normalize_label(label) for label in y], dtype=object)

    df = metadata.copy()
    df["label"] = y_norm
    df["label_numeric_hz"] = [parse_numeric_frequency(label) for label in y_norm]

    if dataset_name == "MAMEM1":
        df["command"] = df["label"].map(MAMEM1_FREQ_TO_COMMAND).fillna("UNKNOWN")
    else:
        df["command"] = "TARGET_" + df["label"].astype(str)

    sfreq = get_dataset_sfreq(dataset)
    events = get_dataset_events(dataset)

    return X.astype(np.float32), y_norm, df, dataset, sfreq, events


# ----------------------------------------------------------------------
# STRUCTURAL SUMMARY
# ----------------------------------------------------------------------

def print_dataset_summary(
    dataset_name: str,
    X: np.ndarray,
    df: pd.DataFrame,
    sfreq: float,
    events: dict,
) -> None:
    print("\n" + "-" * 80)
    print(f"{dataset_name} SUMMARY")
    print("-" * 80)

    print(f"X shape: {X.shape}")
    print(f"Trials: {X.shape[0]}")
    print(f"Channels: {X.shape[1]}")
    print(f"Samples per trial: {X.shape[2]}")
    print(f"Sampling frequency: {sfreq} Hz")
    print(f"Approximate trial duration: {X.shape[2] / sfreq:.3f} s")

    print(f"Subjects: {df['subject'].nunique() if 'subject' in df.columns else 'N/A'}")
    print(f"Sessions: {df['session'].nunique() if 'session' in df.columns else 'N/A'}")
    print(f"Runs: {df['run'].nunique() if 'run' in df.columns else 'N/A'}")

    print("\nUnique labels:")
    print(sorted(df["label"].unique()))

    print("\nLabel counts:")
    print(df["label"].value_counts().sort_index())

    if events:
        print("\nDataset events:")
        print(events)


def save_dataset_summary_tables(
    dataset_name: str,
    X: np.ndarray,
    df: pd.DataFrame,
    sfreq: float,
    events: dict,
    output_dir: Path,
) -> pd.DataFrame:
    overview = pd.DataFrame([{
        "dataset": dataset_name,
        "n_trials": X.shape[0],
        "n_channels": X.shape[1],
        "n_samples": X.shape[2],
        "sfreq": sfreq,
        "duration_sec": X.shape[2] / sfreq,
        "n_subjects": df["subject"].nunique() if "subject" in df.columns else np.nan,
        "n_sessions": df["session"].nunique() if "session" in df.columns else np.nan,
        "n_runs": df["run"].nunique() if "run" in df.columns else np.nan,
        "n_labels": df["label"].nunique(),
        "events": str(events),
    }])

    save_csv(overview, output_dir / "dataset_overview.csv")

    label_counts = df["label"].value_counts().sort_index().to_frame("n_trials")
    label_counts.index.name = "label"
    label_counts = label_counts.reset_index()
    label_counts["label_numeric_hz"] = label_counts["label"].apply(parse_numeric_frequency)
    save_csv(label_counts, output_dir / "label_counts.csv")

    command_counts = df["command"].value_counts().sort_index().to_frame("n_trials")
    command_counts.index.name = "command"
    save_csv(command_counts.reset_index(), output_dir / "command_counts.csv")

    if "subject" in df.columns:
        subject_counts = df["subject"].value_counts().sort_index().to_frame("n_trials")
        subject_counts.index.name = "subject"
        save_csv(subject_counts.reset_index(), output_dir / "subject_counts.csv")

        label_subject = pd.crosstab(df["label"], df["subject"])
        label_subject.to_csv(output_dir / "label_subject_table.csv")

    if "session" in df.columns:
        session_counts = df["session"].astype(str).value_counts().sort_index().to_frame("n_trials")
        session_counts.index.name = "session"
        save_csv(session_counts.reset_index(), output_dir / "session_counts.csv")

        label_session = pd.crosstab(df["label"], df["session"])
        label_session.to_csv(output_dir / "label_session_table.csv")

    if "run" in df.columns:
        run_counts = df["run"].astype(str).value_counts().sort_index().to_frame("n_trials")
        run_counts.index.name = "run"
        save_csv(run_counts.reset_index(), output_dir / "run_counts.csv")

    return overview


# ----------------------------------------------------------------------
# BASIC PLOTS
# ----------------------------------------------------------------------

def plot_label_distribution(df: pd.DataFrame, dataset_name: str, output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")

    labels = sorted(df["label"].unique(), key=lambda x: parse_numeric_frequency(x) if not np.isnan(parse_numeric_frequency(x)) else x)

    fig_width = max(8, min(18, 0.35 * len(labels) + 6))

    plt.figure(figsize=(fig_width, 5))
    sns.countplot(data=df, x="label", order=labels)
    plt.title(f"{dataset_name} - SSVEP Label Distribution")
    plt.xlabel("SSVEP label / target")
    plt.ylabel("Number of trials")
    plt.xticks(rotation=90 if len(labels) > 12 else 30)
    plt.tight_layout()
    plt.savefig(output_dir / "label_distribution.png", dpi=300)
    plt.close()


def plot_subject_distribution(df: pd.DataFrame, dataset_name: str, output_dir: Path) -> None:
    if "subject" not in df.columns:
        return

    sns.set_theme(style="whitegrid")

    subjects = sorted(df["subject"].unique())
    fig_width = max(8, min(18, 0.3 * len(subjects) + 6))

    plt.figure(figsize=(fig_width, 5))
    sns.countplot(data=df, x="subject", order=subjects)
    plt.title(f"{dataset_name} - Trials per Subject")
    plt.xlabel("Subject")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(output_dir / "subject_distribution.png", dpi=300)
    plt.close()


def plot_label_subject_heatmap(df: pd.DataFrame, dataset_name: str, output_dir: Path) -> None:
    if "subject" not in df.columns:
        return

    table = pd.crosstab(df["label"], df["subject"])

    height = max(5, min(18, 0.25 * table.shape[0] + 3))
    width = max(8, min(18, 0.25 * table.shape[1] + 6))

    plt.figure(figsize=(width, height))
    sns.heatmap(table, cmap="Blues", annot=False)
    plt.title(f"{dataset_name} - Label vs Subject")
    plt.xlabel("Subject")
    plt.ylabel("SSVEP label / target")
    plt.tight_layout()
    plt.savefig(output_dir / "label_subject_heatmap.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# PSD AND SPECTRAL EDA
# ----------------------------------------------------------------------

def compute_psd(X: np.ndarray, sfreq: float, output_dir: Path):
    """
    Compute Welch PSD for all trials.
    """
    n_samples = X.shape[2]

    n_fft = min(PSD_N_FFT, n_samples)
    n_per_seg = min(PSD_N_PER_SEG, n_samples)
    n_overlap = min(PSD_N_OVERLAP, max(0, n_per_seg // 2))

    print("\nComputing PSD...")
    print(f"n_fft={n_fft}, n_per_seg={n_per_seg}, n_overlap={n_overlap}")

    psds, freqs = psd_array_welch(
        X,
        sfreq=sfreq,
        fmin=PSD_FMIN,
        fmax=PSD_FMAX,
        n_fft=n_fft,
        n_per_seg=n_per_seg,
        n_overlap=n_overlap,
        average="mean",
        verbose=False,
    )

    print("PSD shape:", psds.shape)

    np.save(output_dir / "psd_freqs.npy", freqs.astype(np.float32))

    # We do not save psds by default because it can be large.
    return psds.astype(np.float32), freqs.astype(np.float32)


def plot_mean_psd_global(
    psds: np.ndarray,
    freqs: np.ndarray,
    dataset_name: str,
    output_dir: Path,
) -> None:
    mean_psd = psds.mean(axis=(0, 1))
    mean_psd_db = 10 * np.log10(mean_psd + 1e-12)

    plt.figure(figsize=(10, 6))
    plt.plot(freqs, mean_psd_db)
    plt.axvspan(5, 20, alpha=0.10, label="typical SSVEP range")
    plt.title(f"{dataset_name} - Global Mean PSD")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density (dB)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "mean_psd_global.png", dpi=300)
    plt.close()


def plot_mean_psd_by_label(
    psds: np.ndarray,
    freqs: np.ndarray,
    df: pd.DataFrame,
    dataset_name: str,
    output_dir: Path,
) -> None:
    labels = sorted(
        df["label"].unique(),
        key=lambda x: parse_numeric_frequency(x) if not np.isnan(parse_numeric_frequency(x)) else x,
    )

    if len(labels) > MAX_PSD_LABEL_CURVES:
        labels_to_plot = labels[:MAX_PSD_LABEL_CURVES]
        suffix = f"first_{MAX_PSD_LABEL_CURVES}_labels"
    else:
        labels_to_plot = labels
        suffix = "all_labels"

    plt.figure(figsize=(11, 6))

    for label in labels_to_plot:
        mask = df["label"].values == label
        label_psd = psds[mask].mean(axis=(0, 1))
        label_psd_db = 10 * np.log10(label_psd + 1e-12)

        f0 = parse_numeric_frequency(label)
        curve_label = f"{label} Hz" if not np.isnan(f0) else str(label)

        plt.plot(freqs, label_psd_db, label=curve_label)

    plt.axvspan(5, 20, alpha=0.08, label="typical SSVEP range")
    plt.title(f"{dataset_name} - Mean PSD by Label ({suffix})")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density (dB)")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / f"mean_psd_by_label_{suffix}.png", dpi=300)
    plt.close()


def compute_trial_spectral_summary(
    psds: np.ndarray,
    freqs: np.ndarray,
    df: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """
    Compute trial-wise dominant spectral frequency.
    """
    band_mask = (freqs >= SSVEP_ANALYSIS_FMIN) & (freqs <= SSVEP_ANALYSIS_FMAX)
    freqs_band = freqs[band_mask]

    trial_psd_band = psds[:, :, band_mask].mean(axis=1)
    peak_idx = np.argmax(trial_psd_band, axis=1)

    peak_freq = freqs_band[peak_idx]
    peak_power = trial_psd_band[np.arange(len(peak_idx)), peak_idx]
    peak_power_db = 10 * np.log10(peak_power + 1e-12)

    summary = df.copy()
    summary["dominant_freq_hz"] = peak_freq
    summary["dominant_power_db"] = peak_power_db

    summary["target_freq_hz"] = summary["label"].apply(parse_numeric_frequency)
    summary["dominant_abs_error_hz"] = np.abs(
        summary["dominant_freq_hz"] - summary["target_freq_hz"]
    )

    summary.to_csv(output_dir / "trial_spectral_summary.csv", index=False)

    label_summary = (
        summary
        .groupby("label")[["dominant_freq_hz", "dominant_power_db", "dominant_abs_error_hz"]]
        .agg(["mean", "std", "median", "min", "max"])
    )
    label_summary.to_csv(output_dir / "dominant_frequency_summary_by_label.csv")

    return summary


def plot_dominant_frequency_by_label(
    spectral_df: pd.DataFrame,
    dataset_name: str,
    output_dir: Path,
) -> None:
    labels = sorted(
        spectral_df["label"].unique(),
        key=lambda x: parse_numeric_frequency(x) if not np.isnan(parse_numeric_frequency(x)) else x,
    )

    fig_width = max(9, min(20, 0.4 * len(labels) + 6))

    plt.figure(figsize=(fig_width, 5))
    sns.boxplot(
        data=spectral_df,
        x="label",
        y="dominant_freq_hz",
        order=labels,
    )
    plt.title(f"{dataset_name} - Dominant Spectral Frequency by Label")
    plt.xlabel("SSVEP label / target")
    plt.ylabel("Dominant frequency (Hz)")
    plt.xticks(rotation=90 if len(labels) > 12 else 30)
    plt.tight_layout()
    plt.savefig(output_dir / "dominant_frequency_by_label.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# TARGET FREQUENCY POWER
# ----------------------------------------------------------------------

def compute_target_frequency_power(
    psds: np.ndarray,
    freqs: np.ndarray,
    df: pd.DataFrame,
    output_dir: Path,
    bandwidth: float = 0.30,
) -> Optional[pd.DataFrame]:
    """
    For numeric labels, compute average power around the target frequency
    and the second harmonic.
    """
    target_freqs = df["label"].apply(parse_numeric_frequency).values

    if np.isnan(target_freqs).all():
        print("Labels are not numeric frequencies; skipping target-frequency power.")
        return None

    rows = []

    mean_psd_channels = psds.mean(axis=1)

    for i, f0 in enumerate(target_freqs):
        if np.isnan(f0):
            target_power_db = np.nan
            harmonic_power_db = np.nan
        else:
            target_mask = (freqs >= f0 - bandwidth) & (freqs <= f0 + bandwidth)

            if target_mask.any():
                target_power = mean_psd_channels[i, target_mask].mean()
                target_power_db = 10 * np.log10(target_power + 1e-12)
            else:
                target_power_db = np.nan

            f2 = 2.0 * f0
            harmonic_mask = (freqs >= f2 - bandwidth) & (freqs <= f2 + bandwidth)

            if harmonic_mask.any() and f2 <= freqs.max():
                harmonic_power = mean_psd_channels[i, harmonic_mask].mean()
                harmonic_power_db = 10 * np.log10(harmonic_power + 1e-12)
            else:
                harmonic_power_db = np.nan

        rows.append({
            "target_power_db": target_power_db,
            "second_harmonic_power_db": harmonic_power_db,
        })

    power_df = pd.concat([df.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    power_df.to_csv(output_dir / "trial_target_frequency_power.csv", index=False)

    summary = (
        power_df
        .groupby("label")[["target_power_db", "second_harmonic_power_db"]]
        .agg(["mean", "std", "median", "min", "max"])
    )
    summary.to_csv(output_dir / "target_frequency_power_summary_by_label.csv")

    return power_df


def plot_target_power_by_label(
    power_df: Optional[pd.DataFrame],
    dataset_name: str,
    output_dir: Path,
) -> None:
    if power_df is None:
        return

    labels = sorted(
        power_df["label"].unique(),
        key=lambda x: parse_numeric_frequency(x) if not np.isnan(parse_numeric_frequency(x)) else x,
    )

    fig_width = max(9, min(20, 0.4 * len(labels) + 6))

    plt.figure(figsize=(fig_width, 5))
    sns.boxplot(
        data=power_df,
        x="label",
        y="target_power_db",
        order=labels,
    )
    plt.title(f"{dataset_name} - Target-Frequency Power by Label")
    plt.xlabel("SSVEP label / target frequency")
    plt.ylabel("Target-frequency power (dB)")
    plt.xticks(rotation=90 if len(labels) > 12 else 30)
    plt.tight_layout()
    plt.savefig(output_dir / "target_frequency_power_by_label.png", dpi=300)
    plt.close()

    if not power_df["second_harmonic_power_db"].isna().all():
        plt.figure(figsize=(fig_width, 5))
        sns.boxplot(
            data=power_df,
            x="label",
            y="second_harmonic_power_db",
            order=labels,
        )
        plt.title(f"{dataset_name} - Second-Harmonic Power by Label")
        plt.xlabel("SSVEP label / target frequency")
        plt.ylabel("Second-harmonic power (dB)")
        plt.xticks(rotation=90 if len(labels) > 12 else 30)
        plt.tight_layout()
        plt.savefig(output_dir / "second_harmonic_power_by_label.png", dpi=300)
        plt.close()


# ----------------------------------------------------------------------
# PER-DATASET PIPELINE
# ----------------------------------------------------------------------

def analyze_dataset(dataset_name: str, subject_limit: Optional[int]) -> pd.DataFrame:
    output_dir = OUTPUT_ROOT / dataset_name
    ensure_dir(output_dir)

    X, y, df, dataset, sfreq, events = load_ssvep_dataset(
        dataset_name=dataset_name,
        subject_limit=subject_limit,
    )

    print_dataset_summary(dataset_name, X, df, sfreq, events)
    overview = save_dataset_summary_tables(dataset_name, X, df, sfreq, events, output_dir)

    plot_label_distribution(df, dataset_name, output_dir)
    plot_subject_distribution(df, dataset_name, output_dir)
    plot_label_subject_heatmap(df, dataset_name, output_dir)

    psds, freqs = compute_psd(X, sfreq, output_dir)

    plot_mean_psd_global(psds, freqs, dataset_name, output_dir)
    plot_mean_psd_by_label(psds, freqs, df, dataset_name, output_dir)

    spectral_df = compute_trial_spectral_summary(psds, freqs, df, output_dir)
    plot_dominant_frequency_by_label(spectral_df, dataset_name, output_dir)

    power_df = compute_target_frequency_power(psds, freqs, df, output_dir)
    plot_target_power_by_label(power_df, dataset_name, output_dir)

    print(f"\nCompleted SSVEP EDA for {dataset_name}.")
    print(f"Outputs saved in: {output_dir.resolve()}")

    return overview


# ----------------------------------------------------------------------
# ARGUMENTS
# ----------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="SSVEP exploratory data analysis for MAMEM1, Nakanishi2015, and Wang2016."
    )

    parser.add_argument(
        "--datasets",
        type=str,
        default="MAMEM1,Nakanishi2015,Wang2016",
        help="Comma-separated list among: MAMEM1,Nakanishi2015,Wang2016",
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use only the first 2 subjects per dataset for a fast test run.",
    )

    parser.add_argument(
        "--full",
        action="store_true",
        help="Use all subjects. This may require more time and disk space.",
    )

    return parser.parse_args()


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    ensure_dir(OUTPUT_ROOT)

    dataset_names = [name.strip() for name in args.datasets.split(",") if name.strip()]

    if args.quick and args.full:
        raise ValueError("Use either --quick or --full, not both.")

    if args.quick:
        subject_limit = 2
    else:
        subject_limit = None

    overviews = []

    for dataset_name in dataset_names:
        overview = analyze_dataset(dataset_name, subject_limit=subject_limit)
        overviews.append(overview)

    global_overview = pd.concat(overviews, ignore_index=True)
    global_overview.to_csv(OUTPUT_ROOT / "ssvep_datasets_overview.csv", index=False)

    print("\n" + "=" * 80)
    print("SSVEP EDA COMPLETED")
    print("=" * 80)
    print(global_overview)
    print(f"\nGlobal outputs saved in: {OUTPUT_ROOT.resolve()}")


if __name__ == "__main__":
    main()