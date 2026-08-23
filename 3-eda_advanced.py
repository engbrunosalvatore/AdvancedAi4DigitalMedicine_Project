
#!/usr/bin/env python3
"""
Advanced descriptive EDA for BNCI2014_001 (BCI Competition IV-2a).

This script performs descriptive spectral analyses on the same MOABB epochs
inventoried by 1-Dataset.py and inspected by 2-eda_dataset.py. It does not
train a classifier and its outputs are not classification evidence.

Default output:
    results_new/eda_advanced/

Cluster example:
    python 3-eda_advanced.py --strict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
import seaborn as sns
from mne.time_frequency import psd_array_welch
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MOABB_FMIN = 8.0
MOABB_FMAX = 32.0
PSD_FMIN = 8.0
PSD_FMAX = 32.0
WELCH_N_FFT = 500
WELCH_N_PER_SEG = 500
WELCH_N_OVERLAP = 250

DEFAULT_OUTPUT_DIR = Path("results_new") / "eda_advanced"
DEFAULT_BASIC_EDA_MANIFEST = Path("results_new") / "eda_basic" / "eda_manifest.json"

EXPECTED_SHAPE = (5184, 22, 1001)
EXPECTED_SFREQ = 250.0
EXPECTED_SUBJECTS = list(range(1, 10))
EXPECTED_SESSIONS = ["0train", "1test"]
EXPECTED_CHANNEL_NAMES = [
    "Fz",
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]

LABEL_ORDER = ["left_hand", "right_hand", "feet", "tongue"]
LABEL_TO_INT = {
    "left_hand": 0,
    "right_hand": 1,
    "feet": 2,
    "tongue": 3,
}
LABEL_TO_COMMAND = {
    "left_hand": "LEFT",
    "right_hand": "RIGHT",
    "feet": "STOP",
    "tongue": "CONFIRM",
}
BANDS = {
    "mu": (8.0, 13.0),
    "beta": (13.0, 30.0),
}
SENSORIMOTOR_CHANNELS = [
    "FC3", "FCz", "FC4",
    "C3", "Cz", "C4",
    "CP3", "CPz", "CP4",
]

V2_TO_UV2 = 1e12
NUMERICAL_FLOOR = np.finfo(np.float64).tiny


# ---------------------------------------------------------------------------
# Generic utilities and provenance
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Advanced descriptive spectral EDA for MOABB BNCI2014_001. "
            "No classifier is fitted."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--basic-eda-manifest",
        type=Path,
        default=DEFAULT_BASIC_EDA_MANIFEST,
        help=(
            "Manifest produced by 2-eda_dataset.py "
            f"(default: {DEFAULT_BASIC_EDA_MANIFEST})."
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Figure resolution in dots per inch (default: 300).",
    )
    parser.add_argument(
        "--save-psd-arrays",
        action="store_true",
        help=(
            "Also save the full per-trial PSD array. It is large and is not "
            "needed for the report tables or figures."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help=(
            "Fail if the upstream EDA manifest is absent/invalid or if any "
            "structural/provenance check fails."
        ),
    )
    args = parser.parse_args()
    if args.dpi <= 0:
        parser.error("--dpi must be a positive integer.")
    return args


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(package_name: str) -> str | None:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def git_provenance(repository_dir: Path) -> dict[str, Any]:
    def run_git(*arguments: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", *arguments],
                cwd=repository_dir,
                check=True,
                capture_output=True,
                text=True,
                timeout=5,
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            return None
        return result.stdout.strip()

    status = run_git("status", "--porcelain")
    return {
        "commit": run_git("rev-parse", "HEAD"),
        "working_tree_dirty": None if status is None else bool(status),
    }


def save_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def load_upstream_manifest(path: Path, strict: bool) -> dict[str, Any] | None:
    if not path.is_file():
        message = f"Upstream basic-EDA manifest not found: {path}"
        if strict:
            raise FileNotFoundError(message)
        print(f"WARNING: {message}")
        return None

    manifest = json.loads(path.read_text(encoding="utf-8"))
    if strict and not manifest.get("validation", {}).get("all_checks_passed", False):
        raise ValueError(
            "The upstream basic-EDA manifest does not report passed validation."
        )
    return manifest


# ---------------------------------------------------------------------------
# Loading and validation
# ---------------------------------------------------------------------------

def load_data() -> tuple[
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    mne.Info,
    dict[str, Any],
]:
    print("Loading BNCI2014_001 with MOABB MotorImagery...")
    paradigm = MotorImagery(
        n_classes=4,
        fmin=MOABB_FMIN,
        fmax=MOABB_FMAX,
    )
    epochs, y, metadata = paradigm.get_data(
        dataset=BNCI2014_001(),
        return_epochs=True,
    )

    X = np.asarray(epochs.get_data(), dtype=np.float32)
    y = np.asarray(y).astype(str)
    df = metadata.reset_index(drop=True).copy()
    df["subject"] = pd.to_numeric(df["subject"], errors="raise").astype(int)
    df["session"] = df["session"].astype(str)
    df["run"] = df["run"].astype(str)
    df["label"] = y
    df["label_id"] = df["label"].map(LABEL_TO_INT)
    df["command"] = df["label"].map(LABEL_TO_COMMAND)

    if df["label_id"].isna().any() or df["command"].isna().any():
        unknown = sorted(df.loc[df["label_id"].isna(), "label"].unique())
        raise ValueError(f"Unknown labels found: {unknown}")
    df["label_id"] = df["label_id"].astype(int)

    signal_info = {
        "sampling_frequency_hz": float(epochs.info["sfreq"]),
        "channel_names": list(epochs.ch_names),
        "input_signal_unit": "V",
        "n_times": int(len(epochs.times)),
        "first_time_seconds": float(epochs.times[0]),
        "last_time_seconds": float(epochs.times[-1]),
        "epoch_duration_seconds": float(epochs.times[-1] - epochs.times[0]),
    }
    print(f"Loaded X shape: {X.shape}")
    return X, y, df, epochs.info.copy(), signal_info


def add_check(
    checks: list[dict[str, Any]],
    name: str,
    observed: Any,
    expected: Any,
    passed: bool,
) -> None:
    checks.append({
        "check": name,
        "observed": json.dumps(observed, sort_keys=True, default=str),
        "expected": json.dumps(expected, sort_keys=True, default=str),
        "passed": bool(passed),
    })


def validate_loaded_data(
    X: np.ndarray,
    y: np.ndarray,
    df: pd.DataFrame,
    signal_info: dict[str, Any],
    upstream: dict[str, Any] | None,
    strict: bool,
) -> pd.DataFrame:
    checks: list[dict[str, Any]] = []
    subjects = sorted(df["subject"].unique().tolist())
    sessions = sorted(df["session"].unique().tolist())
    labels = sorted(df["label"].unique().tolist())
    class_counts = df["label"].value_counts().sort_index().to_dict()
    session_counts = df["session"].value_counts().sort_index().to_dict()

    add_check(checks, "array_shape", list(X.shape), list(EXPECTED_SHAPE),
              tuple(X.shape) == EXPECTED_SHAPE)
    add_check(checks, "metadata_rows", len(df), X.shape[0], len(df) == X.shape[0])
    add_check(checks, "label_rows", len(y), X.shape[0], len(y) == X.shape[0])
    finite_signal = bool(np.isfinite(X).all())
    add_check(checks, "finite_signal", finite_signal, True, finite_signal)
    add_check(
        checks,
        "sampling_frequency_hz",
        signal_info["sampling_frequency_hz"],
        EXPECTED_SFREQ,
        np.isclose(signal_info["sampling_frequency_hz"], EXPECTED_SFREQ),
    )
    add_check(
        checks,
        "channel_order",
        signal_info["channel_names"],
        EXPECTED_CHANNEL_NAMES,
        signal_info["channel_names"] == EXPECTED_CHANNEL_NAMES,
    )
    add_check(checks, "subjects", subjects, EXPECTED_SUBJECTS,
              subjects == EXPECTED_SUBJECTS)
    add_check(checks, "sessions", sessions, EXPECTED_SESSIONS,
              sessions == EXPECTED_SESSIONS)
    add_check(checks, "labels", labels, sorted(LABEL_ORDER),
              labels == sorted(LABEL_ORDER))
    expected_class_counts = {label: 1296 for label in sorted(LABEL_ORDER)}
    add_check(checks, "class_balance", class_counts, expected_class_counts,
              class_counts == expected_class_counts)
    expected_session_counts = {"0train": 2592, "1test": 2592}
    add_check(checks, "session_balance", session_counts, expected_session_counts,
              session_counts == expected_session_counts)
    add_check(
        checks,
        "epoch_duration_seconds",
        signal_info["epoch_duration_seconds"],
        4.0,
        np.isclose(signal_info["epoch_duration_seconds"], 4.0),
    )

    upstream_available = upstream is not None
    add_check(
        checks,
        "upstream_manifest_available",
        upstream_available,
        True,
        upstream_available if strict else True,
    )

    if upstream is not None:
        dataset = upstream.get("dataset", {})
        processing = upstream.get("processing", {})
        upstream_passed = bool(
            upstream.get("validation", {}).get("all_checks_passed", False)
        )
        add_check(checks, "upstream_validation_passed", upstream_passed, True,
                  upstream_passed)
        add_check(checks, "upstream_shape_match", dataset.get("array_shape"),
                  list(X.shape), dataset.get("array_shape") == list(X.shape))
        upstream_sfreq = dataset.get("sampling_frequency_hz", np.nan)
        add_check(
            checks,
            "upstream_sfreq_match",
            upstream_sfreq,
            signal_info["sampling_frequency_hz"],
            np.isclose(upstream_sfreq, signal_info["sampling_frequency_hz"]),
        )
        add_check(
            checks,
            "upstream_channel_order_match",
            dataset.get("channel_names"),
            signal_info["channel_names"],
            dataset.get("channel_names") == signal_info["channel_names"],
        )
        upstream_filter = [
            processing.get("fmin_hz"),
            processing.get("fmax_hz"),
        ]
        filter_match = (
            np.isclose(processing.get("fmin_hz", np.nan), MOABB_FMIN)
            and np.isclose(processing.get("fmax_hz", np.nan), MOABB_FMAX)
        )
        add_check(checks, "upstream_filter_match", upstream_filter,
                  [MOABB_FMIN, MOABB_FMAX], filter_match)

    check_df = pd.DataFrame(checks)
    failed = check_df.loc[~check_df["passed"]]
    if not failed.empty:
        print("\nWARNING: validation failures")
        print(failed[["check", "observed", "expected"]].to_string(index=False))
        if strict:
            raise ValueError(
                f"Strict validation failed ({len(failed)} check(s))."
            )
    return check_df


def print_dataset_summary(
    X: np.ndarray,
    df: pd.DataFrame,
    signal_info: dict[str, Any],
) -> None:
    print("\n" + "=" * 72)
    print("ADVANCED DESCRIPTIVE EDA — DATASET SUMMARY")
    print("=" * 72)
    print(f"X shape: {X.shape}")
    print(f"Sampling frequency: {signal_info['sampling_frequency_hz']:.1f} Hz")
    print(
        "Epoch duration: "
        f"{signal_info['epoch_duration_seconds']:.3f} s "
        "(last sample time minus first sample time)"
    )
    print(f"Subjects: {df['subject'].nunique()}")
    print(f"Sessions: {sorted(df['session'].unique())}")
    print(f"Labels: {sorted(df['label'].unique())}")
    print(
        "Important: all following plots/tables are descriptive; "
        "they are not classification results."
    )


def save_dataset_tables(
    output_dir: Path,
    X: np.ndarray,
    df: pd.DataFrame,
    signal_info: dict[str, Any],
) -> None:
    overview = pd.DataFrame([{
        "n_trials": X.shape[0],
        "n_channels": X.shape[1],
        "n_samples": X.shape[2],
        "sampling_frequency_hz": signal_info["sampling_frequency_hz"],
        "epoch_duration_seconds": signal_info["epoch_duration_seconds"],
        "n_subjects": df["subject"].nunique(),
        "n_sessions": df["session"].nunique(),
        "n_runs": df["run"].nunique(),
        "n_classes": df["label"].nunique(),
        "moabb_fmin_hz": MOABB_FMIN,
        "moabb_fmax_hz": MOABB_FMAX,
    }])
    overview.to_csv(output_dir / "dataset_overview.csv", index=False)
    pd.crosstab(df["subject"], df["session"]).to_csv(
        output_dir / "subject_session_table.csv"
    )
    pd.crosstab(df["label"], df["session"]).to_csv(
        output_dir / "class_session_table.csv"
    )
    pd.crosstab(df["subject"], df["label"]).to_csv(
        output_dir / "subject_class_table.csv"
    )


# ---------------------------------------------------------------------------
# PSD and integrated band power
# ---------------------------------------------------------------------------

def compute_psd(
    X: np.ndarray,
    sfreq: float,
) -> tuple[np.ndarray, np.ndarray]:
    print("\nComputing Welch PSD in the available 8–32 Hz signal band...")
    psds_v2_hz, freqs = psd_array_welch(
        X,
        sfreq=sfreq,
        fmin=PSD_FMIN,
        fmax=PSD_FMAX,
        n_fft=WELCH_N_FFT,
        n_per_seg=WELCH_N_PER_SEG,
        n_overlap=WELCH_N_OVERLAP,
        average="mean",
        window="hamming",
        remove_dc=True,
        verbose=False,
    )
    if not np.isfinite(psds_v2_hz).all() or np.any(psds_v2_hz < 0):
        raise ValueError("Welch PSD contains non-finite or negative values.")
    print(f"PSD shape: {psds_v2_hz.shape}; bins: {len(freqs)}")
    return psds_v2_hz, freqs


def integrate_frequency_axis(
    values: np.ndarray,
    frequencies: np.ndarray,
) -> np.ndarray:
    """Integrate PSD with the trapezoidal rule, compatible with NumPy 1/2."""
    trapezoid = getattr(np, "trapezoid", None)
    if trapezoid is None:
        trapezoid = np.trapz
    return trapezoid(values, x=frequencies, axis=-1)


def compute_channel_bandpower(
    psds_v2_hz: np.ndarray,
    freqs: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Integrate PSD per trial and channel.

    Returns linear power in µV² and log power in dB re 1 µV². Both boundary
    frequencies are included so that trapezoidal integration covers the full
    nominal interval. A shared boundary (13 Hz) has zero measure and therefore
    does not constitute duplicated bandwidth.
    """
    linear_uv2: dict[str, np.ndarray] = {}
    db_uv2: dict[str, np.ndarray] = {}
    for band_name, (f_low, f_high) in BANDS.items():
        mask = (freqs >= f_low) & (freqs <= f_high)
        if mask.sum() < 2:
            raise ValueError(
                f"Band {band_name} has fewer than two PSD bins: "
                f"{f_low}–{f_high} Hz."
            )
        band_v2 = integrate_frequency_axis(
            psds_v2_hz[:, :, mask],
            freqs[mask],
        )
        band_uv2 = band_v2 * V2_TO_UV2
        linear_uv2[band_name] = band_uv2
        db_uv2[band_name] = 10.0 * np.log10(
            np.maximum(band_uv2, NUMERICAL_FLOOR)
        )
    return linear_uv2, db_uv2


def build_bandpower_tables(
    output_dir: Path,
    df: pd.DataFrame,
    channel_names: list[str],
    linear_uv2: dict[str, np.ndarray],
    db_uv2: dict[str, np.ndarray],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sm_indices = [channel_names.index(ch) for ch in SENSORIMOTOR_CHANNELS]
    trial_df = df.copy()
    for band_name in BANDS:
        sm_linear_uv2 = linear_uv2[band_name][:, sm_indices].mean(axis=1)
        trial_df[f"{band_name}_power_uv2"] = sm_linear_uv2
        trial_df[f"{band_name}_power_db_re_1_uv2"] = (
            10.0 * np.log10(np.maximum(sm_linear_uv2, NUMERICAL_FLOOR))
        )
    trial_df.to_csv(output_dir / "trial_bandpower_mu_beta.csv", index=False)

    power_cols = [f"{band}_power_db_re_1_uv2" for band in BANDS]
    subject_session_class = (
        trial_df
        .groupby(["subject", "session", "label", "command"], as_index=False)[power_cols]
        .mean()
    )
    subject_session_class.to_csv(
        output_dir / "subject_session_class_bandpower.csv",
        index=False,
    )
    subject_class = (
        trial_df
        .groupby(["subject", "label", "command"], as_index=False)[power_cols]
        .mean()
    )
    subject_class.to_csv(
        output_dir / "subject_class_bandpower.csv",
        index=False,
    )
    (
        subject_class
        .groupby(["label", "command"])[power_cols]
        .agg(["mean", "std", "median", "min", "max"])
        .to_csv(output_dir / "subject_level_bandpower_summary.csv")
    )

    session_wide = subject_session_class.pivot(
        index=["subject", "label", "command"],
        columns="session",
        values=power_cols,
    )
    session_diff = pd.DataFrame(index=session_wide.index)
    for column in power_cols:
        session_diff[f"{column}_1test_minus_0train"] = (
            session_wide[(column, "1test")]
            - session_wide[(column, "0train")]
        )
    session_diff = session_diff.reset_index()
    session_diff.to_csv(
        output_dir / "subject_class_session_differences.csv",
        index=False,
    )

    channel_records: list[dict[str, Any]] = []
    for band_name, values in db_uv2.items():
        for channel_idx, channel_name in enumerate(channel_names):
            channel_records.append({
                "band": band_name,
                "channel": channel_name,
                "mean_db_re_1_uv2": float(values[:, channel_idx].mean()),
                "std_db_re_1_uv2": float(values[:, channel_idx].std(ddof=1)),
            })
    pd.DataFrame(channel_records).to_csv(
        output_dir / "channel_bandpower_summary.csv",
        index=False,
    )
    return trial_df, subject_class, session_diff


# ---------------------------------------------------------------------------
# Descriptive figures
# ---------------------------------------------------------------------------

def plot_mean_psd(
    output_dir: Path,
    psds_v2_hz: np.ndarray,
    freqs: np.ndarray,
    df: pd.DataFrame,
    channel_names: list[str],
    dpi: int,
) -> None:
    sm_indices = [channel_names.index(ch) for ch in SENSORIMOTOR_CHANNELS]
    psds_uv2_hz = psds_v2_hz * V2_TO_UV2

    fig, ax = plt.subplots(figsize=(10, 6))
    for label in LABEL_ORDER:
        mask = df["label"].to_numpy() == label
        mean_psd = psds_uv2_hz[mask][:, sm_indices, :].mean(axis=(0, 1))
        mean_db = 10.0 * np.log10(np.maximum(mean_psd, NUMERICAL_FLOOR))
        ax.plot(freqs, mean_db, label=f"{label} → {LABEL_TO_COMMAND[label]}")
    add_band_shading(ax)
    ax.set(
        title="Mean Welch PSD by MI Class — Sensorimotor Channels",
        xlabel="Frequency (Hz)",
        ylabel="PSD (dB re 1 µV²/Hz)",
        xlim=(PSD_FMIN, PSD_FMAX),
    )
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_dir / "mean_psd_by_class_sensorimotor.png", dpi)

    fig, ax = plt.subplots(figsize=(10, 6))
    for session in EXPECTED_SESSIONS:
        mask = df["session"].to_numpy() == session
        mean_psd = psds_uv2_hz[mask][:, sm_indices, :].mean(axis=(0, 1))
        mean_db = 10.0 * np.log10(np.maximum(mean_psd, NUMERICAL_FLOOR))
        ax.plot(freqs, mean_db, label=session)
    add_band_shading(ax)
    ax.set(
        title="Mean Welch PSD by Session — Sensorimotor Channels",
        xlabel="Frequency (Hz)",
        ylabel="PSD (dB re 1 µV²/Hz)",
        xlim=(PSD_FMIN, PSD_FMAX),
    )
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    save_figure(fig, output_dir / "mean_psd_by_session_sensorimotor.png", dpi)


def add_band_shading(ax: plt.Axes) -> None:
    ax.axvspan(8, 13, alpha=0.10, color="tab:green", label="mu 8–13 Hz")
    ax.axvspan(13, 30, alpha=0.07, color="tab:orange",
               label="beta 13–30 Hz")


def plot_subject_level_bandpower(
    output_dir: Path,
    subject_class: pd.DataFrame,
    dpi: int,
) -> None:
    sns.set_theme(style="whitegrid")
    for band_name in BANDS:
        column = f"{band_name}_power_db_re_1_uv2"
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.boxplot(
            data=subject_class,
            x="label",
            y=column,
            order=LABEL_ORDER,
            color="#b8d8ee",
            showfliers=False,
            ax=ax,
        )
        sns.stripplot(
            data=subject_class,
            x="label",
            y=column,
            order=LABEL_ORDER,
            hue="subject",
            palette="tab10",
            size=5,
            jitter=0.12,
            alpha=0.85,
            ax=ax,
        )
        legend = ax.get_legend()
        if legend is not None:
            legend.set_title("Subject")
            legend.set_bbox_to_anchor((1.02, 1))
            legend.set_loc("upper left")
        ax.set(
            title=(
                f"{band_name.upper()} Integrated Power by MI Class "
                "(subject-level means, n=9 per class)"
            ),
            xlabel="MI class (one-to-one illustrative command mapping)",
            ylabel="Integrated band power (dB re 1 µV²)",
        )
        ax.tick_params(axis="x", rotation=15)
        fig.tight_layout()
        save_figure(
            fig,
            output_dir / f"{band_name}_power_by_class_subject_level.png",
            dpi,
        )


def plot_subject_and_session_variability(
    output_dir: Path,
    subject_class: pd.DataFrame,
    session_diff: pd.DataFrame,
    dpi: int,
) -> None:
    for band_name in BANDS:
        value_col = f"{band_name}_power_db_re_1_uv2"
        table = (
            subject_class
            .pivot(index="subject", columns="label", values=value_col)
            .reindex(columns=LABEL_ORDER)
        )
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            table,
            annot=True,
            fmt=".2f",
            cmap="viridis",
            cbar_kws={"label": "dB re 1 µV²"},
            ax=ax,
        )
        ax.set(
            title=f"Subject-level {band_name.upper()} Integrated Power",
            xlabel="MI class",
            ylabel="Subject",
        )
        fig.tight_layout()
        save_figure(
            fig,
            output_dir / f"subject_variability_{band_name}_power.png",
            dpi,
        )

        diff_col = f"{value_col}_1test_minus_0train"
        diff_table = (
            session_diff
            .pivot(index="subject", columns="label", values=diff_col)
            .reindex(columns=LABEL_ORDER)
        )
        vmax = float(np.nanmax(np.abs(diff_table.to_numpy())))
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            diff_table,
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            center=0,
            vmin=-vmax,
            vmax=vmax,
            cbar_kws={"label": "1test − 0train (dB)"},
            ax=ax,
        )
        ax.set(
            title=(
                f"Within-subject Cross-session Change — "
                f"{band_name.upper()} Power"
            ),
            xlabel="MI class",
            ylabel="Subject",
        )
        fig.tight_layout()
        save_figure(
            fig,
            output_dir / f"cross_session_change_{band_name}_power.png",
            dpi,
        )


# ---------------------------------------------------------------------------
# Topographies
# ---------------------------------------------------------------------------

def has_valid_sensor_locations(info: mne.Info, channel_names: list[str]) -> bool:
    name_to_index = {name: idx for idx, name in enumerate(info["ch_names"])}
    for channel_name in channel_names:
        if channel_name not in name_to_index:
            return False
        loc = np.asarray(info["chs"][name_to_index[channel_name]]["loc"][:3])
        if not np.isfinite(loc).all() or np.allclose(loc, 0):
            return False
    return True


def prepare_topomap_info(
    epochs_info: mne.Info,
    channel_names: list[str],
    sfreq: float,
) -> tuple[mne.Info, str]:
    if (
        list(epochs_info["ch_names"]) == channel_names
        and has_valid_sensor_locations(epochs_info, channel_names)
    ):
        return epochs_info.copy(), "moabb_epochs_info"

    info = mne.create_info(
        ch_names=channel_names,
        sfreq=sfreq,
        ch_types=["eeg"] * len(channel_names),
    )
    montage = mne.channels.make_standard_montage("standard_1005")
    info.set_montage(montage, on_missing="raise")
    return info, "fallback_standard_1005"


def subject_equal_class_average(
    values: np.ndarray,
    df: pd.DataFrame,
    label: str,
) -> np.ndarray:
    subject_values = []
    for subject in sorted(df["subject"].unique()):
        mask = (
            (df["subject"].to_numpy() == subject)
            & (df["label"].to_numpy() == label)
        )
        subject_values.append(values[mask].mean(axis=0))
    return np.asarray(subject_values).mean(axis=0)


def subject_center(values_db: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    centered = np.empty_like(values_db, dtype=np.float64)
    subjects = df["subject"].to_numpy()
    for subject in sorted(df["subject"].unique()):
        mask = subjects == subject
        centered[mask] = values_db[mask] - values_db[mask].mean(axis=0)
    return centered


def plot_topomap_grid(
    output_path: Path,
    info: mne.Info,
    values_by_label: dict[str, np.ndarray],
    title: str,
    colorbar_label: str,
    cmap: str,
    dpi: int,
    symmetric: bool,
) -> None:
    all_values = np.concatenate(list(values_by_label.values()))
    if symmetric:
        limit = float(np.nanmax(np.abs(all_values)))
        vlim = (-limit, limit)
    else:
        vlim = (
            float(np.nanmin(all_values)),
            float(np.nanmax(all_values)),
        )

    fig, axes = plt.subplots(1, len(LABEL_ORDER), figsize=(16, 4.2))
    image = None
    for ax, label in zip(axes, LABEL_ORDER):
        image, _ = mne.viz.plot_topomap(
            values_by_label[label],
            info,
            axes=ax,
            show=False,
            contours=0,
            cmap=cmap,
            vlim=vlim,
        )
        ax.set_title(f"{label}\n→ {LABEL_TO_COMMAND[label]}")
    fig.suptitle(title, fontsize=14)
    colorbar = fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.72)
    colorbar.set_label(colorbar_label)
    fig.subplots_adjust(top=0.78, wspace=0.25, right=0.91)
    save_figure(fig, output_path, dpi)


def build_and_plot_topographies(
    output_dir: Path,
    db_uv2: dict[str, np.ndarray],
    df: pd.DataFrame,
    epochs_info: mne.Info,
    channel_names: list[str],
    sfreq: float,
    dpi: int,
) -> str:
    info, montage_source = prepare_topomap_info(
        epochs_info,
        channel_names,
        sfreq,
    )
    absolute_records: list[dict[str, Any]] = []
    centered_records: list[dict[str, Any]] = []

    for band_name, values_db in db_uv2.items():
        centered_db = subject_center(values_db, df)
        absolute_by_label: dict[str, np.ndarray] = {}
        centered_by_label: dict[str, np.ndarray] = {}
        for label in LABEL_ORDER:
            absolute = subject_equal_class_average(values_db, df, label)
            centered = subject_equal_class_average(centered_db, df, label)
            absolute_by_label[label] = absolute
            centered_by_label[label] = centered
            for channel, absolute_value, centered_value in zip(
                channel_names,
                absolute,
                centered,
            ):
                base = {
                    "band": band_name,
                    "label": label,
                    "command": LABEL_TO_COMMAND[label],
                    "channel": channel,
                }
                absolute_records.append({
                    **base,
                    "power_db_re_1_uv2": float(absolute_value),
                })
                centered_records.append({
                    **base,
                    "delta_db_from_subject_grand_mean": float(centered_value),
                })

        plot_topomap_grid(
            output_dir / f"topomap_{band_name}_absolute_subject_equal.png",
            info,
            absolute_by_label,
            (
                f"{band_name.upper()} Integrated Power by Class "
                "(equal weight per subject)"
            ),
            "Integrated band power (dB re 1 µV²)",
            "viridis",
            dpi,
            symmetric=False,
        )
        plot_topomap_grid(
            output_dir / f"topomap_{band_name}_subject_centered.png",
            info,
            centered_by_label,
            (
                f"{band_name.upper()} Within-subject Centered Power by Class "
                "(descriptive)"
            ),
            "Δ dB from each subject's grand mean",
            "RdBu_r",
            dpi,
            symmetric=True,
        )

    pd.DataFrame(absolute_records).to_csv(
        output_dir / "topomap_values_absolute.csv",
        index=False,
    )
    pd.DataFrame(centered_records).to_csv(
        output_dir / "topomap_values_subject_centered.csv",
        index=False,
    )
    return montage_source


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def save_manifest(
    output_dir: Path,
    upstream_path: Path,
    upstream: dict[str, Any] | None,
    X: np.ndarray,
    df: pd.DataFrame,
    signal_info: dict[str, Any],
    checks: pd.DataFrame,
    montage_source: str,
    args: argparse.Namespace,
) -> Path:
    script_path = Path(__file__).resolve()
    artifacts = sorted(
        path
        for path in output_dir.iterdir()
        if path.is_file() and path.name != "advanced_eda_manifest.json"
    )
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "descriptive_advanced_mi_eda_not_classification",
        "source_basic_eda": {
            "path": str(upstream_path),
            "available": upstream is not None,
            "sha256": sha256_file(upstream_path) if upstream_path.is_file() else None,
        },
        "dataset": {
            "moabb_class": "BNCI2014_001",
            "array_shape": list(X.shape),
            "subjects": sorted(int(v) for v in df["subject"].unique()),
            "sessions": sorted(df["session"].unique().tolist()),
            "labels": sorted(df["label"].unique().tolist()),
            "channel_names": signal_info["channel_names"],
            "sampling_frequency_hz": signal_info["sampling_frequency_hz"],
            "epoch_duration_seconds": signal_info["epoch_duration_seconds"],
        },
        "processing": {
            "moabb_paradigm": "MotorImagery",
            "n_classes": 4,
            "input_filter_hz": [MOABB_FMIN, MOABB_FMAX],
            "welch": {
                "fmin_hz": PSD_FMIN,
                "fmax_hz": PSD_FMAX,
                "n_fft": WELCH_N_FFT,
                "n_per_seg": WELCH_N_PER_SEG,
                "n_overlap": WELCH_N_OVERLAP,
                "average": "mean",
                "window": "hamming",
                "remove_dc": True,
                "frequency_resolution_hz": (
                    signal_info["sampling_frequency_hz"] / WELCH_N_FFT
                ),
                "segment_duration_seconds": (
                    WELCH_N_PER_SEG
                    / signal_info["sampling_frequency_hz"]
                ),
            },
            "bands_hz": {
                name: {
                    "lower_inclusive": lower,
                    "upper_inclusive_for_numerical_integration": upper,
                }
                for name, (lower, upper) in BANDS.items()
            },
            "bandpower_method": "trapezoidal_integration_of_welch_psd",
            "input_signal_unit": "V",
            "psd_reported_unit": "dB re 1 uV^2/Hz",
            "bandpower_reported_unit": "dB re 1 uV^2",
            "sensorimotor_channels": SENSORIMOTOR_CHANNELS,
            "primary_aggregation_unit": "subject",
            "topomap_subject_weighting": "equal_weight_per_subject",
            "topomap_montage_source": montage_source,
            "full_psd_arrays_saved": bool(args.save_psd_arrays),
            "figure_dpi": args.dpi,
        },
        "command_mapping": {
            "mapping": LABEL_TO_COMMAND,
            "status": "illustrative_not_clinically_validated",
            "note": (
                "The one-to-one mapping does not create an independent "
                "analysis unit; command-duplicated plots are intentionally omitted."
            ),
        },
        "validation": {
            "all_checks_passed": bool(checks["passed"].all()),
            "n_checks": int(len(checks)),
            "n_failed": int((~checks["passed"]).sum()),
            "strict_mode": bool(args.strict),
            "checks_file": "validation_checks.csv",
        },
        "interpretation_limits": [
            "All outputs are descriptive and are not classification results.",
            "Trial-wise tables are retained for traceability; primary comparisons use subject-level aggregates to avoid treating correlated trials as independent subjects.",
            "No inferential claim is made from topographies or band-power differences.",
            "Within-subject centered topographies show relative model-free power differences and are not causal neurophysiological evidence.",
            "Input epochs are already band-limited to 8-32 Hz; frequencies outside this range cannot be inferred from this analysis.",
            "The assistive command mapping is illustrative and not clinically validated.",
        ],
        "execution": {
            "command": sys.argv,
            "python": sys.version,
            "platform": platform.platform(),
            "package_versions": {
                name: package_version(name)
                for name in [
                    "moabb", "mne", "numpy", "pandas",
                    "matplotlib", "seaborn",
                ]
            },
            "git": git_provenance(script_path.parent),
            "script": script_path.name,
            "script_sha256": sha256_file(script_path),
        },
        "artifact_sha256": {
            path.name: sha256_file(path) for path in artifacts
        },
    }
    path = output_dir / "advanced_eda_manifest.json"
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    upstream_path = args.basic_eda_manifest.resolve()
    ensure_dir(output_dir)

    upstream = load_upstream_manifest(upstream_path, strict=args.strict)
    X, y, df, epochs_info, signal_info = load_data()
    checks = validate_loaded_data(
        X,
        y,
        df,
        signal_info,
        upstream,
        strict=args.strict,
    )
    checks.to_csv(output_dir / "validation_checks.csv", index=False)
    print_dataset_summary(X, df, signal_info)
    save_dataset_tables(output_dir, X, df, signal_info)

    psds_v2_hz, freqs = compute_psd(
        X,
        signal_info["sampling_frequency_hz"],
    )
    pd.DataFrame({"frequency_hz": freqs}).to_csv(
        output_dir / "psd_frequency_bins.csv",
        index=False,
    )
    if args.save_psd_arrays:
        np.save(
            output_dir / "welch_psd_v2_per_hz.npy",
            psds_v2_hz.astype(np.float32),
        )
        np.save(
            output_dir / "welch_psd_frequencies_hz.npy",
            freqs.astype(np.float32),
        )

    linear_uv2, db_uv2 = compute_channel_bandpower(psds_v2_hz, freqs)
    _, subject_class, session_diff = build_bandpower_tables(
        output_dir,
        df,
        signal_info["channel_names"],
        linear_uv2,
        db_uv2,
    )
    plot_mean_psd(
        output_dir,
        psds_v2_hz,
        freqs,
        df,
        signal_info["channel_names"],
        args.dpi,
    )
    plot_subject_level_bandpower(output_dir, subject_class, args.dpi)
    plot_subject_and_session_variability(
        output_dir,
        subject_class,
        session_diff,
        args.dpi,
    )
    montage_source = build_and_plot_topographies(
        output_dir,
        db_uv2,
        df,
        epochs_info,
        signal_info["channel_names"],
        signal_info["sampling_frequency_hz"],
        args.dpi,
    )
    manifest_path = save_manifest(
        output_dir,
        upstream_path,
        upstream,
        X,
        df,
        signal_info,
        checks,
        montage_source,
        args,
    )

    n_passed = int(checks["passed"].sum())
    print("\nAdvanced MI EDA completed")
    print(f"  X shape: {X.shape}")
    print(f"  structural/provenance checks passed: {n_passed}/{len(checks)}")
    print(f"  montage source: {montage_source}")
    print(f"  output directory: {output_dir}")
    print(f"  manifest: {manifest_path}")
    print(
        "  interpretation: descriptive subject-level spectral analysis; "
        "not a classification result"
    )


if __name__ == "__main__":
    main()
