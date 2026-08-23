

# ======================================================================
# 2-BASIC EXPLORATORY DATA ANALYSIS FOR BCI COMPETITION IV-2a
# ======================================================================
# Project:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# Questo script esegue una exploratory data analysis di base sul dataset
# BCI Competition IV Dataset 2a, accessibile tramite MOABB come BNCI2014_001.
#
# Obiettivi:
# 1. verificare shape del dataset e metadata principali;
# 2. controllare distribuzione di classi, soggetti, sessioni e comandi;
# 3. salvare tabelle CSV riutilizzabili nel report;
# 4. generare figure base per class balance, session balance e subject balance;
# 5. visualizzare esempi di trial EEG su canali sensorimotori;
# 6. produrre statistiche semplici sul segnale.
#
# Nota metodologica:
# I dati caricati con MOABB MotorImagery sono epoche EEG del paradigma MI,
# non continuous raw EEG. Il paradigma viene esplicitato con n_classes=4,
# fmin=8 Hz e fmax=32 Hz, coerentemente con l'inventario dello script 1.
# L'allineamento con il preprocessing modellistico sarà verificato nello
# script 4 e non viene assunto in questa EDA descrittiva.
#
# Output:
#   results_new/eda_basic/
#
# Uso:
#   python 2-eda_dataset.py --strict
# ======================================================================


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
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery


# ----------------------------------------------------------------------
# CONFIGURAZIONE
# ----------------------------------------------------------------------

SFREQ = 250.0

# Parametri espliciti del paradigma MOABB usato anche nella pipeline.
MOABB_FMIN = 8.0
MOABB_FMAX = 32.0

DEFAULT_OUTPUT_DIR = Path("results_new") / "eda_basic"
DEFAULT_INVENTORY_MANIFEST = (
    Path("results_new")
    / "dataset_inventory"
    / "bnci2014_001"
    / "dataset_manifest.json"
)
DEFAULT_DPI = 300

LABEL_TO_INT = {
    "left_hand": 0,
    "right_hand": 1,
    "feet": 2,
    "tongue": 3,
}

INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}

LABEL_TO_COMMAND = {
    "left_hand": "LEFT",
    "right_hand": "RIGHT",
    "feet": "STOP",
    "tongue": "CONFIRM",
}

CHANNEL_NAMES_2A = np.array([
    "Fz",
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
])

SENSORIMOTOR_CHANNELS = ["C3", "Cz", "C4", "CP3", "CP4"]


# ----------------------------------------------------------------------
# UTILITY
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run descriptive MI EEG analysis on BNCI2014_001 and save "
            "traceable tables and figures."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--inventory-manifest",
        type=Path,
        default=DEFAULT_INVENTORY_MANIFEST,
        help=(
            "Manifest produced by 1-Dataset.py "
            f"(default: {DEFAULT_INVENTORY_MANIFEST})."
        ),
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help=f"Figure resolution (default: {DEFAULT_DPI}).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if the upstream inventory or the loaded dataset is inconsistent.",
    )
    return parser.parse_args()


def validate_cli_args(args: argparse.Namespace) -> None:
    if args.dpi <= 0:
        raise ValueError("--dpi must be greater than zero.")


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def channel_name_to_index(channel_name: str) -> int:
    matches = np.where(CHANNEL_NAMES_2A == channel_name)[0]

    if len(matches) == 0:
        raise ValueError(
            f"Channel {channel_name} not found in CHANNEL_NAMES_2A."
        )

    return int(matches[0])


def save_table(df: pd.DataFrame, filename: str, output_dir: Path) -> None:
    df.to_csv(output_dir / filename, index=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(package_name: str) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "not-installed"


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

    commit = run_git("rev-parse", "HEAD")
    status = run_git("status", "--porcelain")
    return {
        "commit": commit,
        "working_tree_dirty": None if status is None else bool(status),
    }


def load_inventory_manifest(path: Path, strict: bool) -> dict[str, Any] | None:
    if not path.is_file():
        message = f"Upstream inventory manifest not found: {path}"
        if strict:
            raise FileNotFoundError(message)
        print(f"WARNING: {message}")
        return None

    manifest = json.loads(path.read_text(encoding="utf-8"))
    inventory_passed = bool(
        manifest.get("validation", {}).get("all_checks_passed", False)
    )
    if strict and not inventory_passed:
        raise ValueError(
            "The upstream inventory manifest does not report a passed validation."
        )
    return manifest


# ----------------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------------

def load_data() -> tuple[np.ndarray, np.ndarray, pd.DataFrame, dict[str, Any]]:
    """
    Load BNCI2014_001 through the MOABB MotorImagery paradigm.

    Returns
    -------
    X : np.ndarray
        EEG epochs with shape (n_trials, n_channels, n_samples).
    y : np.ndarray
        Text labels.
    df : pd.DataFrame
        Metadata with added label, label_id, and command columns.
    """

    print("Loading BNCI2014_001 with MOABB MotorImagery paradigm...")

    dataset = BNCI2014_001()

    paradigm = MotorImagery(
        n_classes=4,
        fmin=MOABB_FMIN,
        fmax=MOABB_FMAX,
    )

    epochs, y, metadata = paradigm.get_data(
        dataset=dataset,
        return_epochs=True,
    )
    X = epochs.get_data()

    df = metadata.copy()
    df["label"] = y
    df["label_id"] = df["label"].map(LABEL_TO_INT)
    df["command"] = df["label"].map(LABEL_TO_COMMAND)

    if df["label_id"].isna().any():
        unknown = sorted(df.loc[df["label_id"].isna(), "label"].unique())
        raise ValueError(f"Unknown labels found: {unknown}")

    df["label_id"] = df["label_id"].astype(int)

    signal_info = {
        "sampling_frequency_hz": float(epochs.info["sfreq"]),
        "channel_names": list(epochs.ch_names),
        "signal_unit": "V",
    }

    print("Dataset loaded successfully.")

    return X, np.asarray(y), df, signal_info


def validate_loaded_data(
    X: np.ndarray,
    df: pd.DataFrame,
    signal_info: dict[str, Any],
    inventory_manifest: dict[str, Any] | None,
) -> pd.DataFrame:
    checks: list[dict[str, Any]] = []

    def add_check(name: str, expected: Any, observed: Any) -> None:
        checks.append(
            {
                "check": name,
                "expected": json.dumps(expected, sort_keys=True),
                "observed": json.dumps(observed, sort_keys=True),
                "passed": observed == expected,
            }
        )

    add_check("array_shape", [5184, 22, 1001], list(X.shape))
    add_check("sampling_frequency_hz", SFREQ, signal_info["sampling_frequency_hz"])
    add_check("channel_order", CHANNEL_NAMES_2A.tolist(), signal_info["channel_names"])
    add_check("subject_ids", list(range(1, 10)), sorted(df["subject"].unique().tolist()))
    add_check(
        "session_ids",
        ["0train", "1test"],
        sorted(df["session"].astype(str).unique().tolist()),
    )
    add_check(
        "class_labels",
        sorted(LABEL_TO_INT),
        sorted(df["label"].astype(str).unique().tolist()),
    )

    if inventory_manifest is not None:
        inventory_array = inventory_manifest.get("array", {})
        inventory_processing = inventory_manifest.get("moabb_processing", {})
        add_check("inventory_shape", inventory_array.get("shape"), list(X.shape))
        add_check(
            "inventory_sampling_frequency_hz",
            inventory_array.get("sampling_frequency_hz"),
            signal_info["sampling_frequency_hz"],
        )
        add_check(
            "inventory_channel_order",
            inventory_array.get("channel_names"),
            signal_info["channel_names"],
        )
        add_check(
            "inventory_fmin_hz",
            inventory_processing.get("fmin_hz"),
            MOABB_FMIN,
        )
        add_check(
            "inventory_fmax_hz",
            inventory_processing.get("fmax_hz"),
            MOABB_FMAX,
        )

    return pd.DataFrame(checks)


# ----------------------------------------------------------------------
# BASIC INFO
# ----------------------------------------------------------------------

def print_basic_info(
    X: np.ndarray,
    df: pd.DataFrame,
    signal_info: dict[str, Any],
) -> None:
    print("\n" + "=" * 70)
    print("BASIC DATASET INFORMATION")
    print("=" * 70)

    print("X shape:", X.shape)
    print("Number of trials:", X.shape[0])
    print("Number of channels:", X.shape[1])
    print("Number of samples per trial:", X.shape[2])
    sfreq = signal_info["sampling_frequency_hz"]
    print("Sampling frequency:", sfreq)
    print("Epoch duration:", (X.shape[2] - 1) / sfreq, "s")
    print("Signal unit returned by MOABB/MNE: V")
    print("Display/statistics unit used by this EDA: microvolts (uV)")

    print("\nUnique labels:", sorted(df["label"].unique()))
    print("Unique commands:", sorted(df["command"].unique()))
    print("Subjects:", df["subject"].nunique())
    print("Sessions:", df["session"].nunique())
    print("Runs:", df["run"].nunique())

    print("\nTrials per class:")
    print(df["label"].value_counts().sort_index())

    print("\nTrials per command:")
    print(df["command"].value_counts().sort_index())

    print("\nTrials per session:")
    print(df["session"].value_counts().sort_index())

    print("\nTrials per subject:")
    print(df["subject"].value_counts().sort_index())

    print("\nTrials per subject and session:")
    print(pd.crosstab(df["subject"], df["session"]))

    print("\nTrials per class and session:")
    print(pd.crosstab(df["label"], df["session"]))


def save_basic_tables(
    X: np.ndarray,
    df: pd.DataFrame,
    signal_info: dict[str, Any],
    output_dir: Path,
) -> None:
    """
    Save count tables useful for the report.
    """

    class_counts = df["label"].value_counts().sort_index().to_frame("n_trials")
    command_counts = df["command"].value_counts().sort_index().to_frame("n_trials")
    session_counts = df["session"].value_counts().sort_index().to_frame("n_trials")
    subject_counts = df["subject"].value_counts().sort_index().to_frame("n_trials")

    class_session = pd.crosstab(df["label"], df["session"])
    command_session = pd.crosstab(df["command"], df["session"])
    subject_session = pd.crosstab(df["subject"], df["session"])
    class_subject = pd.crosstab(df["label"], df["subject"])

    save_table(class_counts, "class_counts.csv", output_dir)
    save_table(command_counts, "command_counts.csv", output_dir)
    save_table(session_counts, "session_counts.csv", output_dir)
    save_table(subject_counts, "subject_counts.csv", output_dir)
    save_table(class_session, "class_session_table.csv", output_dir)
    save_table(command_session, "command_session_table.csv", output_dir)
    save_table(subject_session, "subject_session_table.csv", output_dir)
    save_table(class_subject, "class_subject_table.csv", output_dir)

    overview = pd.DataFrame([{
        "n_trials": len(df),
        "n_subjects": df["subject"].nunique(),
        "n_sessions": df["session"].nunique(),
        "n_runs": df["run"].nunique(),
        "n_classes": df["label"].nunique(),
        "n_commands": df["command"].nunique(),
        "sfreq": signal_info["sampling_frequency_hz"],
        "epoch_duration_seconds": (
            (X.shape[2] - 1) / signal_info["sampling_frequency_hz"]
        ),
        "signal_unit_input": "V",
        "signal_unit_display": "uV",
        "moabb_fmin": MOABB_FMIN,
        "moabb_fmax": MOABB_FMAX,
    }])

    overview.to_csv(output_dir / "dataset_overview.csv", index=False)


# ----------------------------------------------------------------------
# SIGNAL STATISTICS
# ----------------------------------------------------------------------

def compute_signal_statistics(
    X: np.ndarray,
    df: pd.DataFrame,
    output_dir: Path,
) -> None:
    """
    Compute global and class-wise signal statistics.
    """

    print("\n" + "=" * 70)
    print("SIGNAL STATISTICS")
    print("=" * 70)

    volts_to_microvolts = 1e6
    global_stats = {
        "group": "global",
        "label": "all",
        "command": "all",
        "unit": "uV",
        "mean_uv": float(X.mean() * volts_to_microvolts),
        "std_uv": float(X.std() * volts_to_microvolts),
        "min_uv": float(X.min() * volts_to_microvolts),
        "max_uv": float(X.max() * volts_to_microvolts),
        "median_abs_uv": float(np.median(np.abs(X)) * volts_to_microvolts),
        "mean_abs_uv": float(np.mean(np.abs(X)) * volts_to_microvolts),
        "rms_uv": float(np.sqrt(np.mean(X ** 2)) * volts_to_microvolts),
    }

    print(f"Global mean: {global_stats['mean_uv']:.6f} uV")
    print(f"Global std:  {global_stats['std_uv']:.6f} uV")
    print(f"Global min:  {global_stats['min_uv']:.6f} uV")
    print(f"Global max:  {global_stats['max_uv']:.6f} uV")

    rows = [global_stats]

    for label in sorted(df["label"].unique()):
        mask = df["label"].values == label
        X_label = X[mask]
        command = LABEL_TO_COMMAND[label]

        stats = {
            "group": "class",
            "label": label,
            "command": command,
            "unit": "uV",
            "mean_uv": float(X_label.mean() * volts_to_microvolts),
            "std_uv": float(X_label.std() * volts_to_microvolts),
            "min_uv": float(X_label.min() * volts_to_microvolts),
            "max_uv": float(X_label.max() * volts_to_microvolts),
            "median_abs_uv": float(
                np.median(np.abs(X_label)) * volts_to_microvolts
            ),
            "mean_abs_uv": float(
                np.mean(np.abs(X_label)) * volts_to_microvolts
            ),
            "rms_uv": float(
                np.sqrt(np.mean(X_label ** 2)) * volts_to_microvolts
            ),
        }

        rows.append(stats)

        print(f"\nLabel: {label} -> {command}")
        print(f"  Mean:       {stats['mean_uv']:.6f} uV")
        print(f"  Std:        {stats['std_uv']:.6f} uV")
        print(f"  Min:        {stats['min_uv']:.6f} uV")
        print(f"  Max:        {stats['max_uv']:.6f} uV")
        print(f"  Mean abs:   {stats['mean_abs_uv']:.6f} uV")
        print(f"  RMS:        {stats['rms_uv']:.6f} uV")

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(output_dir / "signal_statistics.csv", index=False)


def compute_trial_amplitude_summary(
    X: np.ndarray,
    df: pd.DataFrame,
    output_dir: Path,
) -> pd.DataFrame:
    """
    Compute simple trial-level amplitude summaries.
    """

    amp_df = pd.DataFrame({
        "subject": df["subject"].values,
        "session": df["session"].astype(str).values,
        "run": df["run"].astype(str).values,
        "label": df["label"].values,
        "command": df["command"].values,
        "amplitude_unit": "uV",
        "mean_abs_amplitude_uv": np.mean(np.abs(X), axis=(1, 2)) * 1e6,
        "rms_amplitude_uv": np.sqrt(np.mean(X ** 2, axis=(1, 2))) * 1e6,
        "std_amplitude_uv": np.std(X, axis=(1, 2)) * 1e6,
    })

    amp_df.to_csv(output_dir / "trial_amplitude_summary.csv", index=False)

    return amp_df


# ----------------------------------------------------------------------
# PLOTS: DISTRIBUTIONS
# ----------------------------------------------------------------------

def plot_distributions(df: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    sns.set_theme(style="whitegrid")

    # Class distribution.
    plt.figure(figsize=(8, 5))
    order = sorted(df["label"].unique())
    sns.countplot(data=df, x="label", order=order)
    plt.title("Distribution of Motor Imagery Classes")
    plt.xlabel("MI class")
    plt.ylabel("Number of trials")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_dir / "class_distribution.png", dpi=dpi)
    plt.close()

    # Command distribution.
    plt.figure(figsize=(8, 5))
    command_order = ["LEFT", "RIGHT", "STOP", "CONFIRM"]
    sns.countplot(data=df, x="command", order=command_order)
    plt.title("Distribution of Assistive Commands")
    plt.xlabel("Assistive command")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(output_dir / "command_distribution.png", dpi=dpi)
    plt.close()

    # Session distribution.
    plt.figure(figsize=(6, 4))
    session_order = sorted(df["session"].astype(str).unique())
    sns.countplot(data=df, x="session", order=session_order)
    plt.title("Distribution of Sessions")
    plt.xlabel("Session")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(output_dir / "session_distribution.png", dpi=dpi)
    plt.close()

    # Subject distribution.
    plt.figure(figsize=(10, 5))
    subject_order = sorted(df["subject"].unique())
    sns.countplot(data=df, x="subject", order=subject_order)
    plt.title("Trials per Subject")
    plt.xlabel("Subject")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(output_dir / "subject_distribution.png", dpi=dpi)
    plt.close()

    # Class x session.
    class_session = pd.crosstab(df["label"], df["session"])
    plt.figure(figsize=(7, 5))
    sns.heatmap(class_session, annot=True, fmt="d", cmap="Blues")
    plt.title("Class vs Session")
    plt.xlabel("Session")
    plt.ylabel("MI class")
    plt.tight_layout()
    plt.savefig(output_dir / "class_vs_session_heatmap.png", dpi=dpi)
    plt.close()

    # Command x session.
    command_session = pd.crosstab(df["command"], df["session"])
    plt.figure(figsize=(7, 5))
    sns.heatmap(command_session, annot=True, fmt="d", cmap="Blues")
    plt.title("Command vs Session")
    plt.xlabel("Session")
    plt.ylabel("Assistive command")
    plt.tight_layout()
    plt.savefig(output_dir / "command_vs_session_heatmap.png", dpi=dpi)
    plt.close()

    # Subject x session.
    subject_session = pd.crosstab(df["subject"], df["session"])
    plt.figure(figsize=(7, 6))
    sns.heatmap(subject_session, annot=True, fmt="d", cmap="Greens")
    plt.title("Subject vs Session")
    plt.xlabel("Session")
    plt.ylabel("Subject")
    plt.tight_layout()
    plt.savefig(output_dir / "subject_vs_session_heatmap.png", dpi=dpi)
    plt.close()


# ----------------------------------------------------------------------
# PLOTS: SIGNAL VISUALIZATION
# ----------------------------------------------------------------------

def plot_example_trials(
    X: np.ndarray,
    df: pd.DataFrame,
    output_dir: Path,
    dpi: int,
    channel_names: list[str] | None = None,
    n_examples: int = 1,
) -> pd.DataFrame:
    """
    Plot example trials for each class using sensorimotor channels.
    """

    if channel_names is None:
        channel_names = SENSORIMOTOR_CHANNELS

    ch_indices = [channel_name_to_index(ch) for ch in channel_names]
    time = np.arange(X.shape[2]) / SFREQ
    selected_rows: list[dict[str, Any]] = []

    for label in sorted(df["label"].unique()):
        label_indices = np.where(df["label"].values == label)[0][:n_examples]
        command = LABEL_TO_COMMAND[label]

        for example_idx, trial_idx in enumerate(label_indices):
            trial = X[trial_idx]

            selected = trial[ch_indices, :] * 1e6
            offset = max(float(np.std(selected)) * 6.0, 1e-12)

            selected_rows.append(
                {
                    "trial_index": int(trial_idx),
                    "subject": int(df.iloc[trial_idx]["subject"]),
                    "session": str(df.iloc[trial_idx]["session"]),
                    "run": str(df.iloc[trial_idx]["run"]),
                    "label": label,
                    "command": command,
                    "selection_rule": "first_trial_in_moabb_order",
                }
            )

            plt.figure(figsize=(12, 7))

            for plot_idx, ch_idx in enumerate(ch_indices):
                ch_name = CHANNEL_NAMES_2A[ch_idx]
                plt.plot(
                    time,
                    trial[ch_idx] * 1e6 + plot_idx * offset,
                    label=ch_name,
                )

            plt.title(f"Example EEG Trial - {label} -> {command}")
            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude with vertical offset (uV)")
            plt.legend(loc="upper right")
            plt.tight_layout()
            plt.savefig(
                output_dir / f"example_trial_{label}_{command}_{example_idx}.png",
                dpi=dpi,
            )
            plt.close()

    selected_df = pd.DataFrame(selected_rows)
    selected_df.to_csv(output_dir / "example_trial_selection.csv", index=False)
    return selected_df


def plot_mean_signal_per_class(
    X: np.ndarray,
    df: pd.DataFrame,
    channel_name: str,
    output_dir: Path,
    dpi: int,
) -> None:
    """
    Plot class-wise average time-domain signal for one channel.
    """

    channel_idx = channel_name_to_index(channel_name)
    time = np.arange(X.shape[2]) / SFREQ

    plt.figure(figsize=(10, 6))

    for label in sorted(df["label"].unique()):
        mask = df["label"].values == label
        mean_signal = X[mask, channel_idx, :].mean(axis=0) * 1e6
        command = LABEL_TO_COMMAND[label]
        plt.plot(time, mean_signal, label=f"{label} -> {command}")

    plt.title(f"Mean Signal by Class - Channel {channel_name}")
    plt.xlabel("Time (s)")
    plt.ylabel("Mean amplitude (uV)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f"mean_signal_by_class_{channel_name}.png", dpi=dpi)
    plt.close()


def plot_trial_amplitude_boxplots(
    amp_df: pd.DataFrame,
    output_dir: Path,
    dpi: int,
) -> None:
    """
    Plot trial-level amplitude summaries by class and command.
    """

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=amp_df, x="label", y="mean_abs_amplitude_uv")
    plt.title("Mean Absolute Amplitude per Trial by MI Class")
    plt.xlabel("MI class")
    plt.ylabel("Mean absolute amplitude (uV)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_dir / "mean_abs_amplitude_boxplot_by_class.png", dpi=dpi)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=amp_df, x="command", y="mean_abs_amplitude_uv")
    plt.title("Mean Absolute Amplitude per Trial by Assistive Command")
    plt.xlabel("Assistive command")
    plt.ylabel("Mean absolute amplitude (uV)")
    plt.tight_layout()
    plt.savefig(output_dir / "mean_abs_amplitude_boxplot_by_command.png", dpi=dpi)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=amp_df, x="label", y="rms_amplitude_uv")
    plt.title("RMS Amplitude per Trial by MI Class")
    plt.xlabel("MI class")
    plt.ylabel("RMS amplitude (uV)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_dir / "rms_amplitude_boxplot_by_class.png", dpi=dpi)
    plt.close()


# ----------------------------------------------------------------------
# PROVENANCE MANIFEST
# ----------------------------------------------------------------------

def save_eda_manifest(
    output_dir: Path,
    inventory_manifest_path: Path,
    inventory_manifest: dict[str, Any] | None,
    X: np.ndarray,
    df: pd.DataFrame,
    signal_info: dict[str, Any],
    checks: pd.DataFrame,
    dpi: int,
) -> Path:
    script_path = Path(__file__).resolve()
    artifact_paths = sorted(
        path
        for path in output_dir.iterdir()
        if path.is_file() and path.name != "eda_manifest.json"
    )

    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "descriptive_mi_eeg_eda_not_classification",
        "source_inventory": {
            "path": str(inventory_manifest_path.resolve()),
            "available": inventory_manifest is not None,
            "sha256": (
                sha256_file(inventory_manifest_path)
                if inventory_manifest_path.is_file()
                else None
            ),
        },
        "dataset": {
            "moabb_class": "BNCI2014_001",
            "array_shape": list(X.shape),
            "subjects": sorted(int(value) for value in df["subject"].unique()),
            "sessions": sorted(df["session"].astype(str).unique().tolist()),
            "labels": sorted(df["label"].astype(str).unique().tolist()),
            "channel_names": signal_info["channel_names"],
            "sampling_frequency_hz": signal_info["sampling_frequency_hz"],
            "epoch_duration_seconds": (
                (X.shape[2] - 1) / signal_info["sampling_frequency_hz"]
            ),
        },
        "processing": {
            "moabb_paradigm": "MotorImagery",
            "n_classes": 4,
            "fmin_hz": MOABB_FMIN,
            "fmax_hz": MOABB_FMAX,
            "baseline_correction": None,
            "input_signal_unit": "V",
            "reported_amplitude_unit": "uV",
            "figure_dpi": dpi,
        },
        "command_mapping": {
            "mapping": LABEL_TO_COMMAND,
            "status": "illustrative_not_clinically_validated",
        },
        "example_selection": {
            "rule": "first_trial_in_moabb_order_per_class",
            "provenance_file": "example_trial_selection.csv",
        },
        "validation": {
            "all_checks_passed": bool(checks["passed"].all()),
            "n_checks": int(len(checks)),
            "n_failed": int((~checks["passed"]).sum()),
        },
        "interpretation_limits": [
            "Outputs are descriptive and are not classification results.",
            "Class-wise mean traces may attenuate non-phase-locked activity.",
            "The command mapping is illustrative and not clinically validated.",
        ],
        "execution": {
            "command": sys.argv,
            "python": sys.version,
            "platform": platform.platform(),
            "package_versions": {
                "moabb": package_version("moabb"),
                "mne": package_version("mne"),
                "numpy": package_version("numpy"),
                "pandas": package_version("pandas"),
                "matplotlib": package_version("matplotlib"),
                "seaborn": package_version("seaborn"),
            },
            "git": git_provenance(script_path.parent),
            "script": script_path.name,
            "script_sha256": sha256_file(script_path),
        },
        "artifact_sha256": {
            path.name: sha256_file(path) for path in artifact_paths
        },
    }

    manifest_path = output_dir / "eda_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    validate_cli_args(args)
    ensure_dir(args.output_dir)

    inventory_manifest = load_inventory_manifest(
        args.inventory_manifest,
        strict=args.strict,
    )

    X, _, df, signal_info = load_data()
    checks = validate_loaded_data(X, df, signal_info, inventory_manifest)
    checks.to_csv(args.output_dir / "eda_validation_checks.csv", index=False)

    failed_checks = checks.loc[~checks["passed"]]
    if args.strict and not failed_checks.empty:
        print("\nEDA validation failed:")
        print(failed_checks.to_string(index=False))
        raise SystemExit(2)

    print_basic_info(X, df, signal_info)
    save_basic_tables(X, df, signal_info, args.output_dir)

    compute_signal_statistics(X, df, args.output_dir)
    amp_df = compute_trial_amplitude_summary(X, df, args.output_dir)

    plot_distributions(df, args.output_dir, args.dpi)
    plot_example_trials(
        X,
        df,
        output_dir=args.output_dir,
        dpi=args.dpi,
        channel_names=SENSORIMOTOR_CHANNELS,
        n_examples=1,
    )

    for channel_name in ["C3", "Cz", "C4"]:
        plot_mean_signal_per_class(
            X,
            df,
            channel_name=channel_name,
            output_dir=args.output_dir,
            dpi=args.dpi,
        )

    plot_trial_amplitude_boxplots(amp_df, args.output_dir, args.dpi)

    manifest_path = save_eda_manifest(
        output_dir=args.output_dir,
        inventory_manifest_path=args.inventory_manifest,
        inventory_manifest=inventory_manifest,
        X=X,
        df=df,
        signal_info=signal_info,
        checks=checks,
        dpi=args.dpi,
    )

    print("\nSaved EDA outputs:")
    print(f"- {args.output_dir.resolve()}")
    print(f"Validation checks passed: {int(checks['passed'].sum())}/{len(checks)}")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
