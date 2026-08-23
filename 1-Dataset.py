"""Inventory and provenance audit for BCI Competition IV Dataset 2a.

This script is the first reproducibility checkpoint of the project. It loads
``BNCI2014_001`` through an explicit MOABB ``MotorImagery`` configuration,
checks the expected dataset structure, and saves machine-readable metadata.

It intentionally does not create train/test splits and does not fit any
train-dependent transformation. Those operations belong to script 4.

Default output directory
------------------------
``results/dataset_inventory/bnci2014_001/``

Examples
--------
Run the complete inventory::

    python 1-Dataset.py

Inspect only two subjects::

    python 1-Dataset.py --subjects 1 2

Fail with a non-zero exit code if an expected property is not observed::

    python 1-Dataset.py --strict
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

import numpy as np
import pandas as pd
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery


# ---------------------------------------------------------------------------
# Project-level constants
# ---------------------------------------------------------------------------

SFREQ_HZ = 250.0
MOABB_FMIN_HZ = 8.0
MOABB_FMAX_HZ = 32.0
N_CLASSES = 4

EXPECTED_SUBJECTS = tuple(range(1, 10))
EXPECTED_SESSIONS = ("0train", "1test")
EXPECTED_LABELS = ("left_hand", "right_hand", "feet", "tongue")
EXPECTED_N_CHANNELS = 22
EXPECTED_N_SAMPLES = 1001
EXPECTED_RUNS_PER_SESSION = 6
EXPECTED_TRIALS_PER_SUBJECT_SESSION = 288

EXPECTED_CHANNEL_NAMES = (
    "Fz",
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
)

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

DEFAULT_OUTPUT_DIR = Path("results") / "dataset_inventory" / "bnci2014_001"


# ---------------------------------------------------------------------------
# CLI and provenance helpers
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Load BNCI2014_001 through MOABB, validate its expected structure, "
            "and save a reproducible dataset inventory."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--subjects",
        type=int,
        nargs="+",
        default=None,
        help="Optional subject IDs to load. By default, all nine subjects are used.",
    )
    parser.add_argument(
        "--fmin",
        type=float,
        default=MOABB_FMIN_HZ,
        help=f"MOABB lower band-pass edge in Hz (default: {MOABB_FMIN_HZ}).",
    )
    parser.add_argument(
        "--fmax",
        type=float,
        default=MOABB_FMAX_HZ,
        help=f"MOABB upper band-pass edge in Hz (default: {MOABB_FMAX_HZ}).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with status 2 if any structural validation check fails.",
    )
    return parser.parse_args()


def validate_cli_args(args: argparse.Namespace) -> None:
    if args.fmin <= 0:
        raise ValueError("--fmin must be greater than zero.")
    if args.fmax <= args.fmin:
        raise ValueError("--fmax must be greater than --fmin.")
    if args.fmax >= SFREQ_HZ / 2:
        raise ValueError("--fmax must be below the Nyquist frequency (125 Hz).")
    if args.subjects is not None and len(args.subjects) != len(set(args.subjects)):
        raise ValueError("--subjects contains duplicate IDs.")


def package_version(package_name: str) -> str:
    try:
        return version(package_name)
    except PackageNotFoundError:
        return "not-installed"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_provenance(repository_dir: Path) -> dict[str, Any]:
    """Return the local Git revision when the script is run inside the repo."""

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


def json_ready(value: Any) -> Any:
    """Convert common NumPy/Pandas values to JSON-compatible Python values."""

    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if pd.isna(value):
        return None
    return value


# ---------------------------------------------------------------------------
# Dataset loading and validation
# ---------------------------------------------------------------------------

def load_dataset(
    subjects: list[int],
    fmin: float,
    fmax: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    dict[str, Any],
    BNCI2014_001,
    MotorImagery,
]:
    dataset = BNCI2014_001()
    paradigm = MotorImagery(
        n_classes=N_CLASSES,
        fmin=fmin,
        fmax=fmax,
    )

    epochs, y, metadata = paradigm.get_data(
        dataset=dataset,
        subjects=subjects,
        return_epochs=True,
    )
    X = epochs.get_data()

    if not isinstance(X, np.ndarray) or X.ndim != 3:
        raise TypeError(
            "Expected X to be a 3-D NumPy array with shape "
            "(trials, channels, samples)."
        )
    if len(X) != len(y) or len(y) != len(metadata):
        raise ValueError(
            "Inconsistent lengths among EEG epochs, labels, and metadata: "
            f"{len(X)}, {len(y)}, {len(metadata)}."
        )

    required_columns = {"subject", "session", "run"}
    missing_columns = required_columns.difference(metadata.columns)
    if missing_columns:
        raise KeyError(f"Missing required MOABB metadata columns: {sorted(missing_columns)}")

    trial_metadata = metadata.reset_index(drop=True).copy()
    trial_metadata.insert(0, "trial_index", np.arange(len(trial_metadata)))
    trial_metadata["label"] = np.asarray(y, dtype=str)
    trial_metadata["label_id"] = trial_metadata["label"].map(LABEL_TO_INT)
    trial_metadata["command"] = trial_metadata["label"].map(LABEL_TO_COMMAND)

    unknown_labels = sorted(
        trial_metadata.loc[trial_metadata["label_id"].isna(), "label"].unique()
    )
    if unknown_labels:
        raise ValueError(f"Unknown labels returned by MOABB: {unknown_labels}")
    trial_metadata["label_id"] = trial_metadata["label_id"].astype(int)

    signal_info = {
        "sampling_frequency_hz": float(epochs.info["sfreq"]),
        "channel_names": list(epochs.ch_names),
    }

    return X, np.asarray(y), trial_metadata, signal_info, dataset, paradigm


def build_validation_checks(
    X: np.ndarray,
    metadata: pd.DataFrame,
    signal_info: dict[str, Any],
    available_subjects: list[int],
    selected_subjects: list[int],
) -> pd.DataFrame:
    n_subjects = len(selected_subjects)
    expected_trials = n_subjects * len(EXPECTED_SESSIONS) * EXPECTED_TRIALS_PER_SUBJECT_SESSION
    expected_class_count = expected_trials // len(EXPECTED_LABELS)
    expected_session_count = n_subjects * EXPECTED_TRIALS_PER_SUBJECT_SESSION

    observed_subjects = sorted(int(value) for value in metadata["subject"].unique())
    observed_sessions = sorted(metadata["session"].astype(str).unique().tolist())
    observed_labels = sorted(metadata["label"].astype(str).unique().tolist())

    class_counts = {
        str(key): int(value)
        for key, value in metadata["label"].value_counts().sort_index().items()
    }
    session_counts = {
        str(key): int(value)
        for key, value in metadata["session"].astype(str).value_counts().sort_index().items()
    }
    subject_counts = {
        str(int(key)): int(value)
        for key, value in metadata["subject"].value_counts().sort_index().items()
    }
    subject_session_counts = pd.crosstab(metadata["subject"], metadata["session"])
    runs_per_subject_session = metadata.groupby(["subject", "session"])["run"].nunique()
    trials_per_subject_session_class = metadata.groupby(
        ["subject", "session", "label"]
    ).size()

    checks: list[dict[str, Any]] = []

    def add_check(name: str, expected: Any, observed: Any) -> None:
        checks.append(
            {
                "check": name,
                "expected": json.dumps(json_ready(expected), sort_keys=True),
                "observed": json.dumps(json_ready(observed), sort_keys=True),
                "passed": json_ready(observed) == json_ready(expected),
            }
        )

    add_check("available_subject_ids", list(EXPECTED_SUBJECTS), available_subjects)
    add_check("selected_subject_ids", selected_subjects, observed_subjects)
    add_check("session_ids", sorted(EXPECTED_SESSIONS), observed_sessions)
    add_check("class_labels", sorted(EXPECTED_LABELS), observed_labels)
    add_check("n_trials", expected_trials, int(X.shape[0]))
    add_check("n_channels", EXPECTED_N_CHANNELS, int(X.shape[1]))
    add_check("channel_order", list(EXPECTED_CHANNEL_NAMES), signal_info["channel_names"])
    add_check("sampling_frequency_hz", SFREQ_HZ, signal_info["sampling_frequency_hz"])
    add_check("n_samples_per_epoch", EXPECTED_N_SAMPLES, int(X.shape[2]))
    add_check("n_unique_runs", EXPECTED_RUNS_PER_SESSION, int(metadata["run"].nunique()))
    add_check(
        "runs_per_subject_session",
        [EXPECTED_RUNS_PER_SESSION],
        sorted({int(value) for value in runs_per_subject_session}),
    )
    add_check(
        "trials_per_class",
        {label: expected_class_count for label in sorted(EXPECTED_LABELS)},
        class_counts,
    )
    add_check(
        "trials_per_session",
        {session: expected_session_count for session in sorted(EXPECTED_SESSIONS)},
        session_counts,
    )
    add_check(
        "trials_per_subject",
        {str(subject): 2 * EXPECTED_TRIALS_PER_SUBJECT_SESSION for subject in selected_subjects},
        subject_counts,
    )
    add_check(
        "trials_per_subject_session",
        [EXPECTED_TRIALS_PER_SUBJECT_SESSION],
        sorted({int(value) for value in subject_session_counts.to_numpy().ravel()}),
    )
    add_check(
        "trials_per_subject_session_class",
        [EXPECTED_TRIALS_PER_SUBJECT_SESSION // len(EXPECTED_LABELS)],
        sorted({int(value) for value in trials_per_subject_session_class}),
    )

    return pd.DataFrame(checks)


# ---------------------------------------------------------------------------
# Output tables and manifest
# ---------------------------------------------------------------------------

def build_count_tables(metadata: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        "trials_by_class.csv": (
            metadata["label"]
            .value_counts()
            .sort_index()
            .rename_axis("label")
            .reset_index(name="n_trials")
        ),
        "trials_by_command.csv": (
            metadata["command"]
            .value_counts()
            .sort_index()
            .rename_axis("command")
            .reset_index(name="n_trials")
        ),
        "trials_by_session.csv": (
            metadata["session"]
            .astype(str)
            .value_counts()
            .sort_index()
            .rename_axis("session")
            .reset_index(name="n_trials")
        ),
        "trials_by_subject.csv": (
            metadata["subject"]
            .value_counts()
            .sort_index()
            .rename_axis("subject")
            .reset_index(name="n_trials")
        ),
        "trials_by_subject_session.csv": (
            pd.crosstab(metadata["subject"], metadata["session"])
            .rename_axis(index="subject", columns="session")
            .reset_index()
        ),
        "trials_by_class_session.csv": (
            pd.crosstab(metadata["label"], metadata["session"])
            .rename_axis(index="label", columns="session")
            .reset_index()
        ),
    }


def save_outputs(
    output_dir: Path,
    X: np.ndarray,
    metadata: pd.DataFrame,
    checks: pd.DataFrame,
    signal_info: dict[str, Any],
    dataset: BNCI2014_001,
    paradigm: MotorImagery,
    selected_subjects: list[int],
    args: argparse.Namespace,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    tables = build_count_tables(metadata)
    tables["dataset_overview.csv"] = pd.DataFrame(
        [
            {
                "n_trials": int(X.shape[0]),
                "n_subjects": int(metadata["subject"].nunique()),
                "n_sessions": int(metadata["session"].nunique()),
                "n_runs": int(metadata["run"].nunique()),
                "n_classes": int(metadata["label"].nunique()),
                "n_eeg_channels": int(X.shape[1]),
                "n_samples_per_epoch": int(X.shape[2]),
                "sampling_frequency_hz": signal_info["sampling_frequency_hz"],
                "epoch_duration_seconds": (
                    (X.shape[2] - 1) / signal_info["sampling_frequency_hz"]
                ),
                "moabb_fmin_hz": args.fmin,
                "moabb_fmax_hz": args.fmax,
            }
        ]
    )
    tables["trial_metadata.csv"] = metadata
    tables["validation_checks.csv"] = checks
    tables["label_command_mapping.csv"] = pd.DataFrame(
        [
            {
                "label": label,
                "label_id": LABEL_TO_INT[label],
                "command": LABEL_TO_COMMAND[label],
            }
            for label in EXPECTED_LABELS
        ]
    )

    output_paths: list[Path] = []
    for filename, table in tables.items():
        output_path = output_dir / filename
        table.to_csv(output_path, index=False)
        output_paths.append(output_path)

    script_path = Path(__file__).resolve()
    repository_dir = script_path.parent
    epoch_duration_seconds = (
        (X.shape[2] - 1) / signal_info["sampling_frequency_hz"]
    )
    all_checks_passed = bool(checks["passed"].all())

    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "dataset_inventory_only_no_model_fitting_or_data_split",
        "dataset": {
            "moabb_class": type(dataset).__name__,
            "code": getattr(dataset, "code", None),
            "paradigm": getattr(dataset, "paradigm", None),
            "doi": getattr(dataset, "doi", None),
            "available_subjects": list(getattr(dataset, "subject_list", [])),
            "selected_subjects": selected_subjects,
            "observed_subjects": sorted(int(value) for value in metadata["subject"].unique()),
            "observed_sessions": sorted(metadata["session"].astype(str).unique().tolist()),
            "observed_runs": sorted(metadata["run"].astype(str).unique().tolist()),
            "observed_labels": sorted(metadata["label"].unique().tolist()),
            "moabb_events": getattr(dataset, "event_id", getattr(dataset, "events", None)),
        },
        "array": {
            "shape": list(X.shape),
            "dtype": str(X.dtype),
            "n_trials": int(X.shape[0]),
            "n_eeg_channels": int(X.shape[1]),
            "channel_names": signal_info["channel_names"],
            "n_samples_per_epoch": int(X.shape[2]),
            "sampling_frequency_hz": signal_info["sampling_frequency_hz"],
            "epoch_duration_seconds": epoch_duration_seconds,
            "epoch_duration_definition": "(n_samples - 1) / sampling_frequency",
        },
        "moabb_processing": {
            "class": type(paradigm).__name__,
            "n_classes": N_CLASSES,
            "fmin_hz": args.fmin,
            "fmax_hz": args.fmax,
            "tmin_seconds": getattr(paradigm, "tmin", None),
            "tmax_seconds": getattr(paradigm, "tmax", None),
            "resample_hz": getattr(paradigm, "resample", None),
        },
        "project_mapping": {
            "label_to_id": LABEL_TO_INT,
            "label_to_command": LABEL_TO_COMMAND,
            "command_mapping_status": "illustrative_not_clinically_validated",
        },
        "validation": {
            "status": "passed" if all_checks_passed else "failed",
            "all_checks_passed": all_checks_passed,
            "n_checks": int(len(checks)),
            "n_failed": int((~checks["passed"]).sum()),
        },
        "execution": {
            "command": sys.argv,
            "strict_mode": args.strict,
            "python": sys.version,
            "platform": platform.platform(),
            "package_versions": {
                "moabb": package_version("moabb"),
                "mne": package_version("mne"),
                "numpy": package_version("numpy"),
                "pandas": package_version("pandas"),
            },
            "git": git_provenance(repository_dir),
            "script": script_path.name,
            "script_sha256": sha256_file(script_path),
        },
        "artifact_sha256": {
            path.name: sha256_file(path) for path in sorted(output_paths)
        },
    }

    manifest_path = output_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(json_ready(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest_path


def print_summary(
    X: np.ndarray,
    metadata: pd.DataFrame,
    checks: pd.DataFrame,
    manifest_path: Path,
) -> None:
    print("\nBNCI2014_001 inventory completed")
    print(f"  X shape: {tuple(X.shape)}")
    print(f"  subjects: {sorted(int(value) for value in metadata['subject'].unique())}")
    print(f"  sessions: {sorted(metadata['session'].astype(str).unique())}")
    print(f"  labels: {sorted(metadata['label'].unique())}")
    print(f"  structural checks passed: {int(checks['passed'].sum())}/{len(checks)}")
    print(f"  manifest: {manifest_path}")

    failed = checks.loc[~checks["passed"], ["check", "expected", "observed"]]
    if not failed.empty:
        print("\nFailed checks:")
        print(failed.to_string(index=False))


def main() -> None:
    args = parse_args()
    validate_cli_args(args)

    dataset = BNCI2014_001()
    available_subjects = [int(subject) for subject in dataset.subject_list]
    selected_subjects = available_subjects if args.subjects is None else sorted(args.subjects)

    invalid_subjects = sorted(set(selected_subjects).difference(available_subjects))
    if invalid_subjects:
        raise ValueError(
            f"Unknown subject IDs {invalid_subjects}; available IDs are {available_subjects}."
        )

    X, _, metadata, signal_info, dataset, paradigm = load_dataset(
        subjects=selected_subjects,
        fmin=args.fmin,
        fmax=args.fmax,
    )
    checks = build_validation_checks(
        X,
        metadata,
        signal_info=signal_info,
        available_subjects=available_subjects,
        selected_subjects=selected_subjects,
    )
    manifest_path = save_outputs(
        output_dir=args.output_dir,
        X=X,
        metadata=metadata,
        checks=checks,
        signal_info=signal_info,
        dataset=dataset,
        paradigm=paradigm,
        selected_subjects=selected_subjects,
        args=args,
    )
    print_summary(X, metadata, checks, manifest_path)

    if args.strict and not bool(checks["passed"].all()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
