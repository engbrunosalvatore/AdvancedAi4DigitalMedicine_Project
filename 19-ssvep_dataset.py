#!/usr/bin/env python
"""
19-ssvep_dataset.py

First SSVEP dataset step for the Advanced AI EEG/BCI project.

What it does
------------
1. Loads an SSVEP dataset through MOABB.
2. Extracts fixed-length SSVEP trials with the MOABB BaseSSVEP paradigm.
3. Encodes frequency labels as integer classes and assistive commands.
4. Saves a local NPZ file and metadata CSVs.
5. Produces lightweight dataset summaries and plots.

Default dataset: MAMEM1
- 5 SSVEP classes/frequencies: 6.66, 7.50, 8.57, 10.00, 12.00 Hz.
- The default command mapping is:
    6.66  -> LEFT
    7.50  -> RIGHT
    8.57  -> STOP
    10.00 -> CONFIRM
    12.00 -> CANCEL

This is a dataset-loading and inspection step. It does not train a model.

Example
-------
python 19-ssvep_dataset.py --dataset MAMEM1 --subjects 1 2
python 19-ssvep_dataset.py --dataset MAMEM1 --subjects all
python 19-ssvep_dataset.py --dataset Kalunga2016 --subjects all
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

# Use a non-interactive backend so the script is safe in terminals/remote sessions.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import welch


RANDOM_STATE = 42


SUPPORTED_DATASETS = {
    "MAMEM1": {
        "class_name": "MAMEM1",
        "default_tmax": 5.0,
        "default_resample": 250.0,
        "label_to_command": {
            "6.66": "LEFT",
            "7.50": "RIGHT",
            "8.57": "STOP",
            "10.00": "CONFIRM",
            "12.00": "CANCEL",
        },
        "description": "MAMEM1 SSVEP dataset with 5 stimulation frequencies.",
    },
    "Kalunga2016": {
        "class_name": "Kalunga2016",
        "default_tmax": 6.0,
        "default_resample": 256.0,
        "label_to_command": {
            "13": "LEFT",
            "17": "RIGHT",
            "21": "CONFIRM",
            "rest": "NO_COMMAND",
        },
        "description": "Kalunga2016 SSVEP dataset with 3 stimulation frequencies plus rest.",
    },
}


def parse_subjects(values: Optional[Sequence[str]]) -> Optional[List[int]]:
    """Parse CLI subject list. Returns None for all subjects."""
    if not values or len(values) == 0:
        return [1, 2]  # safe quick default
    if len(values) == 1 and values[0].lower() == "all":
        return None
    try:
        return [int(v) for v in values]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "Subjects must be integers or the single keyword 'all'."
        ) from exc


def import_dataset_class(dataset_name: str):
    """Dynamically import the requested MOABB dataset class."""
    if dataset_name not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset {dataset_name!r}. Options: {list(SUPPORTED_DATASETS)}")
    class_name = SUPPORTED_DATASETS[dataset_name]["class_name"]
    try:
        import moabb
        try:
            moabb.set_log_level("warning")
        except Exception:
            pass
        from moabb import datasets as moabb_datasets
    except Exception as exc:
        raise RuntimeError(
            "Could not import MOABB. Install it with: python -m pip install moabb"
        ) from exc

    if not hasattr(moabb_datasets, class_name):
        raise RuntimeError(
            f"Your installed MOABB version does not expose moabb.datasets.{class_name}. "
            "Try: python -m pip install -U moabb"
        )
    return getattr(moabb_datasets, class_name)


def make_ssvep_paradigm(filters: Tuple[float, float], tmin: float, tmax: float, resample: Optional[float]):
    """Create an SSVEP paradigm object, compatible with multiple MOABB versions."""
    try:
        from moabb.paradigms.ssvep import BaseSSVEP
        return BaseSSVEP(filters=(filters,), tmin=tmin, tmax=tmax, resample=resample)
    except Exception:
        # Fallback for versions where SSVEP is exported at moabb.paradigms level.
        from moabb.paradigms import SSVEP
        return SSVEP(filters=(filters,), tmin=tmin, tmax=tmax, resample=resample)


def normalize_label(label) -> str:
    """Normalize labels from MOABB into stable string keys."""
    if isinstance(label, bytes):
        label = label.decode("utf-8")
    s = str(label).strip()
    # Common case: frequency labels may come back as float-like strings.
    try:
        f = float(s)
        # Preserve two decimals for MAMEM-style labels, but compact integers for Kalunga-style labels.
        if abs(f - round(f)) < 1e-8:
            return str(int(round(f)))
        return f"{f:.2f}"
    except ValueError:
        return s


def canonicalize_label_for_mapping(label: str, mapping: Dict[str, str]) -> str:
    """Try to match a normalized label to a command mapping key."""
    if label in mapping:
        return label
    try:
        f = float(label)
        candidates = [label, f"{f:.2f}", f"{f:.1f}", str(int(round(f))) if abs(f - round(f)) < 1e-8 else None]
        for c in candidates:
            if c is not None and c in mapping:
                return c
    except ValueError:
        pass
    return label


def infer_frequency_hz(label: str) -> float:
    try:
        return float(label)
    except ValueError:
        return np.nan


def safe_column(meta: pd.DataFrame, name: str, fallback):
    if name in meta.columns:
        return meta[name].values
    return np.full(len(meta), fallback)


def plot_class_distribution(class_counts: pd.DataFrame, out_path: Path, title: str):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(class_counts["label"], class_counts["n_trials"])
    ax.set_title(title)
    ax.set_xlabel("SSVEP label / stimulation frequency")
    ax.set_ylabel("Number of trials")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_trials_by_subject(meta: pd.DataFrame, out_path: Path):
    if "subject" not in meta.columns:
        return
    counts = meta.groupby("subject").size().reset_index(name="n_trials")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(counts["subject"].astype(str), counts["n_trials"])
    ax.set_title("SSVEP trials by subject")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Number of trials")
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_psd_by_class(
    X: np.ndarray,
    labels: np.ndarray,
    sfreq: float,
    out_path: Path,
    max_trials_per_class: int = 30,
    fmin: float = 4.0,
    fmax: float = 45.0,
):
    """Plot average PSD by class, averaged over selected trials and channels."""
    rng = np.random.default_rng(RANDOM_STATE)
    unique_labels = list(dict.fromkeys(labels.tolist()))

    fig, ax = plt.subplots(figsize=(9, 5))
    for lab in unique_labels:
        idx = np.where(labels == lab)[0]
        if len(idx) == 0:
            continue
        if len(idx) > max_trials_per_class:
            idx = rng.choice(idx, size=max_trials_per_class, replace=False)

        # Average Welch PSD across selected trials and channels.
        psds = []
        for i in idx:
            freqs, pxx = welch(X[i], fs=sfreq, nperseg=min(int(sfreq * 2), X.shape[-1]), axis=-1)
            psds.append(pxx.mean(axis=0))
        mean_psd = np.mean(psds, axis=0)
        mask = (freqs >= fmin) & (freqs <= fmax)
        ax.plot(freqs[mask], 10 * np.log10(mean_psd[mask] + 1e-20), label=str(lab))

    ax.set_title("Mean EEG power spectrum by SSVEP class")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power spectral density (dB)")
    ax.legend(title="Label", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def build_metadata(
    moabb_meta: pd.DataFrame,
    labels: np.ndarray,
    label_to_id: Dict[str, int],
    label_to_command: Dict[str, str],
) -> pd.DataFrame:
    label_norm = np.array([normalize_label(x) for x in labels])
    label_key = np.array([canonicalize_label_for_mapping(x, label_to_command) for x in label_norm])

    out = pd.DataFrame({
        "trial_index": np.arange(len(labels), dtype=int),
        "label": label_key,
        "label_id": [label_to_id[x] for x in label_key],
        "frequency_hz": [infer_frequency_hz(x) for x in label_key],
        "command": [label_to_command.get(x, f"CMD_{label_to_id[x]}") for x in label_key],
    })

    for col in ["subject", "session", "run"]:
        if col in moabb_meta.columns:
            out[col] = moabb_meta[col].values
        else:
            out[col] = "unknown"

    # Preserve all original MOABB metadata columns with a prefix to avoid name collisions.
    for col in moabb_meta.columns:
        prefixed = f"moabb_{col}"
        if prefixed not in out.columns:
            out[prefixed] = moabb_meta[col].values
    return out


def summarize_dataset(X: np.ndarray, meta: pd.DataFrame, sfreq: float, dataset_name: str) -> Dict:
    labels = meta["label"].astype(str).tolist()
    commands = meta["command"].astype(str).tolist()
    subjects = sorted(meta["subject"].astype(str).unique().tolist()) if "subject" in meta.columns else []
    return {
        "dataset": dataset_name,
        "n_trials": int(X.shape[0]),
        "n_channels": int(X.shape[1]),
        "n_times": int(X.shape[2]),
        "sampling_rate_hz": float(sfreq),
        "duration_seconds": float(X.shape[2] / sfreq),
        "n_classes": int(meta["label"].nunique()),
        "labels": sorted(set(labels), key=lambda x: (infer_frequency_hz(x) if not np.isnan(infer_frequency_hz(x)) else 9999, x)),
        "commands": sorted(set(commands)),
        "n_subjects_loaded": len(subjects),
        "subjects_loaded": subjects,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Load and inspect an SSVEP dataset using MOABB.")
    parser.add_argument("--dataset", choices=sorted(SUPPORTED_DATASETS), default="MAMEM1")
    parser.add_argument("--subjects", nargs="*", default=["1", "2"], help="Subject IDs, or 'all'. Default: 1 2 for quick testing.")
    parser.add_argument("--tmin", type=float, default=0.0)
    parser.add_argument("--tmax", type=float, default=None, help="Epoch end in seconds. Default depends on dataset.")
    parser.add_argument("--resample", type=float, default=None, help="Resample rate. Default depends on dataset.")
    parser.add_argument("--low_freq", type=float, default=5.0)
    parser.add_argument("--high_freq", type=float, default=45.0)
    parser.add_argument("--output_dir", type=str, default="ssvep_processed")
    parser.add_argument("--results_dir", type=str, default="results/ssvep_dataset")
    parser.add_argument("--save_npz", action="store_true", default=True, help="Save extracted X/y arrays as NPZ. Default: true.")
    parser.add_argument("--no_save_npz", dest="save_npz", action="store_false")
    args = parser.parse_args(argv)

    config = SUPPORTED_DATASETS[args.dataset]
    subjects = parse_subjects(args.subjects)
    tmax = args.tmax if args.tmax is not None else float(config["default_tmax"])
    resample = args.resample if args.resample is not None else float(config["default_resample"])

    output_dir = Path(args.output_dir)
    results_dir = Path(args.results_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("SSVEP DATASET STEP")
    print("=" * 80)
    print(f"Dataset          : {args.dataset}")
    print(f"Description      : {config['description']}")
    print(f"Subjects         : {'all' if subjects is None else subjects}")
    print(f"Epoch interval   : {args.tmin:.2f} to {tmax:.2f} s")
    print(f"Bandpass         : {args.low_freq:.2f}-{args.high_freq:.2f} Hz")
    print(f"Resample         : {resample} Hz")
    print("Note             : first run may download data through MOABB/MNE.")
    print("=" * 80)

    DatasetClass = import_dataset_class(args.dataset)
    dataset = DatasetClass()

    paradigm = make_ssvep_paradigm(
        filters=(args.low_freq, args.high_freq),
        tmin=args.tmin,
        tmax=tmax,
        resample=resample,
    )

    try:
        X, y, moabb_meta = paradigm.get_data(dataset=dataset, subjects=subjects)
    except TypeError:
        # Fallback for older versions that may not accept subjects in get_data.
        if subjects is not None and hasattr(dataset, "subject_list"):
            dataset.subject_list = subjects
        X, y, moabb_meta = paradigm.get_data(dataset=dataset)

    if not isinstance(moabb_meta, pd.DataFrame):
        moabb_meta = pd.DataFrame(moabb_meta)

    y_norm = np.array([normalize_label(label) for label in y])
    mapping = config["label_to_command"]
    y_key = np.array([canonicalize_label_for_mapping(label, mapping) for label in y_norm])
    unique_labels = sorted(set(y_key), key=lambda x: (infer_frequency_hz(x) if not np.isnan(infer_frequency_hz(x)) else 9999, x))
    label_to_id = {lab: i for i, lab in enumerate(unique_labels)}
    y_id = np.array([label_to_id[lab] for lab in y_key], dtype=np.int64)
    id_to_label = {int(v): k for k, v in label_to_id.items()}
    id_to_command = {int(label_to_id[k]): mapping.get(k, f"CMD_{label_to_id[k]}") for k in unique_labels}

    trial_meta = build_metadata(moabb_meta, y, label_to_id, mapping)

    # Save metadata and summaries.
    trial_meta_path = output_dir / "ssvep_trial_metadata.csv"
    trial_meta.to_csv(trial_meta_path, index=False)

    class_counts = (
        trial_meta.groupby(["label", "label_id", "frequency_hz", "command"], dropna=False)
        .size()
        .reset_index(name="n_trials")
        .sort_values(["label_id"])
    )
    class_counts_path = results_dir / "class_distribution.csv"
    class_counts.to_csv(class_counts_path, index=False)

    if "subject" in trial_meta.columns:
        subject_class_counts = (
            trial_meta.groupby(["subject", "label", "command"], dropna=False)
            .size()
            .reset_index(name="n_trials")
            .sort_values(["subject", "label"])
        )
        subject_class_counts.to_csv(results_dir / "subject_class_distribution.csv", index=False)

    summary = summarize_dataset(X, trial_meta, sfreq=resample, dataset_name=args.dataset)
    summary.update({
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "id_to_command": id_to_command,
        "command_mapping": mapping,
        "filters_hz": [float(args.low_freq), float(args.high_freq)],
        "tmin": float(args.tmin),
        "tmax": float(tmax),
    })

    with open(results_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    with open(results_dir / "dataset_summary.txt", "w", encoding="utf-8") as f:
        f.write("SSVEP dataset summary\n")
        f.write("=====================\n\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
        f.write("\nClass distribution\n")
        f.write(class_counts.to_string(index=False))
        f.write("\n")

    if args.save_npz:
        npz_path = output_dir / "ssvep_dataset_raw_trials.npz"
        np.savez_compressed(
            npz_path,
            X=X.astype(np.float32),
            y=y_id,
            labels=y_key.astype(str),
            commands=trial_meta["command"].astype(str).values,
            label_to_id_json=json.dumps(label_to_id),
            id_to_label_json=json.dumps(id_to_label),
            id_to_command_json=json.dumps(id_to_command),
            sfreq=np.array(resample, dtype=np.float32),
            dataset=np.array(args.dataset),
        )
    else:
        npz_path = None

    # Plots.
    plot_class_distribution(
        class_counts,
        results_dir / "class_distribution.png",
        title=f"{args.dataset}: SSVEP class distribution",
    )
    plot_trials_by_subject(trial_meta, results_dir / "trials_by_subject.png")
    try:
        plot_psd_by_class(
            X=X,
            labels=y_key,
            sfreq=resample,
            out_path=results_dir / "mean_psd_by_class.png",
        )
    except Exception as exc:
        print(f"Warning: PSD plot failed: {exc}")

    print("\nLoaded SSVEP data successfully.")
    print(f"X shape          : {X.shape}  (trials, channels, samples)")
    print(f"y shape          : {y_id.shape}")
    print(f"Sampling rate    : {resample} Hz")
    print(f"Trial duration   : {X.shape[-1] / resample:.3f} s")
    print("\nClass distribution:")
    print(class_counts.to_string(index=False))

    if subjects is not None and "subject" in trial_meta.columns:
        loaded_subjects = sorted(trial_meta["subject"].astype(str).unique().tolist())
        requested_subjects = sorted([str(s) for s in subjects])
        missing = sorted(set(requested_subjects) - set(loaded_subjects))
        if missing:
            print("\nWarning: requested subjects not present in returned metadata:", missing)
            print("This can happen if the dataset/MOABB version exposes only a subset of records.")

    print("\nSaved outputs:")
    print(f"- Metadata CSV       : {trial_meta_path}")
    if npz_path is not None:
        print(f"- Raw trials NPZ     : {npz_path}")
    print(f"- Dataset summary    : {results_dir / 'dataset_summary.txt'}")
    print(f"- Class distribution : {class_counts_path}")
    print(f"- Plots directory    : {results_dir}")
    print("\nNext step will be SSVEP preprocessing + train/test split, then CCA/FBCCA baseline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
