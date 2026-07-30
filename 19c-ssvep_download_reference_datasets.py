#!/usr/bin/env python
"""
19c-ssvep_download_reference_datasets.py

Download/extract reference SSVEP datasets through MOABB for the Advanced AI EEG/BCI project.

Supported datasets:
- Nakanishi2015: 12-class SSVEP dataset, commonly used in SSVEP deep learning papers.
- Wang2016: 40-class SSVEP benchmark dataset.
- MAMEM1: optional, already used in the project.

This script does NOT train a model. It creates dataset-specific processed folders:
  ssvep_processed_<dataset>/ssvep_dataset_raw_trials.npz
  ssvep_processed_<dataset>/ssvep_trial_metadata.csv
and dataset inspection outputs under:
  results/ssvep_dataset_<dataset>/

Examples
--------
Quick check with 2 subjects:
  python 19c-ssvep_download_reference_datasets.py --dataset Nakanishi2015 --subjects 1 2
  python 19c-ssvep_download_reference_datasets.py --dataset Wang2016 --subjects 1 2

Full extraction:
  python 19c-ssvep_download_reference_datasets.py --dataset Nakanishi2015 --subjects all
  python 19c-ssvep_download_reference_datasets.py --dataset Wang2016 --subjects all
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional, Sequence, List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.signal import welch


RANDOM_STATE = 42


DATASET_CONFIGS: Dict[str, Dict] = {
    "MAMEM1": {
        "class_name": "MAMEM1",
        "default_tmin": 0.0,
        "default_tmax": 5.0,
        "default_resample": 250.0,
        "default_filter": (5.0, 45.0),
        "description": "MAMEM1 5-class SSVEP dataset.",
    },
    "Nakanishi2015": {
        "class_name": "Nakanishi2015",
        "default_tmin": 0.0,
        "default_tmax": 4.0,
        "default_resample": 250.0,
        "default_filter": (5.0, 45.0),
        "description": "Nakanishi 2015 12-class joint frequency-phase modulated SSVEP dataset.",
    },
    "Wang2016": {
        "class_name": "Wang2016",
        "default_tmin": 0.0,
        "default_tmax": 5.0,
        "default_resample": 250.0,
        "default_filter": (5.0, 45.0),
        "description": "Wang 2016 40-class SSVEP benchmark dataset.",
    },
    "Liu2020BETA": {
        "class_name": "Liu2020BETA",
        "default_tmin": 0.0,
        "default_tmax": 2.0,
        "default_resample": 250.0,
        "default_filter": (5.0, 45.0),
        "description": "BETA large-scale 40-target SSVEP dataset.",
    },
}


def parse_subjects(values: Optional[Sequence[str]]) -> Optional[List[int]]:
    if not values or len(values) == 0:
        return [1, 2]
    if len(values) == 1 and values[0].lower() == "all":
        return None
    return [int(v) for v in values]


def normalize_label(label) -> str:
    if isinstance(label, bytes):
        label = label.decode("utf-8")
    s = str(label).strip()
    try:
        f = float(s)
        if abs(f - round(f)) < 1e-8:
            return str(int(round(f)))
        return f"{f:.2f}"
    except ValueError:
        return s


def label_sort_key(label: str):
    try:
        return (0, float(label))
    except ValueError:
        return (1, label)


def infer_frequency_hz(label: str) -> float:
    try:
        return float(label)
    except ValueError:
        return float("nan")


def import_dataset_class(dataset_name: str):
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(f"Unsupported dataset {dataset_name!r}. Options: {sorted(DATASET_CONFIGS)}")

    try:
        import moabb
        try:
            moabb.set_log_level("warning")
        except Exception:
            pass
        from moabb import datasets as moabb_datasets
    except Exception as exc:
        raise RuntimeError("MOABB import failed. Install/update with: python -m pip install -U moabb") from exc

    class_name = DATASET_CONFIGS[dataset_name]["class_name"]
    if not hasattr(moabb_datasets, class_name):
        raise RuntimeError(
            f"Your MOABB installation does not expose moabb.datasets.{class_name}.\n"
            "Update MOABB with: python -m pip install -U moabb"
        )
    return getattr(moabb_datasets, class_name)


def make_ssvep_paradigm(filters: Tuple[float, float], tmin: float, tmax: float, resample: Optional[float]):
    try:
        from moabb.paradigms.ssvep import BaseSSVEP
        return BaseSSVEP(filters=(filters,), tmin=tmin, tmax=tmax, resample=resample)
    except Exception:
        from moabb.paradigms import SSVEP
        return SSVEP(filters=(filters,), tmin=tmin, tmax=tmax, resample=resample)


def build_generic_command_map(labels: List[str]) -> Dict[str, str]:
    """Create stable command names for arbitrary SSVEP class labels.

    For 12/40-class benchmark datasets we do not force LEFT/RIGHT/STOP/CONFIRM.
    The command interface can later select a subset or remap labels.
    """
    return {lab: f"CMD_{i:02d}" for i, lab in enumerate(labels)}


def plot_class_distribution(class_counts: pd.DataFrame, out_path: Path, dataset_name: str):
    fig_width = max(8, min(18, 0.38 * len(class_counts) + 6))
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    ax.bar(class_counts["label"].astype(str), class_counts["n_trials"])
    ax.set_title(f"{dataset_name}: SSVEP class distribution")
    ax.set_xlabel("Class label / stimulation frequency")
    ax.set_ylabel("Number of trials")
    ax.tick_params(axis="x", rotation=70 if len(class_counts) > 15 else 35)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_trials_by_subject(meta: pd.DataFrame, out_path: Path, dataset_name: str):
    if "subject" not in meta.columns:
        return
    counts = meta.groupby("subject", dropna=False).size().reset_index(name="n_trials")
    fig_width = max(8, min(18, 0.35 * len(counts) + 6))
    fig, ax = plt.subplots(figsize=(fig_width, 4.8))
    ax.bar(counts["subject"].astype(str), counts["n_trials"])
    ax.set_title(f"{dataset_name}: trials by subject")
    ax.set_xlabel("Subject")
    ax.set_ylabel("Number of trials")
    ax.tick_params(axis="x", rotation=45 if len(counts) > 20 else 0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_mean_psd_by_class(
    X: np.ndarray,
    labels: np.ndarray,
    sfreq: float,
    out_path: Path,
    max_classes: int = 12,
    max_trials_per_class: int = 20,
    fmin: float = 4.0,
    fmax: float = 45.0,
):
    """Plot PSD for up to max_classes to keep large 40-class figures readable."""
    rng = np.random.default_rng(RANDOM_STATE)
    unique_labels = sorted(np.unique(labels.astype(str)).tolist(), key=label_sort_key)
    if len(unique_labels) > max_classes:
        # Keep evenly spaced labels for a readable overview.
        idxs = np.linspace(0, len(unique_labels) - 1, max_classes, dtype=int)
        unique_labels = [unique_labels[i] for i in idxs]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for lab in unique_labels:
        idx = np.where(labels.astype(str) == str(lab))[0]
        if len(idx) == 0:
            continue
        if len(idx) > max_trials_per_class:
            idx = rng.choice(idx, size=max_trials_per_class, replace=False)
        psds = []
        for i in idx:
            freqs, pxx = welch(X[i], fs=sfreq, nperseg=min(int(sfreq * 2), X.shape[-1]), axis=-1)
            psds.append(pxx.mean(axis=0))
        mean_psd = np.mean(psds, axis=0)
        mask = (freqs >= fmin) & (freqs <= fmax)
        ax.plot(freqs[mask], 10 * np.log10(mean_psd[mask] + 1e-20), label=str(lab), linewidth=1.4)

    ax.set_title("Mean EEG power spectrum by SSVEP class subset")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Power spectral density (dB)")
    ax.legend(title="Label", fontsize=8, ncol=2 if len(unique_labels) > 6 else 1)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Download/extract reference SSVEP datasets through MOABB.")
    parser.add_argument("--dataset", choices=sorted(DATASET_CONFIGS), required=True)
    parser.add_argument("--subjects", nargs="*", default=["1", "2"], help="Subject IDs or 'all'. Default: 1 2.")
    parser.add_argument("--tmin", type=float, default=None)
    parser.add_argument("--tmax", type=float, default=None)
    parser.add_argument("--resample", type=float, default=None)
    parser.add_argument("--low_freq", type=float, default=None)
    parser.add_argument("--high_freq", type=float, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--results_dir", type=str, default=None)
    parser.add_argument("--no_npz", action="store_true", help="Only download/inspect; do not save local compressed NPZ.")
    args = parser.parse_args(argv)

    cfg = DATASET_CONFIGS[args.dataset]
    subjects = parse_subjects(args.subjects)
    tmin = float(cfg["default_tmin"] if args.tmin is None else args.tmin)
    tmax = float(cfg["default_tmax"] if args.tmax is None else args.tmax)
    resample = float(cfg["default_resample"] if args.resample is None else args.resample)
    low_freq = float(cfg["default_filter"][0] if args.low_freq is None else args.low_freq)
    high_freq = float(cfg["default_filter"][1] if args.high_freq is None else args.high_freq)

    dataset_slug = args.dataset.lower()
    output_dir = Path(args.output_dir or f"ssvep_processed_{dataset_slug}")
    results_dir = Path(args.results_dir or f"results/ssvep_dataset_{dataset_slug}")
    output_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("REFERENCE SSVEP DATASET EXTRACTION")
    print("=" * 88)
    print(f"Dataset       : {args.dataset}")
    print(f"Description   : {cfg['description']}")
    print(f"Subjects      : {'all' if subjects is None else subjects}")
    print(f"Epoch window  : {tmin:.3f} to {tmax:.3f} s")
    print(f"Bandpass      : {low_freq:.2f}-{high_freq:.2f} Hz")
    print(f"Resample      : {resample:.1f} Hz")
    print(f"Output dir    : {output_dir}")
    print(f"Results dir   : {results_dir}")
    print("Note          : first run may download data into the MOABB/MNE cache.")
    print("=" * 88)

    DatasetClass = import_dataset_class(args.dataset)
    dataset = DatasetClass()
    paradigm = make_ssvep_paradigm(filters=(low_freq, high_freq), tmin=tmin, tmax=tmax, resample=resample)

    try:
        X, y_raw, moabb_meta = paradigm.get_data(dataset=dataset, subjects=subjects)
    except TypeError:
        if subjects is not None and hasattr(dataset, "subject_list"):
            dataset.subject_list = subjects
        X, y_raw, moabb_meta = paradigm.get_data(dataset=dataset)

    if not isinstance(moabb_meta, pd.DataFrame):
        moabb_meta = pd.DataFrame(moabb_meta)

    labels = np.array([normalize_label(v) for v in y_raw])
    unique_labels = sorted(np.unique(labels).tolist(), key=label_sort_key)
    label_to_id = {lab: i for i, lab in enumerate(unique_labels)}
    id_to_label = {i: lab for lab, i in label_to_id.items()}
    label_to_command = build_generic_command_map(unique_labels)
    id_to_command = {i: label_to_command[lab] for i, lab in id_to_label.items()}
    y = np.array([label_to_id[lab] for lab in labels], dtype=np.int64)

    meta = pd.DataFrame({
        "trial_index": np.arange(len(labels), dtype=int),
        "label": labels,
        "label_id": y,
        "frequency_hz": [infer_frequency_hz(v) for v in labels],
        "command": [label_to_command[v] for v in labels],
    })
    for col in ["subject", "session", "run"]:
        meta[col] = moabb_meta[col].values if col in moabb_meta.columns else "unknown"
    for col in moabb_meta.columns:
        prefixed = f"moabb_{col}"
        if prefixed not in meta.columns:
            meta[prefixed] = moabb_meta[col].values

    meta_path = output_dir / "ssvep_trial_metadata.csv"
    meta.to_csv(meta_path, index=False)

    class_counts = (
        meta.groupby(["label", "label_id", "frequency_hz", "command"], dropna=False)
        .size()
        .reset_index(name="n_trials")
        .sort_values("label_id")
    )
    class_counts.to_csv(results_dir / "class_distribution.csv", index=False)

    subject_counts = meta.groupby("subject", dropna=False).size().reset_index(name="n_trials")
    subject_counts.to_csv(results_dir / "trials_by_subject.csv", index=False)

    subject_class_counts = (
        meta.groupby(["subject", "label", "label_id"], dropna=False)
        .size()
        .reset_index(name="n_trials")
        .sort_values(["subject", "label_id"])
    )
    subject_class_counts.to_csv(results_dir / "subject_class_distribution.csv", index=False)

    npz_path = None
    if not args.no_npz:
        npz_path = output_dir / "ssvep_dataset_raw_trials.npz"
        np.savez_compressed(
            npz_path,
            X=X.astype(np.float32),
            y=y,
            labels=labels.astype(str),
            commands=meta["command"].astype(str).values,
            sfreq=np.array(resample, dtype=np.float32),
            dataset=np.array(args.dataset),
            label_to_id_json=json.dumps(label_to_id),
            id_to_label_json=json.dumps(id_to_label),
            id_to_command_json=json.dumps(id_to_command),
        )

    summary = {
        "dataset": args.dataset,
        "description": cfg["description"],
        "n_trials": int(X.shape[0]),
        "n_channels": int(X.shape[1]),
        "n_times": int(X.shape[2]),
        "sampling_rate_hz": float(resample),
        "duration_seconds": float(X.shape[2] / resample),
        "n_classes": int(len(unique_labels)),
        "labels": unique_labels,
        "label_to_id": label_to_id,
        "id_to_label": id_to_label,
        "id_to_command": id_to_command,
        "subjects_loaded": sorted(meta["subject"].astype(str).unique().tolist()) if "subject" in meta.columns else [],
        "n_subjects_loaded": int(meta["subject"].astype(str).nunique()) if "subject" in meta.columns else 0,
        "filters_hz": [low_freq, high_freq],
        "tmin": tmin,
        "tmax": tmax,
        "npz_path": str(npz_path) if npz_path is not None else None,
        "metadata_path": str(meta_path),
    }
    with open(results_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(results_dir / "dataset_summary.txt", "w", encoding="utf-8") as f:
        f.write("Reference SSVEP dataset summary\n")
        f.write("================================\n\n")
        for k, v in summary.items():
            f.write(f"{k}: {v}\n")
        f.write("\nClass distribution\n")
        f.write(class_counts.to_string(index=False))
        f.write("\n")

    plot_class_distribution(class_counts, results_dir / "class_distribution.png", args.dataset)
    plot_trials_by_subject(meta, results_dir / "trials_by_subject.png", args.dataset)
    try:
        plot_mean_psd_by_class(X, labels, resample, results_dir / "mean_psd_by_class_subset.png")
    except Exception as exc:
        print(f"Warning: PSD plot failed: {exc}")

    print("\nLoaded/extracted successfully.")
    print(f"X shape       : {X.shape}  (trials, channels, samples)")
    print(f"y shape       : {y.shape}")
    print(f"Classes       : {len(unique_labels)}")
    print(f"Subjects      : {summary['subjects_loaded'][:10]}{' ...' if len(summary['subjects_loaded']) > 10 else ''}")
    print(f"Sampling rate : {resample} Hz")
    print(f"Duration      : {X.shape[-1] / resample:.3f} s")
    print("\nClass distribution:")
    print(class_counts.to_string(index=False))
    print("\nSaved:")
    print(f"- metadata: {meta_path}")
    if npz_path is not None:
        print(f"- npz     : {npz_path}")
    print(f"- summary : {results_dir / 'dataset_summary.txt'}")
    print("\nNext: run the SSVEPformer/EEGNet scripts with dataset-specific input/output paths.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
