#!/usr/bin/env python
"""
19b-ssvep_visualize_signal.py

Visual sanity-check for the SSVEP dataset before deep training.

It loads the trial-wise EEG extracted by 19-ssvep_dataset.py and saves a
human-readable inspection panel for one or more SSVEP trials:

    EEG time series -> selected channels
    average selected-channel waveform
    FFT/Welch power spectrum
    target stimulation frequency and harmonics
    per-class PSD comparison

This script does not train a model. Its purpose is to verify that the saved
SSVEP trials look plausible before running EEGNet/SSVEPformer.

Example:
    python 19b-ssvep_visualize_signal.py
    python 19b-ssvep_visualize_signal.py --label 10.00 --trial_in_class 0
    python 19b-ssvep_visualize_signal.py --subject 1 --label 7.50 --n_channels 10
    python 19b-ssvep_visualize_signal.py --make_all_class_examples
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import welch, detrend


RANDOM_STATE = 42


def load_data(npz_path: Path, meta_path: Path):
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}. Run 19-ssvep_dataset.py first.")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing {meta_path}. Run 19-ssvep_dataset.py first.")

    data = np.load(npz_path, allow_pickle=True)  # needed because commands/metadata may be stored as object arrays
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64) if "y" in data.files else None
    labels = data["labels"].astype(str) if "labels" in data.files else None
    commands = data["commands"].astype(str) if "commands" in data.files else None
    sfreq = float(np.asarray(data["sfreq"]).item()) if "sfreq" in data.files else 250.0

    id_to_label: Dict[int, str] = {}
    id_to_command: Dict[int, str] = {}
    if "id_to_label_json" in data.files:
        id_to_label = {int(k): str(v) for k, v in json.loads(str(np.asarray(data["id_to_label_json"]).item())).items()}
    if "id_to_command_json" in data.files:
        id_to_command = {int(k): str(v) for k, v in json.loads(str(np.asarray(data["id_to_command_json"]).item())).items()}

    meta = pd.read_csv(meta_path)
    if labels is None and "label" in meta.columns:
        labels = meta["label"].astype(str).values
    if commands is None and "command" in meta.columns:
        commands = meta["command"].astype(str).values

    return X, y, labels, commands, sfreq, meta, id_to_label, id_to_command


def parse_float_label(label: str) -> float:
    try:
        return float(str(label))
    except Exception:
        return float("nan")


def safe_name(text: str) -> str:
    return str(text).replace(".", "p").replace("/", "_").replace("\\", "_").replace(" ", "_")


def choose_trial(
    labels: np.ndarray,
    meta: pd.DataFrame,
    label: Optional[str],
    subject: Optional[str],
    trial_index: Optional[int],
    trial_in_class: int,
) -> int:
    n = len(labels)
    if trial_index is not None:
        if trial_index < 0 or trial_index >= n:
            raise ValueError(f"trial_index must be in [0, {n-1}], got {trial_index}")
        return int(trial_index)

    mask = np.ones(n, dtype=bool)
    if label is not None:
        # Match robustly: exact string or numeric equality within tolerance.
        label_str = str(label)
        target_f = parse_float_label(label_str)
        lab_f = np.array([parse_float_label(x) for x in labels])
        exact = labels.astype(str) == label_str
        numeric = np.isfinite(target_f) & np.isfinite(lab_f) & (np.abs(lab_f - target_f) < 1e-3)
        mask &= (exact | numeric)

    if subject is not None and "subject" in meta.columns:
        mask &= (meta["subject"].astype(str).values == str(subject))

    idx = np.where(mask)[0]
    if len(idx) == 0:
        available_labels = sorted(set(labels.astype(str).tolist()))
        subjects = sorted(meta["subject"].astype(str).unique().tolist()) if "subject" in meta.columns else []
        raise ValueError(
            f"No trial found for label={label!r}, subject={subject!r}. "
            f"Available labels={available_labels}, subjects={subjects[:20]}"
        )
    pos = min(max(0, int(trial_in_class)), len(idx) - 1)
    return int(idx[pos])


def select_channels_by_variance(x: np.ndarray, n_channels: int) -> np.ndarray:
    # x shape: channels x samples.
    variances = np.var(x, axis=1)
    order = np.argsort(variances)[::-1]
    return order[: min(n_channels, x.shape[0])]


def zscore_for_plot(x: np.ndarray) -> np.ndarray:
    x = x.astype(float)
    return (x - x.mean(axis=-1, keepdims=True)) / (x.std(axis=-1, keepdims=True) + 1e-8)


def plot_trial_panel(
    X: np.ndarray,
    labels: np.ndarray,
    commands: np.ndarray,
    sfreq: float,
    meta: pd.DataFrame,
    trial_idx: int,
    out_path: Path,
    n_channels: int = 8,
    fmin: float = 4.0,
    fmax: float = 45.0,
) -> None:
    x = X[trial_idx]
    x = detrend(x, axis=-1, type="constant")
    label = str(labels[trial_idx])
    command = str(commands[trial_idx]) if commands is not None else "unknown"
    target_f = parse_float_label(label)
    duration = x.shape[-1] / sfreq
    t = np.arange(x.shape[-1]) / sfreq

    ch_idx = select_channels_by_variance(x, n_channels=n_channels)
    x_sel = x[ch_idx]
    x_plot = zscore_for_plot(x_sel)
    offsets = np.arange(len(ch_idx))[::-1] * 3.0

    freqs, pxx = welch(x, fs=sfreq, nperseg=min(int(sfreq * 2), x.shape[-1]), axis=-1)
    psd_mean = pxx.mean(axis=0)
    psd_sel = pxx[ch_idx].mean(axis=0)
    mask = (freqs >= fmin) & (freqs <= fmax)

    # FFT amplitude, averaged across channels.
    fft_freqs = np.fft.rfftfreq(x.shape[-1], d=1.0 / sfreq)
    amp = np.abs(np.fft.rfft(x, axis=-1)).mean(axis=0)
    fft_mask = (fft_freqs >= fmin) & (fft_freqs <= fmax)

    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.25, 1.0, 1.0])

    ax0 = fig.add_subplot(gs[0, :])
    for j, ci in enumerate(ch_idx):
        ax0.plot(t, x_plot[j] + offsets[j], linewidth=0.9, label=f"ch {ci}")
    ax0.set_title(
        f"SSVEP single-trial EEG inspection | trial={trial_idx} | label={label} Hz | command={command}"
    )
    ax0.set_xlabel("Time (s)")
    ax0.set_ylabel("Selected channels, z-scored + offset")
    ax0.set_xlim(0, duration)
    ax0.grid(True, alpha=0.2)
    ax0.text(
        0.01, 0.98,
        "These are EEG time-series samples. The model receives this kind of trial-wise signal, not the label frequency itself.",
        transform=ax0.transAxes,
        va="top",
        fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.75),
    )

    ax1 = fig.add_subplot(gs[1, 0])
    mean_sel = x_sel.mean(axis=0)
    ax1.plot(t, mean_sel, linewidth=1.0)
    ax1.set_title("Mean waveform over selected high-variance channels")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Amplitude, arbitrary units")
    ax1.set_xlim(0, duration)
    ax1.grid(True, alpha=0.2)

    ax2 = fig.add_subplot(gs[1, 1])
    ax2.plot(fft_freqs[fft_mask], amp[fft_mask], linewidth=1.0)
    ax2.set_title("Average FFT amplitude across channels")
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Amplitude")
    ax2.grid(True, alpha=0.2)

    ax3 = fig.add_subplot(gs[2, 0])
    ax3.plot(freqs[mask], 10 * np.log10(psd_mean[mask] + 1e-20), label="all channels", linewidth=1.0)
    ax3.plot(freqs[mask], 10 * np.log10(psd_sel[mask] + 1e-20), label="selected channels", linewidth=1.0, linestyle="--")
    ax3.set_title("Welch PSD: target frequency and harmonics")
    ax3.set_xlabel("Frequency (Hz)")
    ax3.set_ylabel("PSD (dB)")
    ax3.grid(True, alpha=0.2)
    ax3.legend(fontsize=8)

    ax4 = fig.add_subplot(gs[2, 1])
    ax4.axis("off")
    info_lines = [
        "Dataset signal sanity-check",
        "",
        f"Trial index: {trial_idx}",
        f"X trial shape: {x.shape[0]} channels × {x.shape[1]} samples",
        f"Sampling rate: {sfreq:.2f} Hz",
        f"Duration: {duration:.2f} s",
        f"True label/frequency: {label} Hz",
        f"Mapped command: {command}",
        f"Selected channels: {', '.join(str(int(c)) for c in ch_idx)}",
    ]
    for col in ["subject", "session", "run"]:
        if col in meta.columns:
            info_lines.append(f"{col}: {meta.loc[trial_idx, col]}")
    info_lines.extend([
        "",
        "Interpretation:",
        "- Time plot: what the deep model can receive as input.",
        "- PSD/FFT: whether energy appears near the stimulus frequency.",
        "- Harmonic lines: f, 2f, 3f, ... when inside the plotted range.",
    ])
    ax4.text(0, 1, "\n".join(info_lines), va="top", fontsize=10)

    if np.isfinite(target_f) and target_f > 0:
        for ax in (ax2, ax3):
            harmonic = 1
            while harmonic * target_f <= fmax:
                f = harmonic * target_f
                if f >= fmin:
                    ax.axvline(f, linestyle=":" if harmonic > 1 else "-", linewidth=1.1)
                    ymax = ax.get_ylim()[1]
                    ax.text(f, ymax, f" {harmonic}f", rotation=90, va="top", fontsize=8)
                harmonic += 1

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def plot_class_psd_examples(
    X: np.ndarray,
    labels: np.ndarray,
    commands: np.ndarray,
    sfreq: float,
    out_path: Path,
    max_trials_per_class: int = 25,
    fmin: float = 4.0,
    fmax: float = 45.0,
) -> None:
    rng = np.random.default_rng(RANDOM_STATE)
    unique_labels = sorted(set(labels.astype(str).tolist()), key=lambda s: parse_float_label(s) if np.isfinite(parse_float_label(s)) else 9999)
    fig, ax = plt.subplots(figsize=(12, 6))

    for lab in unique_labels:
        idx = np.where(labels.astype(str) == lab)[0]
        if len(idx) == 0:
            continue
        if len(idx) > max_trials_per_class:
            idx = rng.choice(idx, size=max_trials_per_class, replace=False)
        psds = []
        for i in idx:
            x = detrend(X[i], axis=-1, type="constant")
            freqs, pxx = welch(x, fs=sfreq, nperseg=min(int(sfreq * 2), x.shape[-1]), axis=-1)
            psds.append(pxx.mean(axis=0))
        mean_psd = np.mean(psds, axis=0)
        mask = (freqs >= fmin) & (freqs <= fmax)
        cmd = str(commands[np.where(labels.astype(str) == lab)[0][0]]) if commands is not None else ""
        ax.plot(freqs[mask], 10 * np.log10(mean_psd[mask] + 1e-20), label=f"{lab} Hz → {cmd}")

    ax.set_title("Mean PSD by SSVEP class/frequency")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (dB), averaged over channels/trials")
    ax.grid(True, alpha=0.2)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Visualize SSVEP trial signals before deep training.")
    parser.add_argument("--npz", type=str, default="ssvep_processed/ssvep_dataset_raw_trials.npz")
    parser.add_argument("--metadata", type=str, default="ssvep_processed/ssvep_trial_metadata.csv")
    parser.add_argument("--results_dir", type=str, default="results/ssvep_signal_inspection")
    parser.add_argument("--trial_index", type=int, default=None, help="Absolute trial index. Overrides label/subject selection.")
    parser.add_argument("--label", type=str, default=None, help="Frequency label to inspect, e.g. 10.00")
    parser.add_argument("--subject", type=str, default=None, help="Subject id to inspect, if metadata contains subject.")
    parser.add_argument("--trial_in_class", type=int, default=0, help="Which matching trial to plot.")
    parser.add_argument("--n_channels", type=int, default=8, help="Number of high-variance channels to display.")
    parser.add_argument("--fmin", type=float, default=4.0)
    parser.add_argument("--fmax", type=float, default=45.0)
    parser.add_argument("--make_all_class_examples", action="store_true", help="Also create one single-trial panel per class.")
    args = parser.parse_args(argv)

    npz_path = Path(args.npz)
    meta_path = Path(args.metadata)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    X, y, labels, commands, sfreq, meta, id_to_label, id_to_command = load_data(npz_path, meta_path)
    if labels is None:
        raise RuntimeError("Could not find labels in NPZ or metadata.")
    if commands is None:
        commands = np.array([id_to_command.get(int(v), "unknown") for v in y]) if y is not None else np.array(["unknown"] * len(labels))

    print("=" * 80)
    print("SSVEP SIGNAL INSPECTION")
    print("=" * 80)
    print(f"Loaded X shape      : {X.shape}  (trials, channels, samples)")
    print(f"Sampling rate       : {sfreq:.2f} Hz")
    print(f"Duration per trial  : {X.shape[-1] / sfreq:.3f} s")
    print(f"Available labels    : {sorted(set(labels.astype(str).tolist()), key=lambda s: parse_float_label(s) if np.isfinite(parse_float_label(s)) else 9999)}")
    if "subject" in meta.columns:
        print(f"Available subjects  : {sorted(meta['subject'].astype(str).unique().tolist())[:30]}")

    trial_idx = choose_trial(labels, meta, args.label, args.subject, args.trial_index, args.trial_in_class)
    label = str(labels[trial_idx])
    command = str(commands[trial_idx])
    subject_part = f"_subject_{safe_name(str(meta.loc[trial_idx, 'subject']))}" if "subject" in meta.columns else ""
    out_path = results_dir / f"single_trial_{trial_idx}_label_{safe_name(label)}_{safe_name(command)}{subject_part}.png"
    plot_trial_panel(
        X=X,
        labels=labels,
        commands=commands,
        sfreq=sfreq,
        meta=meta,
        trial_idx=trial_idx,
        out_path=out_path,
        n_channels=args.n_channels,
        fmin=args.fmin,
        fmax=args.fmax,
    )

    psd_path = results_dir / "mean_psd_by_class_from_saved_trials.png"
    plot_class_psd_examples(
        X=X,
        labels=labels,
        commands=commands,
        sfreq=sfreq,
        out_path=psd_path,
        fmin=args.fmin,
        fmax=args.fmax,
    )

    all_paths: List[Path] = [out_path, psd_path]

    if args.make_all_class_examples:
        seen = []
        for lab in sorted(set(labels.astype(str).tolist()), key=lambda s: parse_float_label(s) if np.isfinite(parse_float_label(s)) else 9999):
            i = choose_trial(labels, meta, lab, args.subject, None, args.trial_in_class)
            cmd = str(commands[i])
            p = results_dir / f"single_trial_example_label_{safe_name(lab)}_{safe_name(cmd)}.png"
            plot_trial_panel(
                X=X, labels=labels, commands=commands, sfreq=sfreq, meta=meta,
                trial_idx=i, out_path=p, n_channels=args.n_channels,
                fmin=args.fmin, fmax=args.fmax,
            )
            seen.append(p)
        all_paths.extend(seen)

    summary_path = results_dir / "signal_inspection_summary.txt"
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("SSVEP signal inspection summary\n")
        f.write("===============================\n\n")
        f.write(f"X shape: {X.shape}\n")
        f.write(f"Sampling rate: {sfreq:.2f} Hz\n")
        f.write(f"Trial duration: {X.shape[-1] / sfreq:.3f} s\n")
        f.write(f"Selected trial: {trial_idx}\n")
        f.write(f"Selected label/frequency: {label}\n")
        f.write(f"Selected command: {command}\n")
        if "subject" in meta.columns:
            f.write(f"Selected subject: {meta.loc[trial_idx, 'subject']}\n")
        f.write("\nSaved figures:\n")
        for p in all_paths:
            f.write(f"- {p}\n")

    print("\nSelected trial:")
    print(f"trial_index        : {trial_idx}")
    print(f"label/frequency    : {label}")
    print(f"command            : {command}")
    if "subject" in meta.columns:
        print(f"subject            : {meta.loc[trial_idx, 'subject']}")
    print("\nSaved:")
    for p in all_paths:
        print(f"- {p}")
    print(f"- {summary_path}")
    print("\nUse these plots before training to verify that trials and target-frequency PSDs look plausible.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
