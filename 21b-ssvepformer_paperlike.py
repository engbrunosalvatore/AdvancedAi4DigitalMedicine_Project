#!/usr/bin/env python3

# ======================================================================
# 21b - SSVEPFORMER PAPER-LIKE: MIXED-SUBJECT E LOSO COMPLETA
# ======================================================================
# Progetto: EEG-Based Assistive Command Selection in Digital Medicine
#
# Questo script addestra SSVEPformer sui dataset di riferimento del progetto:
# Nakanishi2015 (12 target, 9 soggetti locali) e Wang2016 (40 target, 34
# soggetti locali). MAMEM1 resta riservato principalmente all'EDA.
#
# Riferimento: Chen et al., Neural Networks 164 (2023), 521-534.
# DOI: 10.1016/j.neunet.2023.04.045
# Preprint: https://arxiv.org/abs/2210.04172
#
# ARCHITETTURA
# ------------
# EEG (B,C,T) -> FFT complessa -> concat[Re,Im] lungo F -> (B,C,F)
# -> Conv1d C->2C, k=1 -> 2 sub-encoder residuali, ciascuno con:
#    CNN: LayerNorm -> Conv1d(k=31) -> LN -> GELU -> Dropout -> residual
#    MLP: LayerNorm -> Linear(F,F) -> GELU -> Dropout -> residual
# -> Flatten -> Linear(2*C*F,6*N) -> Linear(6*N,N) -> logits.
#
# Correzioni rispetto agli script storici:
# 1. Re e Im sono concatenate lungo F, non lungo C.
# 2. L'MLP applica Linear(F->F) separatamente per canale; non 2C->2C.
#
# PROTOCOLLI
# ----------
# mixed-subject: split trial-level stratificato; gli stessi soggetti possono
# apparire in train e test. È within-distribution, non subject-independent.
#
# loso: LOSO completa. Un soggetto di outer training è inner validation per
# selezionare le epoche. Il modello finale è reinizializzato e rifittato su
# tutto l'outer training. L'outer test non guida scaler, epoche o scheduler.
#
# Le trasformazioni train-dependent sono fitted soltanto sul training. La
# frequenza di stimolazione è il label, non una feature aggiunta all'input.
#
# ADATTAMENTO AL PROGETTO
# -----------------------
# Di default si usano epoch locali completi, banda 5-45 Hz e tutti i canali
# locali. Il paper usa fino a 1 s, 8-64 Hz e nove canali posteriori per Wang:
# questi risultati sono "paper-like project-adapted", non replica numerica.
#
# OUTPUT
# ------
# Sono salvati: diagramma dell'architettura PNG/PDF, layer shapes, parametri,
# split, scaler, history per epoca, checkpoint opzionali, predizioni, metriche,
# confusion matrix, ROC, reliability plot, risultati subject-wise, bootstrap
# subject-level e manifest completo.
# ======================================================================

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import random
import shutil
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Dataset


DATASET_CONFIGS: dict[str, dict[str, Any]] = {
    "nakanishi2015": {
        "canonical_name": "Nakanishi2015",
        "npz": Path("ssvep_processed_nakanishi2015/ssvep_dataset_raw_trials.npz"),
        "metadata": Path("ssvep_processed_nakanishi2015/ssvep_trial_metadata.csv"),
        "manifest": Path("results_new/dataset_inventory/ssvep/nakanishi2015/dataset_manifest.json"),
        "output": Path("results_new/ssvep/ssvepformer/nakanishi2015"),
        "expected_local_subjects": 9,
        "expected_classes": 12,
    },
    "wang2016": {
        "canonical_name": "Wang2016",
        "npz": Path("ssvep_processed_wang2016/ssvep_dataset_raw_trials.npz"),
        "metadata": Path("ssvep_processed_wang2016/ssvep_trial_metadata.csv"),
        "manifest": Path("results_new/dataset_inventory/ssvep/wang2016/dataset_manifest.json"),
        "output": Path("results_new/ssvep/ssvepformer/wang2016"),
        "expected_local_subjects": 34,
        "expected_classes": 40,
    },
}

METRIC_COLUMNS = [
    "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "kappa",
    "macro_ovr_roc_auc", "log_loss", "multiclass_brier", "ece",
]


@dataclass(frozen=True)
class ArchitectureConfig:
    n_subencoders: int = 2
    kernel_size: int = 31
    dropout: float = 0.5
    hidden_multiplier: int = 6


@dataclass(frozen=True)
class TrainingConfig:
    max_epochs: int = 150
    patience: int = 30
    min_delta: float = 1e-5
    batch_size: int = 128
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    momentum: float = 0.9
    optimizer: str = "sgd"
    label_smoothing: float = 0.0
    gradient_clip_norm: float = 1.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SSVEPformer paper-like, leakage-safe, multi-seed, mixed-subject e LOSO completa."
    )
    parser.add_argument("--dataset", choices=sorted(DATASET_CONFIGS), default="nakanishi2015")
    parser.add_argument("--input-npz", "--input_npz", dest="input_npz", type=Path)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--inventory-manifest", "--inventory_manifest", dest="inventory_manifest", type=Path)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=Path)
    parser.add_argument("--protocol", choices=["mixed-subject", "loso", "both"], default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--validation-size", type=float, default=0.20)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=128)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--early-metric", choices=["val_loss", "val_accuracy", "val_macro_f1"], default="val_macro_f1")
    parser.add_argument("--n-subencoders", "--n_subencoders", dest="n_subencoders", type=int, default=2)
    parser.add_argument("--kernel-size", "--kernel_size", dest="kernel_size", type=int, default=31)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--hidden-multiplier", type=int, default=6)
    parser.add_argument("--fft-fmin", "--fft_fmin", dest="fft_fmin", type=float, default=5.0)
    parser.add_argument("--fft-fmax", "--fft_fmax", dest="fft_fmax", type=float, default=45.0)
    parser.add_argument("--fft-resolution", type=float, default=None)
    parser.add_argument("--spectrum-mode", choices=["complex", "logmag"], default="complex")
    parser.add_argument("--crop-start-seconds", type=float, default=0.0)
    parser.add_argument("--crop-seconds", type=float, default=None)
    parser.add_argument("--channel-indices", nargs="+", type=int, default=None)
    parser.add_argument("--fft-chunk-size", type=int, default=64)
    parser.add_argument("--scaler-chunk-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--figure-dpi", type=int, default=300)
    parser.add_argument("--print-every", type=int, default=1)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--save-models", "--save_models", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--skip-input-hash-check", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.seeds = list(dict.fromkeys(args.seeds))
    if not args.seeds:
        parser.error("Specificare almeno un seed.")
    for name in ["epochs", "patience", "batch_size", "n_subencoders", "kernel_size",
                 "hidden_multiplier", "fft_chunk_size", "scaler_chunk_size",
                 "calibration_bins", "bootstrap_iterations", "figure_dpi", "print_every"]:
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} deve essere >= 1.")
    if args.kernel_size % 2 == 0:
        parser.error("--kernel-size deve essere dispari.")
    if not 0 <= args.dropout < 1 or not 0 <= args.label_smoothing < 1:
        parser.error("Dropout e label smoothing devono appartenere a [0,1).")
    if not 0 < args.test_size < 0.5 or not 0 < args.validation_size < 0.5:
        parser.error("Test e validation size devono appartenere a (0,0.5).")
    if not 0 < args.fft_fmin < args.fft_fmax:
        parser.error("Richiesto 0 < fft-fmin < fft-fmax.")
    if args.crop_start_seconds < 0 or (args.crop_seconds is not None and args.crop_seconds <= 0):
        parser.error("Crop temporale non valido.")
    if args.fft_resolution is not None and args.fft_resolution <= 0:
        parser.error("--fft-resolution deve essere > 0.")
    if args.strict and args.skip_input_hash_check:
        parser.error("--strict non consente --skip-input-hash-check.")
    return args


def requested_protocols(value: str) -> list[str]:
    return {"mixed-subject": ["mixed_subject"], "loso": ["loso"], "both": ["mixed_subject", "loso"]}[value]


def print_header(title: str) -> None:
    print("\n" + "=" * 92, flush=True)
    print(title, flush=True)
    print("=" * 92, flush=True)


def json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): json_sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_sanitize(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def save_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def preflight_output(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output non vuoto: {path}. Usare --overwrite.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_device(args: argparse.Namespace) -> tuple[torch.device, dict[str, Any]]:
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile: eseguire dentro un job Slurm GPU.")
    name = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if name == "auto":
        name = "cpu"
    device = torch.device(name)
    info = {
        "device": str(device), "cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__, "torch_cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "gpu_memory_gib": torch.cuda.get_device_properties(0).total_memory / 1024**3 if device.type == "cuda" else None,
        "amp_enabled": bool(args.amp and device.type == "cuda"),
    }
    return device, info


def normalize_subject(value: Any) -> str:
    text = str(value).strip()
    try:
        number = float(text)
        if np.isfinite(number) and abs(number - round(number)) < 1e-10:
            return str(int(round(number)))
    except ValueError:
        pass
    return text


def normalize_label(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value).strip()
    try:
        number = float(text)
        if abs(number - round(number)) < 1e-10:
            return str(int(round(number)))
        return f"{number:.8f}".rstrip("0").rstrip(".")
    except ValueError:
        return text


def numeric_sort_key(value: Any) -> tuple[int, float | str]:
    text = normalize_label(value)
    try:
        return 0, float(text)
    except ValueError:
        return 1, text


def check_row(check: str, category: str, severity: str, expected: Any,
              observed: Any, passed: bool, detail: str) -> dict[str, Any]:
    return {"check": check, "category": category, "severity": severity,
            "expected": expected, "observed": observed, "passed": bool(passed), "detail": detail}


def save_figure_pair(figure: plt.Figure, directory: Path, stem: str, dpi: int) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    png, pdf = directory / f"{stem}.png", directory / f"{stem}.pdf"
    figure.savefig(png, dpi=dpi, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return [png, pdf]


def load_dataset(npz_path: Path, metadata_path: Path) -> dict[str, Any]:
    if not npz_path.is_file() or not metadata_path.is_file():
        raise FileNotFoundError(f"Input mancanti: {npz_path} | {metadata_path}")
    with np.load(npz_path, allow_pickle=False) as archive:
        missing = [key for key in ["X", "y", "sfreq"] if key not in archive.files]
        if missing:
            raise KeyError(f"Chiavi NPZ obbligatorie mancanti: {missing}")
        X = np.asarray(archive["X"], dtype=np.float32)
        y = np.asarray(archive["y"]).reshape(-1)
        sfreq = float(np.asarray(archive["sfreq"]).reshape(-1)[0])
    return {"X": X, "y_raw": y, "sfreq": sfreq, "metadata": pd.read_csv(metadata_path)}


def validate_dataset(data: dict[str, Any], dataset_key: str, npz_path: Path,
                     metadata_path: Path, manifest_path: Path, skip_hash: bool
                     ) -> tuple[dict[str, Any], pd.DataFrame]:
    config = DATASET_CONFIGS[dataset_key]
    X, y_raw, metadata, sfreq = data["X"], data["y_raw"], data["metadata"].copy(), data["sfreq"]
    checks: list[dict[str, Any]] = []
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest codice 19 non trovato: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    status = str(manifest.get("status", "missing"))
    accepted = status in {"complete_and_validated", "complete_with_reference_deviations"}
    checks.append(check_row("inventory_manifest_status", "provenance", "critical",
                            "validated", status, accepted, "Inventario codice 19."))
    manifest_dataset = manifest.get("dataset", {}).get("key")
    checks.append(check_row("dataset_identity", "provenance", "critical",
                            config["canonical_name"], manifest_dataset,
                            manifest_dataset == config["canonical_name"], "Identità dataset."))
    manifest_shape = manifest.get("local_observation", {}).get("shape_trials_channels_samples")
    checks.append(check_row("shape_matches_inventory", "provenance", "critical",
                            manifest_shape, list(X.shape), list(X.shape) == manifest_shape, "Shape locale."))
    if not skip_hash:
        npz_hash, metadata_hash = sha256_file(npz_path), sha256_file(metadata_path)
        expected_npz = manifest.get("input_files", {}).get("npz", {}).get("sha256")
        expected_meta = manifest.get("input_files", {}).get("metadata", {}).get("sha256")
        checks.extend([
            check_row("npz_sha256_matches_inventory", "provenance", "critical", expected_npz,
                      npz_hash, bool(expected_npz and npz_hash == expected_npz), "Hash segnale."),
            check_row("metadata_sha256_matches_inventory", "provenance", "critical", expected_meta,
                      metadata_hash, bool(expected_meta and metadata_hash == expected_meta), "Hash metadata."),
        ])
    else:
        npz_hash = metadata_hash = None
        checks.append(check_row("input_hash_check", "provenance", "information", "SHA-256",
                                "skipped", True, "Non usare per risultati finali."))
    if X.ndim != 3:
        raise ValueError(f"X deve essere 3-D, osservato {X.shape}")
    n_trials = len(X)
    y_numeric = pd.to_numeric(pd.Series(y_raw), errors="coerce")
    y_valid = bool(len(y_raw) == n_trials and y_numeric.notna().all() and np.allclose(y_numeric, np.round(y_numeric)))
    y = y_numeric.to_numpy(np.int64) if y_valid else np.array([], dtype=np.int64)
    finite = bool(np.isfinite(X).all())
    checks.extend([
        check_row("target_alignment", "structure", "critical", n_trials, len(y_raw), y_valid, "Un target per trial."),
        check_row("metadata_alignment", "structure", "critical", n_trials, len(metadata), len(metadata) == n_trials, "Una riga per trial."),
        check_row("finite_signal", "signal", "critical", True, finite, finite, "NaN/inf non ammessi."),
        check_row("sampling_frequency", "signal", "critical", ">0", sfreq, bool(np.isfinite(sfreq) and sfreq > 0), "Sfreq NPZ."),
    ])
    required = {"trial_index", "label_id", "label", "subject"}
    missing = sorted(required.difference(metadata.columns))
    checks.append(check_row("metadata_required_columns", "metadata", "critical", sorted(required),
                            missing or "all_present", not missing, "Identità trial/classi/soggetti."))
    if missing:
        raise ValueError(f"Colonne metadata mancanti: {missing}")
    trial_index = pd.to_numeric(metadata["trial_index"], errors="coerce")
    trial_ok = bool(len(metadata) == n_trials and trial_index.notna().all()
                    and np.allclose(trial_index, np.round(trial_index))
                    and not trial_index.duplicated().any()
                    and set(trial_index.to_numpy(int)) == set(range(n_trials)))
    checks.append(check_row("canonical_trial_index", "metadata", "critical",
                            f"permutation 0..{n_trials-1}", "valid" if trial_ok else "invalid",
                            trial_ok, "Riordino canonico."))
    if trial_ok:
        metadata["trial_index"] = trial_index.to_numpy(int)
        metadata = metadata.sort_values("trial_index", kind="stable").reset_index(drop=True)
    metadata["subject"] = metadata["subject"].map(normalize_subject)
    metadata["label"] = metadata["label"].map(normalize_label)
    metadata_y = pd.to_numeric(metadata["label_id"], errors="coerce")
    label_match = bool(y_valid and metadata_y.notna().all()
                       and np.array_equal(metadata_y.to_numpy(np.int64), y))
    checks.append(check_row("metadata_label_id_matches_y", "metadata", "critical", True,
                            label_match, label_match, "Target trial-wise."))
    if metadata_y.notna().all():
        metadata["label_id"] = metadata_y.to_numpy(np.int64)
    class_ids = sorted(np.unique(y).tolist()) if y_valid else []
    contiguous = class_ids == list(range(len(class_ids)))
    checks.append(check_row("contiguous_class_ids", "target", "critical",
                            list(range(len(class_ids))), class_ids, contiguous, "Softmax ID 0..N-1."))
    n_subjects, n_classes = metadata["subject"].nunique(), len(class_ids)
    checks.extend([
        check_row("local_subject_count", "reference", "reference", config["expected_local_subjects"],
                  n_subjects, n_subjects == config["expected_local_subjects"], "Profilo locale."),
        check_row("local_class_count", "reference", "critical", config["expected_classes"],
                  n_classes, n_classes == config["expected_classes"], "Target locali."),
        check_row("frequency_is_target_not_feature", "interpretation", "information", True, True, True,
                  "La frequenza non viene concatenata all'input."),
    ])
    data.update({
        "y": y, "metadata": metadata, "class_ids": class_ids,
        "class_names": [str(metadata.loc[metadata["label_id"].eq(i), "label"].iloc[0]) for i in class_ids],
        "subjects": sorted(metadata["subject"].unique().tolist(), key=numeric_sort_key),
        "npz_sha256": npz_hash, "metadata_sha256": metadata_hash,
        "inventory_manifest_status": status,
    })
    return data, pd.DataFrame(checks)


def resolve_channels(requested: Optional[list[int]], n_channels: int) -> np.ndarray:
    if requested is None:
        return np.arange(n_channels, dtype=int)
    channels = np.array(sorted(set(requested)), dtype=int)
    if not len(channels) or channels.min() < 0 or channels.max() >= n_channels:
        raise ValueError(f"Canali fuori range 0..{n_channels-1}: {channels.tolist()}")
    return channels


def crop_epochs(X: np.ndarray, sfreq: float, start_seconds: float,
                duration_seconds: Optional[float]) -> tuple[np.ndarray, dict[str, Any]]:
    start = int(round(start_seconds * sfreq))
    stop = X.shape[-1] if duration_seconds is None else start + int(round(duration_seconds * sfreq))
    if start < 0 or start >= X.shape[-1] or stop <= start or stop > X.shape[-1]:
        raise ValueError(f"Crop [{start}:{stop}] non valido su {X.shape[-1]} campioni.")
    cropped = X[:, :, start:stop]
    return cropped, {"start_sample": start, "stop_sample_exclusive": stop,
                     "n_samples": cropped.shape[-1], "start_seconds": start / sfreq,
                     "duration_seconds": cropped.shape[-1] / sfreq,
                     "full_epoch_used": duration_seconds is None and start == 0}


def compute_spectral_representation(X: np.ndarray, sfreq: float, fmin: float, fmax: float,
                                    spectrum_mode: str, fft_resolution: Optional[float],
                                    chunk_size: int) -> tuple[np.ndarray, dict[str, Any]]:
    """FFT label-independent; complex concatena Re e Im sull'ultimo asse F."""
    n_trials, n_channels, n_samples = X.shape
    n_fft = n_samples if fft_resolution is None else max(n_samples, int(round(sfreq / fft_resolution)))
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sfreq)
    mask = (frequencies >= fmin) & (frequencies <= fmax)
    selected = frequencies[mask]
    if not len(selected):
        raise ValueError(f"Nessun bin FFT in {fmin}-{fmax} Hz.")
    n_features = len(selected) * (2 if spectrum_mode == "complex" else 1)
    output = np.empty((n_trials, n_channels, n_features), dtype=np.float32)
    for start in range(0, n_trials, chunk_size):
        stop = min(start + chunk_size, n_trials)
        spectrum = np.fft.rfft(X[start:stop].astype(np.float32, copy=False), n=n_fft, axis=-1) / float(n_samples)
        spectrum = spectrum[:, :, mask]
        if spectrum_mode == "complex":
            output[start:stop] = np.concatenate([spectrum.real, spectrum.imag], axis=-1).astype(np.float32, copy=False)
        else:
            output[start:stop] = np.log1p(np.abs(spectrum)).astype(np.float32, copy=False)
        if stop % 1000 == 0 or stop == n_trials:
            print(f"  FFT representation: {stop}/{n_trials} trials", flush=True)
    info = {
        "spectrum_mode": spectrum_mode, "n_fft": n_fft,
        "actual_fft_resolution_hz": float(frequencies[1] - frequencies[0]),
        "requested_fft_resolution_hz": fft_resolution,
        "fft_fmin_hz": fmin, "fft_fmax_hz": fmax,
        "selected_frequency_bins_hz": selected.astype(float),
        "n_physical_frequency_bins": len(selected), "n_spectral_features": n_features,
        "complex_concatenation_axis": "spectral_feature_axis" if spectrum_mode == "complex" else None,
    }
    return output, info


def fit_spectral_scaler(X: np.ndarray, indices: np.ndarray, chunk_size: int,
                        epsilon: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    total = np.zeros(X.shape[1:], dtype=np.float64)
    squared = np.zeros(X.shape[1:], dtype=np.float64)
    count = 0
    for start in range(0, len(indices), chunk_size):
        batch = X[indices[start:start + chunk_size]].astype(np.float64, copy=False)
        total += batch.sum(axis=0)
        squared += np.square(batch).sum(axis=0)
        count += len(batch)
    mean = total / count
    variance = np.maximum(squared / count - np.square(mean), 0)
    std = np.sqrt(variance)
    std[std < epsilon] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def apply_spectral_scaler(X: np.ndarray, indices: np.ndarray, mean: np.ndarray,
                          std: np.ndarray, chunk_size: int) -> np.ndarray:
    output = np.empty((len(indices), *X.shape[1:]), dtype=np.float32)
    for start in range(0, len(indices), chunk_size):
        stop = min(start + chunk_size, len(indices))
        output[start:stop] = ((X[indices[start:stop]] - mean[None]) / std[None]).astype(np.float32, copy=False)
    return output


class SpectralDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        self.y = torch.from_numpy(np.asarray(y, dtype=np.int64))
    def __len__(self) -> int:
        return len(self.y)
    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.y[index]


class SpectralMLP(nn.Module):
    """Linear(F->F) sull'ultimo asse, indipendente per ogni canale."""
    def __init__(self, n_spectral_features: int):
        super().__init__()
        self.linear = nn.Linear(n_spectral_features, n_spectral_features)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class SSVEPformerSubEncoder(nn.Module):
    def __init__(self, n_features: int, n_spectral_features: int,
                 kernel_size: int, dropout: float):
        super().__init__()
        self.cnn_norm1 = nn.LayerNorm(n_spectral_features)
        self.cnn_conv = nn.Conv1d(n_features, n_features, kernel_size,
                                  padding=kernel_size // 2, bias=True)
        self.cnn_norm2 = nn.LayerNorm(n_spectral_features)
        self.cnn_activation = nn.GELU()
        self.cnn_dropout = nn.Dropout(dropout)
        self.mlp_norm = nn.LayerNorm(n_spectral_features)
        self.spectral_mlp = SpectralMLP(n_spectral_features)
        self.mlp_activation = nn.GELU()
        self.mlp_dropout = nn.Dropout(dropout)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.cnn_dropout(self.cnn_activation(self.cnn_norm2(self.cnn_conv(self.cnn_norm1(x))))) + residual
        residual = x
        return self.mlp_dropout(self.mlp_activation(self.spectral_mlp(self.mlp_norm(x)))) + residual


class SSVEPformerPaperLike(nn.Module):
    def __init__(self, input_channels: int, n_spectral_features: int,
                 n_classes: int, config: ArchitectureConfig):
        super().__init__()
        self.input_channels, self.n_spectral_features, self.n_classes = input_channels, n_spectral_features, n_classes
        self.n_features = 2 * input_channels
        self.hidden_dim = config.hidden_multiplier * n_classes
        self.channel_combination = nn.Sequential(
            nn.Conv1d(input_channels, self.n_features, 1, bias=True),
            nn.LayerNorm(n_spectral_features), nn.GELU(), nn.Dropout(config.dropout))
        self.encoder = nn.Sequential(*[
            SSVEPformerSubEncoder(self.n_features, n_spectral_features,
                                  config.kernel_size, config.dropout)
            for _ in range(config.n_subencoders)])
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(config.dropout),
            nn.Linear(self.n_features * n_spectral_features, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim), nn.GELU(), nn.Dropout(config.dropout),
            nn.Linear(self.hidden_dim, n_classes))
        self.reset_parameters()
    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Linear)):
                nn.init.normal_(module.weight, 0.0, 0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(self.channel_combination(x)))


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def parameter_table(model: nn.Module) -> pd.DataFrame:
    return pd.DataFrame([{"parameter": name, "shape": "x".join(map(str, p.shape)),
                          "n_parameters": int(p.numel()), "trainable": bool(p.requires_grad)}
                         for name, p in model.named_parameters()])


def tensor_shape(value: Any) -> str:
    if isinstance(value, torch.Tensor):
        return "(" + ", ".join(map(str, value.shape)) + ")"
    if isinstance(value, (list, tuple)):
        return " | ".join(tensor_shape(v) for v in value)
    return type(value).__name__


def architecture_layer_table(model: nn.Module, input_shape: tuple[int, int, int]) -> pd.DataFrame:
    rows, hooks = [], []
    def make_hook(name: str):
        def hook(module: nn.Module, inputs: tuple[Any, ...], output: Any) -> None:
            rows.append({"order": len(rows) + 1, "module": name,
                         "type": module.__class__.__name__, "input_shape": tensor_shape(inputs),
                         "output_shape": tensor_shape(output),
                         "own_parameters": int(sum(p.numel() for p in module.parameters(recurse=False)))})
        return hook
    for name, module in model.named_modules():
        if name and not any(module.children()):
            hooks.append(module.register_forward_hook(make_hook(name)))
    model.eval()
    with torch.no_grad():
        model(torch.zeros(input_shape, dtype=torch.float32))
    for hook in hooks:
        hook.remove()
    return pd.DataFrame(rows)


def plot_architecture(input_channels: int, n_spectral_features: int, n_classes: int,
                      config: ArchitectureConfig, n_parameters: int,
                      output_dir: Path, dpi: int) -> list[Path]:
    blocks = [
        ("EEG epoch", "B × C × T", "#DCEAF7"),
        ("Complex FFT", f"B × {input_channels} × {n_spectral_features}", "#D9EAD3"),
        ("Channel combination", f"Conv1d 1×1\nC → {2*input_channels}", "#FFF2CC"),
        ("SSVEPformer encoder", f"{config.n_subencoders} × [CNN residual + MLP F→F]", "#FCE5CD"),
        ("MLP head", f"Flatten → {config.hidden_multiplier*n_classes} → {n_classes}", "#EADCF8"),
        ("Target logits", f"B × {n_classes}", "#F4CCCC"),
    ]
    figure, axis = plt.subplots(figsize=(15, 4.8))
    axis.set_xlim(0, len(blocks) * 2.2); axis.set_ylim(0, 3.5); axis.axis("off")
    for i, (title, detail, color) in enumerate(blocks):
        x = i * 2.2 + 0.1
        axis.add_patch(plt.Rectangle((x, 1.1), 1.75, 1.25, facecolor=color,
                                     edgecolor="#333333", linewidth=1.2))
        axis.text(x + .875, 1.88, title, ha="center", va="center", fontsize=10, weight="bold")
        axis.text(x + .875, 1.42, detail, ha="center", va="center", fontsize=8.5)
        if i < len(blocks) - 1:
            axis.annotate("", xy=(x + 2.12, 1.72), xytext=(x + 1.77, 1.72),
                          arrowprops={"arrowstyle": "->", "linewidth": 1.4})
    axis.text(.1, 3.05, "SSVEPformer paper-like project-adapted — executable architecture",
              fontsize=15, weight="bold")
    axis.text(.1, 2.70, f"Trainable parameters: {n_parameters:,} | frequency is target, not an appended feature",
              fontsize=10)
    figure.tight_layout()
    return save_figure_pair(figure, output_dir, "ssvepformer_architecture", dpi)


def make_outer_units(protocol: str, y: np.ndarray, metadata: pd.DataFrame,
                     test_size: float, split_seed: int) -> list[dict[str, Any]]:
    indices = np.arange(len(y), dtype=int)
    if protocol == "mixed_subject":
        train_idx, test_idx = train_test_split(indices, test_size=test_size,
                                                random_state=split_seed, stratify=y)
        return [{"unit_id": "mixed_subject_split", "outer_fold": 1,
                 "held_out_subject": None, "outer_train_indices": np.sort(train_idx),
                 "outer_test_indices": np.sort(test_idx)}]
    subjects = sorted(metadata["subject"].unique(), key=numeric_sort_key)
    groups = metadata["subject"].to_numpy(str)
    return [{"unit_id": f"fold_{fold:02d}_subject_{subject}", "outer_fold": fold,
             "held_out_subject": str(subject), "outer_train_indices": indices[groups != str(subject)],
             "outer_test_indices": indices[groups == str(subject)]}
            for fold, subject in enumerate(subjects, start=1)]


def make_inner_split(protocol: str, unit: dict[str, Any], y: np.ndarray,
                     metadata: pd.DataFrame, validation_size: float,
                     split_seed: int) -> tuple[np.ndarray, np.ndarray, Optional[str]]:
    outer_train = unit["outer_train_indices"]
    if protocol == "mixed_subject":
        train_idx, val_idx = train_test_split(outer_train, test_size=validation_size,
                                               random_state=split_seed + 1,
                                               stratify=y[outer_train])
        return np.sort(train_idx), np.sort(val_idx), None
    training_subjects = sorted(metadata.iloc[outer_train]["subject"].astype(str).unique(), key=numeric_sort_key)
    validation_subject = training_subjects[(unit["outer_fold"] - 1) % len(training_subjects)]
    groups = metadata["subject"].astype(str).to_numpy()
    return (outer_train[groups[outer_train] != validation_subject],
            outer_train[groups[outer_train] == validation_subject], validation_subject)


def validate_split(protocol: str, unit: dict[str, Any], inner_train: np.ndarray,
                   inner_val: np.ndarray, metadata: pd.DataFrame) -> list[dict[str, Any]]:
    outer_train, outer_test = unit["outer_train_indices"], unit["outer_test_indices"]
    outer_disjoint = len(np.intersect1d(outer_train, outer_test)) == 0
    inner_disjoint = len(np.intersect1d(inner_train, inner_val)) == 0
    partition = np.array_equal(np.sort(np.union1d(inner_train, inner_val)), np.sort(outer_train))
    rows = [
        check_row("outer_train_test_disjoint", "split", "critical", True, outer_disjoint, outer_disjoint, unit["unit_id"]),
        check_row("inner_train_validation_disjoint", "split", "critical", True, inner_disjoint, inner_disjoint, unit["unit_id"]),
        check_row("inner_partition_outer_train", "split", "critical", len(outer_train),
                  len(np.union1d(inner_train, inner_val)), partition, unit["unit_id"]),
    ]
    if protocol == "loso":
        outer_subject_disjoint = set(metadata.iloc[outer_train]["subject"].astype(str)).isdisjoint(
            set(metadata.iloc[outer_test]["subject"].astype(str)))
        inner_subject_disjoint = set(metadata.iloc[inner_train]["subject"].astype(str)).isdisjoint(
            set(metadata.iloc[inner_val]["subject"].astype(str)))
        rows.extend([
            check_row("outer_subject_disjoint", "split", "critical", True,
                      outer_subject_disjoint, outer_subject_disjoint, unit["unit_id"]),
            check_row("inner_subject_disjoint", "split", "critical", True,
                      inner_subject_disjoint, inner_subject_disjoint, unit["unit_id"]),
        ])
    return rows


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    try:
        return torch.amp.autocast(device_type=device.type, enabled=True)
    except AttributeError:
        return torch.cuda.amp.autocast(enabled=True)


def make_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
                num_workers: int, pin_memory: bool, seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(SpectralDataset(X, y), batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=pin_memory,
                      persistent_workers=bool(num_workers > 0), generator=generator)


def build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    if config.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=config.learning_rate,
                               momentum=config.momentum, weight_decay=config.weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                             weight_decay=config.weight_decay)


def run_epoch(model: nn.Module, loader: DataLoader, criterion: nn.Module,
              optimizer: Optional[torch.optim.Optimizer], device: torch.device,
              amp_enabled: bool, gradient_clip_norm: float) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    scaler = make_grad_scaler(amp_enabled and training)
    total_loss, total_count, y_true, y_pred = 0.0, 0, [], []
    context = nullcontext() if training else torch.no_grad()
    with context:
        for features, targets in loader:
            features, targets = features.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, amp_enabled):
                logits = model(features)
                loss = criterion(logits, targets)
            if training:
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                if gradient_clip_norm > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
                scaler.step(optimizer); scaler.update()
            total_loss += float(loss.detach().cpu()) * len(targets); total_count += len(targets)
            y_true.extend(targets.detach().cpu().tolist())
            y_pred.extend(logits.argmax(1).detach().cpu().tolist())
    return {"loss": total_loss / max(total_count, 1),
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0))}


@torch.no_grad()
def predict_probabilities(model: nn.Module, loader: DataLoader, device: torch.device,
                          amp_enabled: bool) -> tuple[np.ndarray, np.ndarray]:
    model.eval(); probabilities, targets = [], []
    for features, labels in loader:
        features = features.to(device, non_blocking=True)
        with autocast_context(device, amp_enabled):
            logits = model(features)
        probabilities.append(torch.softmax(logits, 1).cpu().numpy()); targets.append(labels.numpy())
    return np.concatenate(targets), np.concatenate(probabilities)


def early_score(row: dict[str, float], metric: str) -> float:
    return -row["val_loss"] if metric == "val_loss" else row["val_accuracy"] if metric == "val_accuracy" else row["val_macro_f1"]


def train_with_selection(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader,
                         training: TrainingConfig, device: torch.device, amp_enabled: bool,
                         early_metric: str, print_every: int, prefix: str
                         ) -> tuple[pd.DataFrame, int, float]:
    criterion = nn.CrossEntropyLoss(label_smoothing=training.label_smoothing)
    optimizer = build_optimizer(model, training)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=.5, patience=max(5, training.patience // 4), min_lr=1e-6)
    best_score, best_epoch, stale, rows = -float("inf"), 1, 0, []
    for epoch in range(1, training.max_epochs + 1):
        lr = float(optimizer.param_groups[0]["lr"])
        train = run_epoch(model, train_loader, criterion, optimizer, device, amp_enabled, training.gradient_clip_norm)
        val = run_epoch(model, val_loader, criterion, None, device, amp_enabled, training.gradient_clip_norm)
        row = {"epoch": epoch, "learning_rate": lr,
               **{f"train_{k}": v for k, v in train.items()}, **{f"val_{k}": v for k, v in val.items()}}
        rows.append(row); score = early_score(row, early_metric)
        improved = score > best_score + training.min_delta
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
        else:
            stale += 1
        scheduler.step(score)
        if epoch == 1 or epoch % print_every == 0 or improved:
            print(f"{prefix} epoch={epoch:03d} lr={lr:.2e} train_loss={train['loss']:.4f} "
                  f"train_acc={train['accuracy']:.4f} val_loss={val['loss']:.4f} "
                  f"val_acc={val['accuracy']:.4f} val_macro_f1={val['macro_f1']:.4f}" + (" *" if improved else ""), flush=True)
        if stale >= training.patience:
            print(f"{prefix} early-stop epoch={epoch}; selected_epoch={best_epoch}", flush=True)
            break
    return pd.DataFrame(rows), best_epoch, best_score


def refit_for_selected_epochs(model: nn.Module, loader: DataLoader, training: TrainingConfig,
                              device: torch.device, amp_enabled: bool, selected_epoch: int,
                              learning_rate_schedule: list[float], print_every: int,
                              prefix: str) -> pd.DataFrame:
    criterion, optimizer, rows = nn.CrossEntropyLoss(label_smoothing=training.label_smoothing), build_optimizer(model, training), []
    for epoch in range(1, selected_epoch + 1):
        lr = learning_rate_schedule[min(epoch - 1, len(learning_rate_schedule) - 1)]
        for group in optimizer.param_groups:
            group["lr"] = lr
        metrics = run_epoch(model, loader, criterion, optimizer, device, amp_enabled, training.gradient_clip_norm)
        rows.append({"epoch": epoch, "learning_rate": lr, **metrics})
        if epoch == 1 or epoch % print_every == 0 or epoch == selected_epoch:
            print(f"{prefix} epoch={epoch:03d}/{selected_epoch:03d} lr={lr:.2e} "
                  f"loss={metrics['loss']:.4f} acc={metrics['accuracy']:.4f} "
                  f"macro_f1={metrics['macro_f1']:.4f}", flush=True)
    return pd.DataFrame(rows)


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray,
                               n_bins: int) -> tuple[float, pd.DataFrame]:
    confidence, predicted = probabilities.max(1), probabilities.argmax(1)
    correct, edges, rows, ece = (predicted == y_true).astype(float), np.linspace(0, 1, n_bins + 1), [], 0.0
    for i in range(n_bins):
        lower, upper = edges[i], edges[i + 1]
        mask = (confidence >= lower) & (confidence <= upper if i == n_bins - 1 else confidence < upper)
        count = int(mask.sum()); acc = float(correct[mask].mean()) if count else np.nan
        conf = float(confidence[mask].mean()) if count else np.nan
        if count:
            ece += count / len(y_true) * abs(acc - conf)
        rows.append({"bin": i, "lower": lower, "upper": upper, "count": count,
                     "accuracy": acc, "mean_confidence": conf})
    return float(ece), pd.DataFrame(rows)


def compute_metrics(y_true: np.ndarray, probabilities: np.ndarray, n_classes: int,
                    calibration_bins: int) -> tuple[dict[str, float], pd.DataFrame]:
    y_pred = probabilities.argmax(1); one_hot = np.eye(n_classes)[y_true]
    ece, calibration = expected_calibration_error(y_true, probabilities, calibration_bins)
    try:
        auc = float(roc_auc_score(y_true, probabilities, labels=list(range(n_classes)), multi_class="ovr", average="macro"))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)), "macro_ovr_roc_auc": auc,
        "log_loss": float(log_loss(y_true, probabilities, labels=list(range(n_classes)))),
        "multiclass_brier": float(np.mean(np.sum((probabilities - one_hot) ** 2, axis=1))),
        "ece": ece, "mean_confidence": float(probabilities.max(1).mean()), "n_test": int(len(y_true)),
    }, calibration


def prediction_frame(indices: np.ndarray, y_true: np.ndarray, probabilities: np.ndarray,
                     metadata: pd.DataFrame, class_names: list[str], protocol: str,
                     unit: dict[str, Any], seed: int) -> pd.DataFrame:
    y_pred = probabilities.argmax(1)
    frame = pd.DataFrame({"protocol": protocol, "unit_id": unit["unit_id"],
                          "outer_fold": unit["outer_fold"], "held_out_subject": unit["held_out_subject"],
                          "seed": seed, "trial_index": indices,
                          "subject": metadata.iloc[indices]["subject"].astype(str).to_numpy(),
                          "true_label_id": y_true, "predicted_label_id": y_pred,
                          "true_label": [class_names[int(v)] for v in y_true],
                          "predicted_label": [class_names[int(v)] for v in y_pred],
                          "confidence": probabilities.max(1), "correct": (y_true == y_pred).astype(int)})
    for class_id in range(probabilities.shape[1]):
        frame[f"prob_{class_id}"] = probabilities[:, class_id]
    return frame


def plot_selection_history(history: pd.DataFrame, best_epoch: int, directory: Path, dpi: int) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(history.epoch, history.train_loss, label="Inner train")
    axes[0].plot(history.epoch, history.val_loss, label="Inner validation")
    axes[0].axvline(best_epoch, color="black", linestyle="--", label="Selected epoch")
    axes[1].plot(history.epoch, history.train_accuracy, label="Train accuracy")
    axes[1].plot(history.epoch, history.val_accuracy, label="Validation accuracy")
    axes[1].plot(history.epoch, history.val_macro_f1, label="Validation macro-F1")
    axes[1].axvline(best_epoch, color="black", linestyle="--")
    axes[0].set(title="Selection loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Selection scores", xlabel="Epoch", ylabel="Score", ylim=(0, 1.02))
    for axis in axes:
        axis.grid(alpha=.25); axis.legend(frameon=False)
    figure.suptitle("SSVEPformer inner-selection learning curves"); figure.tight_layout()
    save_figure_pair(figure, directory, "selection_learning_curves", dpi)


def plot_refit_history(history: pd.DataFrame, directory: Path, dpi: int) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].plot(history.epoch, history.loss)
    axes[1].plot(history.epoch, history.accuracy, label="Accuracy")
    axes[1].plot(history.epoch, history.macro_f1, label="Macro-F1")
    axes[0].set(title="Outer-train refit loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Outer-train refit scores", xlabel="Epoch", ylabel="Score", ylim=(0, 1.02))
    for axis in axes:
        axis.grid(alpha=.25)
    axes[1].legend(frameon=False); figure.suptitle("Refit on complete outer training set"); figure.tight_layout()
    save_figure_pair(figure, directory, "refit_learning_curves", dpi)


def plot_average_learning_curves(histories: pd.DataFrame, directory: Path, dpi: int) -> None:
    columns = ["train_loss", "val_loss", "val_accuracy", "val_macro_f1"]
    summary = histories.groupby("epoch")[columns].agg(["mean", "std"])
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for column in ["train_loss", "val_loss"]:
        mean, std = summary[(column, "mean")], summary[(column, "std")].fillna(0)
        axes[0].plot(summary.index, mean, label=column.replace("_", " "))
        axes[0].fill_between(summary.index, mean - std, mean + std, alpha=.18)
    for column in ["val_accuracy", "val_macro_f1"]:
        mean, std = summary[(column, "mean")], summary[(column, "std")].fillna(0)
        axes[1].plot(summary.index, mean, label=column.replace("_", " "))
        axes[1].fill_between(summary.index, mean - std, mean + std, alpha=.18)
    axes[0].set(title="Loss: mean ± SD", xlabel="Epoch", ylabel="Cross-entropy")
    axes[1].set(title="Validation: mean ± SD", xlabel="Epoch", ylabel="Score", ylim=(0, 1.02))
    for axis in axes:
        axis.grid(alpha=.25); axis.legend(frameon=False)
    figure.suptitle("SSVEPformer inner learning curves across units and seeds"); figure.tight_layout()
    save_figure_pair(figure, directory, "average_selection_learning_curves", dpi)


def plot_confusion_matrices(predictions: pd.DataFrame, class_names: list[str],
                            directory: Path, dpi: int) -> None:
    y_true, y_pred, labels = predictions.true_label_id.to_numpy(int), predictions.predicted_label_id.to_numpy(int), list(range(len(class_names)))
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    normalized = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    size = 8 if len(labels) <= 12 else 12
    figure, axes = plt.subplots(1, 2, figsize=(2 * size, size * .9))
    for axis, matrix, title, fmt in [(axes[0], counts, "Counts", "d"), (axes[1], normalized, "Row-normalized", ".2f")]:
        image = axis.imshow(matrix, cmap="Blues", aspect="auto", vmin=0)
        axis.set_xticks(range(len(labels)), class_names, rotation=90, fontsize=7)
        axis.set_yticks(range(len(labels)), class_names, fontsize=7)
        axis.set(xlabel="Predicted target", ylabel="True target", title=title)
        if len(labels) <= 12:
            for row in range(len(labels)):
                for col in range(len(labels)):
                    axis.text(col, row, format(matrix[row, col], fmt), ha="center", va="center", fontsize=6)
        figure.colorbar(image, ax=axis, fraction=.046)
    figure.suptitle("SSVEPformer outer-test confusion matrices — seed ensemble"); figure.tight_layout()
    save_figure_pair(figure, directory, "ensemble_confusion_matrices", dpi)


def plot_roc(predictions: pd.DataFrame, class_names: list[str], directory: Path, dpi: int) -> None:
    n_classes = len(class_names); y = predictions.true_label_id.to_numpy(int)
    probability = predictions[[f"prob_{i}" for i in range(n_classes)]].to_numpy(float)
    figure, axis = plt.subplots(figsize=(8, 7)); grid, interpolated = np.linspace(0, 1, 501), []
    for class_id in range(n_classes):
        binary = (y == class_id).astype(int)
        if len(np.unique(binary)) < 2:
            continue
        fpr, tpr, _ = roc_curve(binary, probability[:, class_id]); interpolated.append(np.interp(grid, fpr, tpr))
        if n_classes <= 12:
            axis.plot(fpr, tpr, alpha=.45, linewidth=1, label=class_names[class_id])
    if interpolated:
        axis.plot(grid, np.mean(interpolated, axis=0), color="black", linewidth=2.5, label="Macro mean OvR")
    axis.plot([0, 1], [0, 1], "--", color="grey")
    axis.set(xlabel="False-positive rate", ylabel="True-positive rate", title="Ensemble OvR ROC", xlim=(0, 1), ylim=(0, 1.02))
    axis.grid(alpha=.25); axis.legend(frameon=False, fontsize=8, ncol=2 if n_classes <= 12 else 1)
    figure.tight_layout(); save_figure_pair(figure, directory, "ensemble_roc", dpi)


def plot_reliability(calibration: pd.DataFrame, directory: Path, dpi: int) -> None:
    valid = calibration[calibration["count"] > 0]
    figure, axis = plt.subplots(figsize=(7, 6)); axis.plot([0, 1], [0, 1], "--", color="grey", label="Perfect")
    axis.plot(valid.mean_confidence, valid.accuracy, "o-", label="Observed")
    axis.set(xlabel="Mean confidence", ylabel="Empirical accuracy", title="Ensemble reliability", xlim=(0, 1), ylim=(0, 1))
    axis.grid(alpha=.25); axis.legend(frameon=False); figure.tight_layout()
    save_figure_pair(figure, directory, "ensemble_reliability", dpi)


def plot_subject_performance(subject_metrics: pd.DataFrame, chance: float,
                             directory: Path, dpi: int) -> None:
    ordered = subject_metrics.sort_values("subject", key=lambda col: col.map(numeric_sort_key))
    figure, axis = plt.subplots(figsize=(max(8, .38 * len(ordered) + 5), 5.5))
    axis.bar(ordered.subject.astype(str), ordered.accuracy); axis.axhline(chance, color="red", linestyle="--", label=f"Chance={chance:.3f}")
    axis.set(title="Outer-test accuracy by subject", xlabel="Subject", ylabel="Accuracy", ylim=(0, 1.02))
    axis.tick_params(axis="x", rotation=45 if len(ordered) > 15 else 0); axis.grid(axis="y", alpha=.25); axis.legend(frameon=False)
    figure.tight_layout(); save_figure_pair(figure, directory, "ensemble_subject_accuracy", dpi)


def build_model(n_channels: int, n_features: int, n_classes: int,
                architecture: ArchitectureConfig, device: torch.device) -> SSVEPformerPaperLike:
    return SSVEPformerPaperLike(n_channels, n_features, n_classes, architecture).to(device)


def run_training_preflight(spectral: np.ndarray, y: np.ndarray, unit: dict[str, Any],
                           architecture: ArchitectureConfig, training: TrainingConfig,
                           device: torch.device, args: argparse.Namespace, output_dir: Path) -> None:
    indices = unit["outer_train_indices"][:max(32, min(training.batch_size, 128))]
    mean, std = fit_spectral_scaler(spectral, indices, args.scaler_chunk_size)
    X = apply_spectral_scaler(spectral, indices, mean, std, args.scaler_chunk_size)
    set_global_seed(args.seeds[0]); model = build_model(spectral.shape[1], spectral.shape[2], len(np.unique(y)), architecture, device)
    optimizer, criterion = build_optimizer(model, training), nn.CrossEntropyLoss(label_smoothing=training.label_smoothing)
    features, targets = torch.from_numpy(X).to(device), torch.from_numpy(y[indices]).to(device)
    optimizer.zero_grad(set_to_none=True)
    with autocast_context(device, bool(args.amp and device.type == "cuda")):
        logits = model(features); loss = criterion(logits, targets)
    loss.backward(); gradient_norm = float(nn.utils.clip_grad_norm_(model.parameters(), training.gradient_clip_norm)); optimizer.step()
    payload = {"status": "passed", "scope": "outer_training_only_no_validation_no_test",
               "input_shape": list(features.shape), "logit_shape": list(logits.shape),
               "finite_logits": bool(torch.isfinite(logits).all()), "finite_loss": bool(torch.isfinite(loss)),
               "loss": float(loss.detach().cpu()), "gradient_norm": gradient_norm,
               "trainable_parameters": count_parameters(model), "device": str(device)}
    if args.strict and not all([payload["finite_logits"], payload["finite_loss"], np.isfinite(gradient_norm)]):
        raise RuntimeError(f"Preflight fallito: {payload}")
    save_json(payload, output_dir / "training_only_preflight.json")
    print_header("SSVEPFORMER TRAINING-ONLY PREFLIGHT COMPLETATO"); print(json.dumps(payload, indent=2), flush=True)


def run_unit_seed(protocol: str, unit: dict[str, Any], seed: int, spectral: np.ndarray,
                  data: dict[str, Any], architecture: ArchitectureConfig,
                  training: TrainingConfig, device: torch.device,
                  args: argparse.Namespace, protocol_dir: Path
                  ) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    unit_dir = protocol_dir / unit["unit_id"] / f"seed_{seed}"; figures_dir = unit_dir / "figures"
    unit_dir.mkdir(parents=True, exist_ok=True)
    inner_train, inner_val, validation_subject = make_inner_split(
        protocol, unit, data["y"], data["metadata"], args.validation_size, args.split_seed)
    split_checks = validate_split(protocol, unit, inner_train, inner_val, data["metadata"])
    split_frame = pd.DataFrame({"trial_index": np.arange(len(data["y"])), "role": "not_used_in_unit"})
    split_frame.loc[unit["outer_test_indices"], "role"] = "outer_test"
    split_frame.loc[inner_train, "role"] = "inner_train"; split_frame.loc[inner_val, "role"] = "inner_validation"
    split_frame.merge(data["metadata"][["trial_index", "subject", "label_id", "label"]],
                      on="trial_index", how="left").to_csv(unit_dir / "split_registry.csv", index=False)
    print_header(f"{protocol.upper()} | {unit['unit_id']} | SEED {seed} | INNER SELECTION")
    print(f"inner_train={len(inner_train)} inner_val={len(inner_val)} outer_test={len(unit['outer_test_indices'])} "
          f"validation_subject={validation_subject}", flush=True)
    selection_mean, selection_std = fit_spectral_scaler(spectral, inner_train, args.scaler_chunk_size)
    X_train = apply_spectral_scaler(spectral, inner_train, selection_mean, selection_std, args.scaler_chunk_size)
    X_val = apply_spectral_scaler(spectral, inner_val, selection_mean, selection_std, args.scaler_chunk_size)
    set_global_seed(seed)
    train_loader = make_loader(X_train, data["y"][inner_train], training.batch_size, True,
                               args.num_workers, device.type == "cuda", seed)
    val_loader = make_loader(X_val, data["y"][inner_val], training.batch_size, False,
                             args.num_workers, device.type == "cuda", seed)
    selection_model = build_model(spectral.shape[1], spectral.shape[2], len(data["class_names"]), architecture, device)
    selection_history, selected_epoch, best_validation = train_with_selection(
        selection_model, train_loader, val_loader, training, device, bool(args.amp and device.type == "cuda"),
        args.early_metric, args.print_every, f"[{protocol}/{unit['unit_id']}/seed={seed}/selection]")
    selection_history.to_csv(unit_dir / "selection_history.csv", index=False)
    plot_selection_history(selection_history, selected_epoch, figures_dir, args.figure_dpi)
    learning_rate_schedule = selection_history.learning_rate.tolist()[:selected_epoch]
    del selection_model, train_loader, val_loader, X_train, X_val
    gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None

    print_header(f"{protocol.upper()} | {unit['unit_id']} | SEED {seed} | OUTER REFIT")
    outer_train, outer_test = unit["outer_train_indices"], unit["outer_test_indices"]
    refit_mean, refit_std = fit_spectral_scaler(spectral, outer_train, args.scaler_chunk_size)
    X_refit = apply_spectral_scaler(spectral, outer_train, refit_mean, refit_std, args.scaler_chunk_size)
    X_test = apply_spectral_scaler(spectral, outer_test, refit_mean, refit_std, args.scaler_chunk_size)
    set_global_seed(seed + 100_000)
    refit_loader = make_loader(X_refit, data["y"][outer_train], training.batch_size, True,
                               args.num_workers, device.type == "cuda", seed + 100_000)
    test_loader = make_loader(X_test, data["y"][outer_test], training.batch_size, False,
                              args.num_workers, device.type == "cuda", seed)
    final_model = build_model(spectral.shape[1], spectral.shape[2], len(data["class_names"]), architecture, device)
    refit_history = refit_for_selected_epochs(
        final_model, refit_loader, training, device, bool(args.amp and device.type == "cuda"),
        selected_epoch, learning_rate_schedule, args.print_every,
        f"[{protocol}/{unit['unit_id']}/seed={seed}/refit]")
    refit_history.to_csv(unit_dir / "refit_history.csv", index=False); plot_refit_history(refit_history, figures_dir, args.figure_dpi)
    y_true, probabilities = predict_probabilities(final_model, test_loader, device, bool(args.amp and device.type == "cuda"))
    metrics, calibration = compute_metrics(y_true, probabilities, len(data["class_names"]), args.calibration_bins)
    calibration.to_csv(unit_dir / "calibration_bins.csv", index=False)
    predictions = prediction_frame(outer_test, y_true, probabilities, data["metadata"], data["class_names"], protocol, unit, seed)
    predictions.to_csv(unit_dir / "predictions.csv", index=False)
    metrics.update({"protocol": protocol, "unit_id": unit["unit_id"], "outer_fold": unit["outer_fold"],
                    "held_out_subject": unit["held_out_subject"], "inner_validation_subject": validation_subject,
                    "seed": seed, "n_outer_train": len(outer_train), "n_inner_train": len(inner_train),
                    "n_inner_validation": len(inner_val), "selected_epoch": selected_epoch,
                    "best_inner_validation_score": best_validation})
    pd.DataFrame([metrics]).to_csv(unit_dir / "metrics.csv", index=False)
    np.savez_compressed(unit_dir / "outer_train_scaler.npz", mean=refit_mean, std=refit_std)
    if args.save_models:
        torch.save({"model_state_dict": final_model.state_dict(), "architecture": asdict(architecture),
                    "training": asdict(training), "selected_epoch": selected_epoch,
                    "scaler_mean": refit_mean, "scaler_std": refit_std,
                    "class_names": data["class_names"], "channel_indices": data["selected_channel_indices"],
                    "spectral_info": data["spectral_info"], "protocol": protocol,
                    "unit": unit["unit_id"], "seed": seed}, unit_dir / "final_model_checkpoint.pt")
    print(f"OUTER TEST | {protocol}/{unit['unit_id']}/seed={seed} | accuracy={metrics['accuracy']:.4f} "
          f"macro_f1={metrics['macro_f1']:.4f} kappa={metrics['kappa']:.4f} "
          f"auc={metrics['macro_ovr_roc_auc']:.4f}", flush=True)
    selection_history.insert(0, "seed", seed); selection_history.insert(0, "unit_id", unit["unit_id"])
    refit_history.insert(0, "seed", seed); refit_history.insert(0, "unit_id", unit["unit_id"])
    del final_model, refit_loader, test_loader, X_refit, X_test
    gc.collect(); torch.cuda.empty_cache() if device.type == "cuda" else None
    return predictions, metrics, selection_history, refit_history, split_checks


def ensemble_predictions(predictions: pd.DataFrame, n_classes: int) -> pd.DataFrame:
    probabilities = [f"prob_{i}" for i in range(n_classes)]
    identity = ["protocol", "unit_id", "outer_fold", "held_out_subject", "trial_index",
                "subject", "true_label_id", "true_label"]
    ensemble = predictions.groupby(identity, dropna=False, as_index=False)[probabilities].mean()
    matrix = ensemble[probabilities].to_numpy(float); predicted = matrix.argmax(1)
    lookup = predictions[["true_label_id", "true_label"]].drop_duplicates().set_index("true_label_id").true_label.to_dict()
    ensemble["predicted_label_id"] = predicted
    ensemble["predicted_label"] = [lookup[int(v)] for v in predicted]
    ensemble["confidence"] = matrix.max(1)
    ensemble["correct"] = (ensemble.true_label_id.to_numpy(int) == predicted).astype(int)
    return ensemble


def subject_metrics(predictions: pd.DataFrame, n_classes: int, calibration_bins: int) -> pd.DataFrame:
    probability_columns = [f"prob_{i}" for i in range(n_classes)]; rows = []
    for subject, subset in predictions.groupby("subject", sort=False):
        metrics, _ = compute_metrics(subset.true_label_id.to_numpy(int),
                                     subset[probability_columns].to_numpy(float), n_classes, calibration_bins)
        rows.append({"subject": str(subject), **metrics})
    return pd.DataFrame(rows)


def bootstrap_subject_metrics(frame: pd.DataFrame, iterations: int, seed: int) -> pd.DataFrame:
    rng, rows = np.random.default_rng(seed), []
    for metric in ["accuracy", "balanced_accuracy", "macro_f1", "kappa"]:
        values = frame[metric].dropna().to_numpy(float)
        estimates = np.array([rng.choice(values, len(values), replace=True).mean() for _ in range(iterations)])
        rows.append({"metric": metric, "estimate_mean_subject": float(values.mean()),
                     "ci_lower_95": float(np.quantile(estimates, .025)),
                     "ci_upper_95": float(np.quantile(estimates, .975)),
                     "bootstrap_unit": "subject", "n_subjects": len(values), "iterations": iterations})
    return pd.DataFrame(rows)


def run_protocol(protocol: str, spectral: np.ndarray, data: dict[str, Any],
                 architecture: ArchitectureConfig, training: TrainingConfig,
                 device: torch.device, args: argparse.Namespace,
                 output_dir: Path) -> dict[str, Any]:
    protocol_dir, figures_dir = output_dir / protocol, output_dir / protocol / "figures"
    protocol_dir.mkdir(parents=True, exist_ok=True)
    units = make_outer_units(protocol, data["y"], data["metadata"], args.test_size, args.split_seed)
    print_header(f"SSVEPFORMER PROTOCOL: {protocol.upper()}")
    print(f"Evaluation units: {len(units)} | seeds: {args.seeds}", flush=True)
    all_predictions, all_metrics, all_selection, all_refit, all_checks = [], [], [], [], []
    protocol_started = time.perf_counter()
    for unit in units:
        for seed in args.seeds:
            prediction, metrics, selection, refit, checks = run_unit_seed(
                protocol, unit, seed, spectral, data, architecture, training, device, args, protocol_dir)
            all_predictions.append(prediction); all_metrics.append(metrics)
            all_selection.append(selection); all_refit.append(refit); all_checks.extend(checks)
    predictions = pd.concat(all_predictions, ignore_index=True); unit_metrics = pd.DataFrame(all_metrics)
    selection_history = pd.concat(all_selection, ignore_index=True); refit_history = pd.concat(all_refit, ignore_index=True)
    predictions.to_csv(protocol_dir / "predictions_all_seeds.csv", index=False)
    unit_metrics.to_csv(protocol_dir / "unit_seed_metrics.csv", index=False)
    selection_history.to_csv(protocol_dir / "selection_history_all.csv", index=False)
    refit_history.to_csv(protocol_dir / "refit_history_all.csv", index=False)
    expected = sum(len(u["outer_test_indices"]) for u in units) * len(args.seeds)
    group_sizes = predictions.groupby(["seed", "trial_index"]).size()
    all_checks.extend([
        check_row("outer_prediction_count", "output", "critical", expected, len(predictions), len(predictions) == expected, protocol),
        check_row("one_prediction_per_trial_seed", "output", "critical", 1, int(group_sizes.max()), bool(group_sizes.eq(1).all()), protocol),
    ])
    validation = pd.DataFrame(all_checks); validation.to_csv(protocol_dir / "validation_checks.csv", index=False)
    failures = validation[validation.severity.eq("critical") & ~validation.passed.astype(bool)]
    if args.strict and not failures.empty:
        raise RuntimeError(f"Controlli {protocol} falliti:\n{failures.to_string(index=False)}")
    n_classes = len(data["class_names"]); ensemble = ensemble_predictions(predictions, n_classes)
    ensemble.to_csv(protocol_dir / "ensemble_predictions.csv", index=False)
    probability_columns = [f"prob_{i}" for i in range(n_classes)]
    ensemble_metrics, calibration = compute_metrics(ensemble.true_label_id.to_numpy(int),
                                                     ensemble[probability_columns].to_numpy(float),
                                                     n_classes, args.calibration_bins)
    ensemble_metrics.update({"protocol": protocol, "n_seeds": len(args.seeds), "seeds": args.seeds,
                             "n_units": len(units), "evaluation_note":
                             "trial-level mixed-subject within-distribution" if protocol == "mixed_subject"
                             else "complete leave-one-subject-out unseen-subject evaluation"})
    pd.DataFrame([ensemble_metrics]).to_csv(protocol_dir / "ensemble_metrics.csv", index=False)
    save_json(ensemble_metrics, protocol_dir / "ensemble_metrics.json")
    calibration.to_csv(protocol_dir / "ensemble_calibration_bins.csv", index=False)
    pd.DataFrame(classification_report(ensemble.true_label_id, ensemble.predicted_label_id,
                                       labels=list(range(n_classes)), target_names=data["class_names"],
                                       zero_division=0, output_dict=True)).T.to_csv(
                                           protocol_dir / "ensemble_classification_report.csv")
    per_subject = subject_metrics(ensemble, n_classes, args.calibration_bins)
    per_subject.to_csv(protocol_dir / "ensemble_subject_metrics.csv", index=False)
    bootstrap_subject_metrics(per_subject, args.bootstrap_iterations, args.seeds[0]).to_csv(
        protocol_dir / "ensemble_subject_bootstrap_ci.csv", index=False)
    plot_average_learning_curves(selection_history, figures_dir, args.figure_dpi)
    plot_confusion_matrices(ensemble, data["class_names"], figures_dir, args.figure_dpi)
    plot_roc(ensemble, data["class_names"], figures_dir, args.figure_dpi)
    plot_reliability(calibration, figures_dir, args.figure_dpi)
    plot_subject_performance(per_subject, 1 / n_classes, figures_dir, args.figure_dpi)
    save_json({"protocol": protocol, "evaluation_note": ensemble_metrics["evaluation_note"],
               "n_units": len(units), "n_seeds": len(args.seeds), "seeds": args.seeds,
               "outer_test_not_used_for_selection": True,
               "train_dependent_scaler_scope": "inner_train for selection; outer_train for refit",
               "epoch_selection": "inner validation followed by from-scratch outer refit",
               "probability_ensemble": "mean across prespecified seeds",
               "runtime_seconds": time.perf_counter() - protocol_started,
               "generated_files": sorted(str(p.relative_to(protocol_dir)) for p in protocol_dir.rglob("*") if p.is_file())},
              protocol_dir / "protocol_manifest.json")
    print(f"Completed {protocol}: accuracy={ensemble_metrics['accuracy']:.4f}, macro-F1={ensemble_metrics['macro_f1']:.4f}, "
          f"kappa={ensemble_metrics['kappa']:.4f}, macro-AUC={ensemble_metrics['macro_ovr_roc_auc']:.4f}", flush=True)
    return ensemble_metrics


def main() -> None:
    args = parse_args(); started = time.perf_counter(); config = DATASET_CONFIGS[args.dataset]
    npz_path = (args.input_npz or config["npz"]).resolve()
    metadata_path = (args.metadata or config["metadata"]).resolve()
    manifest_path = (args.inventory_manifest or config["manifest"]).resolve()
    output_dir = (args.output_dir or config["output"]).resolve()
    preflight_output(output_dir, args.overwrite); device, device_info = configure_device(args)
    architecture = ArchitectureConfig(args.n_subencoders, args.kernel_size, args.dropout, args.hidden_multiplier)
    training = TrainingConfig(args.epochs, args.patience, args.min_delta, args.batch_size,
                              args.learning_rate, args.weight_decay, args.momentum,
                              args.optimizer, args.label_smoothing, args.gradient_clip_norm)
    print_header("SSVEPFORMER PAPER-LIKE — LEAKAGE-SAFE TRAINING")
    print(f"Dataset: {config['canonical_name']}\nInput: {npz_path}\nMetadata: {metadata_path}\n"
          f"Inventory: {manifest_path}\nOutput: {output_dir}\nProtocol: {args.protocol}\n"
          f"Seeds: {args.seeds}\nDevice: {device}\nStrict: {args.strict}", flush=True)
    if device.type == "cuda":
        print(f"GPU: {device_info['gpu_name']} | memory={device_info['gpu_memory_gib']:.1f} GiB | AMP={device_info['amp_enabled']}")
    data = load_dataset(npz_path, metadata_path)
    data, checks = validate_dataset(data, args.dataset, npz_path, metadata_path,
                                    manifest_path, args.skip_input_hash_check)
    checks.to_csv(output_dir / "dataset_validation_checks.csv", index=False)
    critical = checks[checks.severity.eq("critical") & ~checks.passed.astype(bool)]
    if not critical.empty:
        raise RuntimeError(f"Controlli dataset falliti:\n{critical.to_string(index=False)}")
    selected_channels = resolve_channels(args.channel_indices, data["X"].shape[1])
    X, crop_info = crop_epochs(data["X"][:, selected_channels], data["sfreq"],
                               args.crop_start_seconds, args.crop_seconds)
    print(f"Local shape: {data['X'].shape}\nSelected shape: {X.shape}\nSampling rate: {data['sfreq']:.3f} Hz\n"
          f"Subjects/classes: {len(data['subjects'])}/{len(data['class_names'])}\n"
          f"Crop duration: {crop_info['duration_seconds']:.3f} s", flush=True)
    spectral, spectral_info = compute_spectral_representation(
        X, data["sfreq"], args.fft_fmin, args.fft_fmax, args.spectrum_mode,
        args.fft_resolution, args.fft_chunk_size)
    data["selected_channel_indices"], data["crop_info"], data["spectral_info"] = selected_channels.tolist(), crop_info, spectral_info
    del X, data["X"]; gc.collect()
    set_global_seed(args.seeds[0]); preview = build_model(spectral.shape[1], spectral.shape[2],
                                                         len(data["class_names"]), architecture, torch.device("cpu"))
    architecture_layer_table(preview, (2, spectral.shape[1], spectral.shape[2])).to_csv(
        output_dir / "ssvepformer_architecture_layers.csv", index=False)
    parameter_table(preview).to_csv(output_dir / "ssvepformer_parameter_table.csv", index=False)
    n_parameters = count_parameters(preview)
    (output_dir / "ssvepformer_architecture.txt").write_text(
        f"{preview}\n\nInput spectral shape: (batch,{spectral.shape[1]},{spectral.shape[2]})\n"
        f"Output logits: (batch,{len(data['class_names'])})\nTrainable parameters: {n_parameters}\n"
        f"Re/Im concatenation: spectral axis\nMLP axis: F->F independently per channel\n"
        f"Project adaptations: crop={crop_info}; FFT={args.fft_fmin}-{args.fft_fmax} Hz; "
        f"channels={selected_channels.tolist()}; local subjects={data['subjects']}\n", encoding="utf-8")
    plot_architecture(spectral.shape[1], spectral.shape[2], len(data["class_names"]),
                      architecture, n_parameters, output_dir / "figures", args.figure_dpi)
    print(f"Spectral shape: {spectral.shape}\nPhysical bins: {spectral_info['n_physical_frequency_bins']}\n"
          f"Spectral F: {spectral_info['n_spectral_features']}\nFFT resolution: {spectral_info['actual_fft_resolution_hz']:.6f} Hz\n"
          f"Trainable params: {n_parameters:,}", flush=True)
    del preview
    first_protocol = requested_protocols(args.protocol)[0]
    first_unit = make_outer_units(first_protocol, data["y"], data["metadata"], args.test_size, args.split_seed)[0]
    if args.preflight_only:
        run_training_preflight(spectral, data["y"], first_unit, architecture, training, device, args, output_dir)
        return
    summaries = [run_protocol(protocol, spectral, data, architecture, training, device, args, output_dir)
                 for protocol in requested_protocols(args.protocol)]
    pd.DataFrame(summaries).to_csv(output_dir / "global_protocol_summary.csv", index=False)
    save_json({
        "script": Path(__file__).name, "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv, "working_directory": str(Path.cwd()), "dataset": config["canonical_name"],
        "input_npz": str(npz_path), "input_npz_sha256": data["npz_sha256"],
        "metadata": str(metadata_path), "metadata_sha256": data["metadata_sha256"],
        "inventory_manifest": str(manifest_path), "output_directory": str(output_dir),
        "protocols": requested_protocols(args.protocol), "seeds": args.seeds, "split_seed": args.split_seed,
        "architecture": asdict(architecture), "training": asdict(training), "crop": crop_info,
        "spectral_representation": spectral_info, "selected_channel_indices": selected_channels.tolist(),
        "trainable_parameters": n_parameters,
        "architecture_contract": {"paper_like_not_exact_numeric_reproduction": True,
                                  "complex_real_imag_concatenated_along_frequency": args.spectrum_mode == "complex",
                                  "spectral_mlp_maps_F_to_F": True,
                                  "frequency_is_target_not_appended_feature": True,
                                  "paper_reference": "https://doi.org/10.1016/j.neunet.2023.04.045"},
        "evaluation_contract": {"outer_test_used_for_selection": False,
                                "mixed_subject_is_unseen_subject_evaluation": False,
                                "loso_is_complete": "loso" in requested_protocols(args.protocol),
                                "command_mapping_applied": False, "clinical_validation_claim_allowed": False},
        "device": device_info, "runtime_seconds": time.perf_counter() - started,
        "python": sys.version, "platform": platform.platform(),
        "generated_files": sorted(str(p.relative_to(output_dir)) for p in output_dir.rglob("*") if p.is_file())},
        output_dir / "ssvepformer_run_manifest.json")
    print_header("SSVEPFORMER PIPELINE COMPLETATA")
    print(pd.DataFrame(summaries).to_string(index=False)); print(f"Results: {output_dir}")
    print("Interpretation reminder: solo LOSO valuta soggetti non osservati.")


if __name__ == "__main__":
    main()
