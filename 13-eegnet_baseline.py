#!/usr/bin/env python3

# ======================================================================
# 13 - EEGNET MOTOR IMAGERY: CROSS-SESSION E LOSO MULTI-SEED
# ======================================================================
# Progetto:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# SCOPO
# -----
# Questo script addestra EEGNet per il decoding Motor Imagery a quattro
# classi sul dataset BNCI2014_001. Non usa i vecchi file X_train/X_test:
# legge l'artefatto canonico prodotto dal codice 4 e, per LOSO, gli split
# espliciti e verificati prodotti dal codice 4b.
#
# PROTOCOLLI
# ----------
# 1. cross-session:
#       outer train = sessione 0train (2.592 trial)
#       outer test  = sessione 1test  (2.592 trial)
#    Gli stessi nove soggetti sono presenti nelle due sessioni. Questo
#    protocollo misura generalizzazione cross-session su soggetti osservati,
#    NON generalizzazione verso soggetti nuovi.
#
# 2. subjectwise-cross-session:
#    un modello distinto per ciascun soggetto: 0train -> 1test. La validation
#    interna è separata per run della sola sessione 0train.
#
# 3. LOSO:
#    nove outer fold. In ogni fold un soggetto completo è outer test e gli
#    altri otto costituiscono l'outer train. È la valutazione verso un
#    soggetto non osservato durante l'addestramento.
#
# VALIDATION, EARLY STOPPING E REFIT
# ---------------------------------
# Per ciascuna unità di valutazione e seed vengono eseguite due fasi:
#
#   FASE A - SELEZIONE DELL'EPOCA
#       inner train -> fit scaler + training EEGNet
#       inner validation -> early stopping sulla validation loss
#
#   FASE B - REFIT ESTERNO
#       outer train completo -> nuovo scaler + EEGNet reinizializzata
#       training per esattamente best_epoch epoche
#       outer test -> una singola valutazione finale
#
# Il test non viene mai valutato a ogni epoca e non seleziona architettura,
# seed, checkpoint o numero di epoche. Per LOSO, ogni seed usa uno degli
# inner split subject-disjoint del codice 4b; gli split vengono ruotati tra
# i seed. L'architettura e gli iperparametri sono fissati prima del test.
#
# STANDARDIZZAZIONE LEAKAGE-SAFE
# ------------------------------
# Per il canale c, usando esclusivamente il training corrente:
#
#                 1
#   mu_c = -----------------  sum X[n,c,t]
#          N_train * T       n,t
#
#   sigma_c^2 = E[X_c^2] - mu_c^2
#
#   X_std[n,c,t] = (X[n,c,t] - mu_c) / max(sigma_c, epsilon)
#
# Media e deviazione standard vengono rifittate nella fase A e nella fase B.
# Nessuna statistica di validation o test entra nello scaler.
#
# STRUTTURA EEGNET
# ----------------
# Input di un batch:
#
#   X in R^(B x 1 x C x T)
#
# con B=batch, C=22 canali e T=1001 campioni.
#
# BLOCCO 1
# 1. Convoluzione temporale: F1 filtri (1 x K) apprendono pattern nel tempo.
# 2. Convoluzione depthwise spaziale: per ciascun filtro temporale vengono
#    appresi D filtri (C x 1) che combinano tutti i canali EEG.
# 3. BatchNorm -> ELU -> average pooling -> dropout.
#
# BLOCCO 2
# 1. Convoluzione depthwise temporale.
# 2. Convoluzione pointwise (1 x 1): realizza una convoluzione separabile.
# 3. BatchNorm -> ELU -> average pooling -> dropout.
#
# CLASSIFICATORE
# Flatten -> strato lineare -> quattro logit z_k. Le probabilità sono:
#
#                  exp(z_k)
#   p(y=k|x) = ------------------
#              sum_j exp(z_j)
#
# La categorical cross-entropy media minimizzata è:
#
#                 1   N
#   L_CE = - -------- sum log p(y_i | x_i)
#                 N  i=1
#
# Le convoluzioni spaziali e lo strato finale applicano un vincolo max-norm,
# coerente con la regolarizzazione comunemente usata in EEGNet.
#
# METRICHE
# --------
# A ogni epoca vengono stampate e salvate le metriche di TRAIN e VALIDATION:
# loss, accuracy, balanced accuracy e macro-F1. L'outer test viene valutato
# soltanto al termine del refit. Sul test vengono calcolati:
#
# - accuracy = corretti / totale;
# - balanced accuracy = media del recall delle quattro classi;
# - macro-F1 = media non pesata degli F1 di classe;
# - weighted-F1 = media degli F1 pesata per il supporto;
# - Cohen kappa = (p_o - p_e) / (1 - p_e);
# - macro one-vs-rest ROC-AUC;
# - multiclass log loss;
# - multiclass Brier score = mean(sum_k (p_ik - y_ik)^2);
# - Expected Calibration Error top-label:
#       ECE = sum_b |B_b|/N * |accuracy(B_b)-confidence(B_b)|.
#
# MULTI-SEED
# ----------
# I seed sono repliche stocastiche prespecificate. Nessun seed viene scelto
# in base al test. Sono riportati risultati per seed, media/deviazione tra
# seed e un ensemble soft-voting ottenuto mediando le probabilità. Il
# bootstrap usa il soggetto, non il trial, come unità di ricampionamento.
#
# FIGURE PRINCIPALI
# -----------------
# - curve train/validation di loss, accuracy, balanced accuracy e macro-F1;
# - curve del refit outer-train;
# - curve medie tra fold/seed;
# - confusion matrix in conteggi e normalizzata;
# - ROC one-vs-rest;
# - reliability diagram;
# - distribuzione della confidenza corretta/errata;
# - precision/recall/F1 per classe;
# - heatmap soggetto x seed;
# - distribuzione delle epoche selezionate e delle metriche tra seed.
#
# ESECUZIONE RACCOMANDATA
# -----------------------
# python 13-eegnet_baseline.py \
#   --data-path results_new/preprocessing/bnci2014_001/bciciv2a_canonical_epochs_8_30.npz \
#   --loso-dir results_new/preprocessing/bnci2014_001/loso \
#   --output-dir results_new/mi/eegnet_complete \
#   --protocol both \
#   --seeds 42 43 44 45 46 \
#   --device cuda \
#   --epochs 300 \
#   --patience 40 \
#   --print-every 1 \
#   --amp \
#   --save-models \
#   --strict
# ======================================================================

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import warnings
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

# Impostate prima di importare le librerie numeriche.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, TensorDataset


# ----------------------------------------------------------------------
# COSTANTI E CONFIGURAZIONI
# ----------------------------------------------------------------------

EXPECTED_SHAPE = (5184, 22, 1001)
EXPECTED_SUBJECTS = list(range(1, 10))
EXPECTED_SESSIONS = ["0train", "1test"]
EXPECTED_CLASSES = [0, 1, 2, 3]
CHANCE_LEVEL = 0.25

DEFAULT_DATA_PATH = (
    Path("results_new")
    / "preprocessing"
    / "bnci2014_001"
    / "bciciv2a_canonical_epochs_8_30.npz"
)
DEFAULT_LOSO_DIR = (
    Path("results_new") / "preprocessing" / "bnci2014_001" / "loso"
)
DEFAULT_OUTPUT_DIR = Path("results_new") / "mi" / "eegnet_complete"

PROTOCOL_CHOICES = [
    "cross-session",
    "subjectwise-cross-session",
    "loso",
    "both",
    "all",
]
METRIC_COLUMNS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "kappa",
    "macro_ovr_roc_auc",
    "log_loss",
    "multiclass_brier",
    "ece",
]


@dataclass(frozen=True)
class EEGNetConfig:
    """Iperparametri architetturali fissati prima della valutazione."""

    f1: int = 8
    depth_multiplier: int = 2
    f2: int = 16
    temporal_kernel: int = 64
    separable_kernel: int = 16
    pool1: int = 4
    pool2: int = 8
    dropout: float = 0.5
    spatial_max_norm: float = 1.0
    classifier_max_norm: float = 0.25


@dataclass(frozen=True)
class TrainingConfig:
    """Configurazione dell'ottimizzazione e dell'early stopping."""

    max_epochs: int = 300
    patience: int = 40
    min_delta: float = 1e-5
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 0.0
    label_smoothing: float = 0.0
    gradient_clip_norm: float = 1.0


# ----------------------------------------------------------------------
# ARGOMENTI DA LINEA DI COMANDO
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Legge e valida tutti gli argomenti della pipeline."""

    parser = argparse.ArgumentParser(
        description=(
            "EEGNet leakage-safe e multi-seed per cross-session, "
            "subject-wise cross-session e LOSO Motor Imagery."
        )
    )
    parser.add_argument("--data-path", "--data_path", dest="data_path", type=Path,
                        default=DEFAULT_DATA_PATH)
    parser.add_argument("--loso-dir", "--loso_dir", dest="loso_dir", type=Path,
                        default=DEFAULT_LOSO_DIR)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=Path,
                        default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--protocol", choices=PROTOCOL_CHOICES, default="both")
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46],
        help="Repliche stocastiche prespecificate; nessun seed è scelto sul test.",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--min-delta", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--gradient-clip-norm", type=float, default=1.0)
    parser.add_argument("--f1", type=int, default=8)
    parser.add_argument("--depth-multiplier", type=int, default=2)
    parser.add_argument("--f2", type=int, default=16)
    parser.add_argument("--temporal-kernel", type=int, default=64)
    parser.add_argument("--separable-kernel", type=int, default=16)
    parser.add_argument("--pool1", type=int, default=4)
    parser.add_argument("--pool2", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--spatial-max-norm", type=float, default=1.0)
    parser.add_argument("--classifier-max-norm", type=float, default=0.25)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--scaler-epsilon", type=float, default=1e-6)
    parser.add_argument("--scaler-chunk-size", type=int, default=256)
    parser.add_argument("--calibration-bins", type=int, default=10)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument("--figure-dpi", type=int, default=300)
    parser.add_argument(
        "--print-every", type=int, default=1,
        help="Intervallo delle stampe; 1 stampa ogni singola epoca.",
    )
    parser.add_argument("--amp", action="store_true",
                        help="Automatic mixed precision su GPU CUDA.")
    parser.add_argument("--save-models", "--save_models", action="store_true")
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help=(
            "Valida input, scaler, forward/backward e optimizer su soli dati "
            "di training; non accede ad alcun outer test."
        ),
    )
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    args.seeds = list(dict.fromkeys(args.seeds))
    if not args.seeds:
        parser.error("Specificare almeno un seed.")
    positive = {
        "--epochs": args.epochs,
        "--patience": args.patience,
        "--batch-size": args.batch_size,
        "--f1": args.f1,
        "--depth-multiplier": args.depth_multiplier,
        "--f2": args.f2,
        "--temporal-kernel": args.temporal_kernel,
        "--separable-kernel": args.separable_kernel,
        "--pool1": args.pool1,
        "--pool2": args.pool2,
        "--print-every": args.print_every,
        "--scaler-chunk-size": args.scaler_chunk_size,
    }
    for name, value in positive.items():
        if value < 1:
            parser.error(f"{name} deve essere >= 1.")
    if not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout deve appartenere a [0, 1).")
    if not 0.0 <= args.label_smoothing < 1.0:
        parser.error("--label-smoothing deve appartenere a [0, 1).")
    if args.bootstrap_iterations < 100:
        parser.error("--bootstrap-iterations deve essere >= 100.")
    if args.calibration_bins < 2:
        parser.error("--calibration-bins deve essere >= 2.")
    return args


def requested_protocols(value: str) -> list[str]:
    """Converte le scelte CLI nei nomi stabili usati nelle directory."""

    mapping = {
        "cross-session": ["cross_session"],
        "subjectwise-cross-session": ["subjectwise_cross_session"],
        "loso": ["loso"],
        "both": ["cross_session", "loso"],
        "all": ["cross_session", "subjectwise_cross_session", "loso"],
    }
    return mapping[value]


# ----------------------------------------------------------------------
# FUNZIONI GENERALI E PROVENANCE
# ----------------------------------------------------------------------

def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, torch.device):
        return str(value)
    raise TypeError(f"Tipo non serializzabile: {type(value).__name__}")


def save_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, default=json_default),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def git_provenance(directory: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"commit": None, "dirty": None}
    try:
        result["commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=directory, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=directory, text=True,
            stderr=subprocess.DEVNULL,
        )
        result["dirty"] = bool(status.strip())
    except (OSError, subprocess.CalledProcessError):
        pass
    return result


def decode_strings(values: np.ndarray) -> list[str]:
    return [
        value.decode("utf-8") if isinstance(value, bytes) else str(value)
        for value in np.ravel(values)
    ]


def print_header(title: str) -> None:
    print("\n" + "=" * 88, flush=True)
    print(title, flush=True)
    print("=" * 88, flush=True)


def save_figure_pair(
    figure: plt.Figure, directory: Path, stem: str, dpi: int
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / f"{stem}.png", directory / f"{stem}.pdf"]
    figure.savefig(paths[0], dpi=dpi, bbox_inches="tight")
    figure.savefig(paths[1], bbox_inches="tight")
    plt.close(figure)
    return paths


def preflight_protocol_directory(path: Path, overwrite: bool) -> None:
    """Rimuove soltanto la directory esplicita del protocollo richiesto."""

    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"La directory {path} non è vuota. Usare --overwrite per "
                "sostituire esclusivamente questo protocollo."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# DEVICE E RIPRODUCIBILITÀ
# ----------------------------------------------------------------------

def resolve_device(args: argparse.Namespace) -> tuple[torch.device, dict[str, Any]]:
    cuda_available = torch.cuda.is_available()
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError(
            "--device cuda richiesto ma torch.cuda.is_available() è False. "
            "Eseguire in un job Slurm GPU con PyTorch CUDA."
        )
    if args.device == "cpu":
        device = torch.device("cpu")
    elif cuda_available:
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")
    if args.strict and args.device == "auto" and device.type != "cuda":
        warnings.warn("Strict mode con --device auto: esecuzione su CPU.")
    info: dict[str, Any] = {
        "requested": args.device,
        "resolved": str(device),
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_runtime": torch.version.cuda,
        "amp_enabled": bool(args.amp and device.type == "cuda"),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update({
            "gpu_name": properties.name,
            "gpu_memory_gib": properties.total_memory / (1024 ** 3),
            "cudnn_version": torch.backends.cudnn.version(),
        })
    return device, info


def set_global_seed(seed: int) -> None:
    """Imposta i generatori casuali senza usare il test per scegliere il seed."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except AttributeError:
        pass


def seed_worker(worker_id: int) -> None:
    del worker_id
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_grad_scaler(enabled: bool) -> Any:
    """Compatibilità tra API torch.amp recenti e torch.cuda.amp storiche."""

    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_context(device: torch.device, enabled: bool) -> Any:
    """Evita di inizializzare un contesto AMP quando AMP è disabilitata."""

    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.float16)


# ----------------------------------------------------------------------
# CARICAMENTO E VALIDAZIONE DELL'ARTEFATTO CANONICO
# ----------------------------------------------------------------------

def load_canonical_dataset(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Artefatto canonico non trovato: {path}. Eseguire prima il codice 4."
        )
    required = [
        "X", "y", "subject_ids", "session_ids", "run_ids",
        "cross_session_train_indices", "cross_session_test_indices",
        "class_names", "command_names", "channel_names", "sfreq_hz",
        "is_standardized",
    ]
    with np.load(path, allow_pickle=False) as loaded:
        missing = [key for key in required if key not in loaded.files]
        if missing:
            raise KeyError(
                f"Chiavi mancanti nell'artefatto canonico: {missing}. "
                f"Disponibili: {loaded.files}"
            )
        source = (
            np.asarray(loaded["source_row_index"], dtype=np.int64).ravel()
            if "source_row_index" in loaded.files
            else np.arange(len(loaded["y"]), dtype=np.int64)
        )
        return {
            "X": np.asarray(loaded["X"], dtype=np.float32),
            "y": np.asarray(loaded["y"], dtype=np.int64).ravel(),
            "subject_ids": np.asarray(loaded["subject_ids"], dtype=np.int64).ravel(),
            "session_ids": np.asarray(loaded["session_ids"]).astype(str).ravel(),
            "run_ids": np.asarray(loaded["run_ids"]).astype(str).ravel(),
            "source_row_index": source,
            "cross_session_train_indices": np.asarray(
                loaded["cross_session_train_indices"], dtype=np.int64
            ).ravel(),
            "cross_session_test_indices": np.asarray(
                loaded["cross_session_test_indices"], dtype=np.int64
            ).ravel(),
            "class_names": decode_strings(loaded["class_names"]),
            "command_names": decode_strings(loaded["command_names"]),
            "channel_names": decode_strings(loaded["channel_names"]),
            "sfreq_hz": float(np.ravel(loaded["sfreq_hz"])[0]),
            "is_standardized": bool(np.ravel(loaded["is_standardized"])[0]),
        }


def validate_dataset(data: dict[str, Any], strict: bool) -> pd.DataFrame:
    X, y = data["X"], data["y"]
    subjects, sessions = data["subject_ids"], data["session_ids"]
    train = data["cross_session_train_indices"]
    test = data["cross_session_test_indices"]
    checks: list[dict[str, Any]] = []

    def add(name: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append({
            "check": name, "expected": str(expected),
            "observed": str(observed), "passed": bool(passed),
        })

    add("shape", EXPECTED_SHAPE, X.shape, X.shape == EXPECTED_SHAPE)
    add("finite_signal", True, np.isfinite(X).all(), np.isfinite(X).all())
    add("labels", EXPECTED_CLASSES, sorted(np.unique(y).tolist()),
        sorted(np.unique(y).tolist()) == EXPECTED_CLASSES)
    add("subjects", EXPECTED_SUBJECTS, sorted(np.unique(subjects).tolist()),
        sorted(np.unique(subjects).tolist()) == EXPECTED_SUBJECTS)
    add("sessions", EXPECTED_SESSIONS, sorted(np.unique(sessions).tolist()),
        sorted(np.unique(sessions).tolist()) == EXPECTED_SESSIONS)
    add("canonical_not_standardized", False, data["is_standardized"],
        not data["is_standardized"])
    add("cross_session_train_size", 2592, len(train), len(train) == 2592)
    add("cross_session_test_size", 2592, len(test), len(test) == 2592)
    add("cross_session_disjoint_indices", 0, len(np.intersect1d(train, test)),
        len(np.intersect1d(train, test)) == 0)
    add("train_session", ["0train"], sorted(np.unique(sessions[train]).tolist()),
        sorted(np.unique(sessions[train]).tolist()) == ["0train"])
    add("test_session", ["1test"], sorted(np.unique(sessions[test]).tolist()),
        sorted(np.unique(sessions[test]).tolist()) == ["1test"])
    class_counts = np.bincount(y, minlength=len(EXPECTED_CLASSES))
    add("balanced_classes", [1296] * 4, class_counts.tolist(),
        class_counts.tolist() == [1296] * 4)
    frame = pd.DataFrame(checks)
    if strict and not frame["passed"].all():
        failed = frame.loc[~frame["passed"], "check"].tolist()
        raise ValueError(f"Controlli dataset falliti: {failed}")
    return frame


# ----------------------------------------------------------------------
# COSTRUZIONE DELLE UNITÀ DI VALUTAZIONE
# ----------------------------------------------------------------------

def grouped_inner_splits(
    indices: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=seed
    )
    output: list[tuple[np.ndarray, np.ndarray]] = []
    for train_local, validation_local in splitter.split(
        np.zeros(len(indices)), y[indices], groups[indices]
    ):
        output.append((indices[train_local], indices[validation_local]))
    return output


def cross_session_units(data: dict[str, Any], seed: int) -> list[dict[str, Any]]:
    train = data["cross_session_train_indices"]
    test = data["cross_session_test_indices"]
    inner = grouped_inner_splits(
        train, data["y"], data["subject_ids"], n_splits=3, seed=seed
    )
    return [{
        "unit_id": "cross_session",
        "outer_fold": 1,
        "held_out_subject": None,
        "train_indices": train,
        "test_indices": test,
        "inner_splits": inner,
        "inner_grouping": "subject_within_0train",
    }]


def subjectwise_units(
    data: dict[str, Any], seed: int, strict: bool
) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    y = data["y"]
    subjects = data["subject_ids"]
    sessions = data["session_ids"]
    runs = data["run_ids"]
    for fold, subject in enumerate(np.unique(subjects), start=1):
        train = np.flatnonzero((subjects == subject) & (sessions == "0train"))
        test = np.flatnonzero((subjects == subject) & (sessions == "1test"))
        unique_runs = np.unique(runs[train])
        if strict and (len(train) != 288 or len(test) != 288):
            raise ValueError(
                f"Soggetto {subject}: attesi 288 train/288 test, "
                f"osservati {len(train)}/{len(test)}."
            )
        inner = grouped_inner_splits(
            train, y, runs, n_splits=len(unique_runs), seed=seed + int(subject)
        )
        units.append({
            "unit_id": f"subject_{int(subject)}",
            "outer_fold": fold,
            "held_out_subject": int(subject),
            "train_indices": train,
            "test_indices": test,
            "inner_splits": inner,
            "inner_grouping": "run_within_subject_0train",
        })
    return units


def loso_units(
    data: dict[str, Any], loso_dir: Path, strict: bool
) -> list[dict[str, Any]]:
    summary_path = loso_dir / "outer_folds.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Split LOSO non trovati in {loso_dir}. Eseguire prima il codice 4b."
        )
    units: list[dict[str, Any]] = []
    summary = pd.read_csv(summary_path)
    for row in summary.itertuples(index=False):
        fold = int(row.outer_fold)
        held = int(row.held_out_subject)
        fold_dir = loso_dir / f"fold_{fold:02d}_subject_{held}"
        with np.load(fold_dir / "outer_split_indices.npz", allow_pickle=False) as outer:
            train = np.asarray(outer["train_indices"], dtype=np.int64)
            test = np.asarray(outer["test_indices"], dtype=np.int64)
        with np.load(fold_dir / "inner_split_indices.npz", allow_pickle=False) as inner:
            inner_train = np.asarray(inner["inner_train_indices"], dtype=np.int64)
            inner_validation = np.asarray(
                inner["inner_validation_indices"], dtype=np.int64
            )
            validation_subjects = np.asarray(
                inner["inner_validation_subjects"], dtype=np.int64
            )
        observed = np.unique(data["subject_ids"][test]).tolist()
        passed = (
            len(train) == 4608
            and len(test) == 576
            and len(inner_train) == 8
            and observed == [held]
            and len(np.intersect1d(train, test)) == 0
        )
        if strict and not passed:
            raise ValueError(f"Outer fold LOSO {fold} incoerente con il codice 4b.")
        units.append({
            "unit_id": f"subject_{held}",
            "outer_fold": fold,
            "held_out_subject": held,
            "train_indices": train,
            "test_indices": test,
            "inner_splits": [
                (inner_train[index], inner_validation[index])
                for index in range(len(inner_train))
            ],
            "inner_validation_subjects": validation_subjects.tolist(),
            "inner_grouping": "subject_within_outer_train",
        })
    if strict and len(units) != 9:
        raise ValueError(f"Attese 9 outer fold LOSO, trovate {len(units)}.")
    return units


def units_for_protocol(
    protocol: str,
    data: dict[str, Any],
    loso_dir: Path,
    seed: int,
    strict: bool,
) -> list[dict[str, Any]]:
    if protocol == "cross_session":
        return cross_session_units(data, seed)
    if protocol == "subjectwise_cross_session":
        return subjectwise_units(data, seed, strict)
    if protocol == "loso":
        return loso_units(data, loso_dir, strict)
    raise ValueError(f"Protocollo sconosciuto: {protocol}")


def validate_unit(unit: dict[str, Any], data: dict[str, Any], strict: bool) -> None:
    outer_train = np.asarray(unit["train_indices"], dtype=np.int64)
    outer_test = np.asarray(unit["test_indices"], dtype=np.int64)
    errors: list[str] = []
    if len(np.intersect1d(outer_train, outer_test)):
        errors.append("outer_train_test_index_overlap")
    for inner_train, inner_validation in unit["inner_splits"]:
        if len(np.intersect1d(inner_train, inner_validation)):
            errors.append("inner_train_validation_overlap")
        if not np.isin(inner_train, outer_train).all():
            errors.append("inner_train_outside_outer_train")
        if not np.isin(inner_validation, outer_train).all():
            errors.append("inner_validation_outside_outer_train")
        if len(np.intersect1d(inner_validation, outer_test)):
            errors.append("inner_validation_outer_test_overlap")
    if not set(np.unique(data["y"][outer_train])).issuperset(EXPECTED_CLASSES):
        errors.append("outer_train_missing_class")
    if strict and errors:
        raise ValueError(f"{unit['unit_id']}: controlli split falliti: {sorted(set(errors))}")


# ----------------------------------------------------------------------
# SCALER CHANNEL-WISE FITTATO SUL SOLO TRAINING
# ----------------------------------------------------------------------

def fit_channel_scaler(
    X: np.ndarray, indices: np.ndarray, epsilon: float, chunk_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Calcola media/std per canale in streaming per limitare la memoria."""

    n_channels = X.shape[1]
    sums = np.zeros(n_channels, dtype=np.float64)
    squared_sums = np.zeros(n_channels, dtype=np.float64)
    n_values_per_channel = 0
    for start in range(0, len(indices), chunk_size):
        selected = indices[start:start + chunk_size]
        chunk = np.asarray(X[selected], dtype=np.float64)
        sums += chunk.sum(axis=(0, 2))
        squared_sums += np.einsum("nct,nct->c", chunk, chunk, optimize=True)
        n_values_per_channel += chunk.shape[0] * chunk.shape[2]
    mean = sums / n_values_per_channel
    variance = np.maximum(squared_sums / n_values_per_channel - mean ** 2, 0.0)
    std = np.sqrt(variance)
    std = np.maximum(std, epsilon)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_channel_scaler(
    X: np.ndarray,
    indices: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    chunk_size: int,
) -> np.ndarray:
    output = np.empty((len(indices), X.shape[1], X.shape[2]), dtype=np.float32)
    location = 0
    for start in range(0, len(indices), chunk_size):
        selected = indices[start:start + chunk_size]
        chunk = np.asarray(X[selected], dtype=np.float32)
        transformed = (chunk - mean[None, :, None]) / std[None, :, None]
        output[location:location + len(selected)] = transformed
        location += len(selected)
    return output


def scaling_summary(X: np.ndarray, role: str) -> dict[str, Any]:
    channel_mean = X.mean(axis=(0, 2), dtype=np.float64)
    channel_std = X.std(axis=(0, 2), dtype=np.float64)
    return {
        "role": role,
        "n_trials": int(len(X)),
        "max_abs_channel_mean": float(np.max(np.abs(channel_mean))),
        "mean_channel_std": float(np.mean(channel_std)),
        "min_channel_std": float(np.min(channel_std)),
        "max_channel_std": float(np.max(channel_std)),
        "all_finite": bool(np.isfinite(X).all()),
    }


# ----------------------------------------------------------------------
# ARCHITETTURA EEGNET
# ----------------------------------------------------------------------

class Conv2dWithMaxNorm(nn.Conv2d):
    """Convoluzione con proiezione max-norm dei pesi prima del forward."""

    def __init__(self, *args: Any, max_norm: float = 1.0, **kwargs: Any) -> None:
        self.max_norm = float(max_norm)
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super().forward(x)


class LinearWithMaxNorm(nn.Linear):
    """Strato lineare con vincolo max-norm sulle unità di output."""

    def __init__(self, *args: Any, max_norm: float = 0.25, **kwargs: Any) -> None:
        self.max_norm = float(max_norm)
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super().forward(x)


class EEGNet(nn.Module):
    """
    EEGNet compatta: temporal -> depthwise spatial -> separable temporal.

    La convoluzione depthwise spaziale ha groups=F1: ciascun filtro temporale
    apprende D proiezioni spaziali indipendenti attraverso tutti i canali.
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        config: EEGNetConfig,
    ) -> None:
        super().__init__()
        temporal_filters = config.f1
        spatial_filters = config.f1 * config.depth_multiplier
        self.temporal_block = nn.Sequential(
            nn.Conv2d(
                1,
                temporal_filters,
                kernel_size=(1, config.temporal_kernel),
                padding="same",
                bias=False,
            ),
            nn.BatchNorm2d(temporal_filters),
            Conv2dWithMaxNorm(
                temporal_filters,
                spatial_filters,
                kernel_size=(n_channels, 1),
                groups=temporal_filters,
                bias=False,
                max_norm=config.spatial_max_norm,
            ),
            nn.BatchNorm2d(spatial_filters),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, config.pool1)),
            nn.Dropout(config.dropout),
        )
        self.separable_block = nn.Sequential(
            nn.Conv2d(
                spatial_filters,
                spatial_filters,
                kernel_size=(1, config.separable_kernel),
                padding="same",
                groups=spatial_filters,
                bias=False,
            ),
            nn.Conv2d(spatial_filters, config.f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(config.f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, config.pool2)),
            nn.Dropout(config.dropout),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            features = self.separable_block(self.temporal_block(dummy))
            self.feature_shape = tuple(features.shape[1:])
            self.flattened_features = int(features.numel())
        self.classifier = LinearWithMaxNorm(
            self.flattened_features,
            n_classes,
            max_norm=config.classifier_max_norm,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.temporal_block(x)
        x = self.separable_block(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def parameter_table(model: nn.Module) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "parameter": name,
            "shape": "x".join(str(value) for value in parameter.shape),
            "n_parameters": int(parameter.numel()),
            "trainable": bool(parameter.requires_grad),
        }
        for name, parameter in model.named_parameters()
    ])


def build_model(
    data: dict[str, Any], architecture: EEGNetConfig, device: torch.device
) -> EEGNet:
    return EEGNet(
        n_channels=data["X"].shape[1],
        n_samples=data["X"].shape[2],
        n_classes=len(data["class_names"]),
        config=architecture,
    ).to(device)


def run_training_only_preflight(
    data: dict[str, Any],
    architecture: EEGNetConfig,
    training: TrainingConfig,
    device: torch.device,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    """
    Esegue un vero forward/backward senza osservare validation o outer test.

    Il controllo usa esclusivamente i primi trial dell'indice canonico
    cross-session train. Non produce una stima di performance e non deve
    essere riportato come esperimento.
    """

    canonical_train = data["cross_session_train_indices"]
    n_preflight = min(max(training.batch_size, 32), len(canonical_train))
    indices = canonical_train[:n_preflight]
    mean, std = fit_channel_scaler(
        data["X"], indices, args.scaler_epsilon, args.scaler_chunk_size
    )
    X = apply_channel_scaler(
        data["X"], indices, mean, std, args.scaler_chunk_size
    )
    y = data["y"][indices]
    set_global_seed(args.seeds[0])
    model = build_model(data, architecture, device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=training.learning_rate,
        weight_decay=training.weight_decay,
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=training.label_smoothing)
    features = torch.from_numpy(X).unsqueeze(1).to(device)
    targets = torch.from_numpy(y.astype(np.int64)).to(device)
    optimizer.zero_grad(set_to_none=True)
    use_amp = bool(args.amp and device.type == "cuda")
    grad_scaler = make_grad_scaler(use_amp)
    with autocast_context(device, use_amp):
        logits = model(features)
        loss = criterion(logits, targets)
    grad_scaler.scale(loss).backward()
    grad_scaler.unscale_(optimizer)
    if training.gradient_clip_norm > 0:
        gradient_norm = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), training.gradient_clip_norm
        ))
    else:
        squared_norm = sum(
            float(parameter.grad.detach().norm(2).item()) ** 2
            for parameter in model.parameters() if parameter.grad is not None
        )
        gradient_norm = float(squared_norm ** 0.5)
    grad_scaler.step(optimizer)
    grad_scaler.update()
    expected_shape = (n_preflight, len(data["class_names"]))
    payload = {
        "status": "passed",
        "scope": "training_data_only_no_validation_no_outer_test",
        "n_trials": n_preflight,
        "input_shape": list(features.shape),
        "logit_shape": list(logits.shape),
        "expected_logit_shape": list(expected_shape),
        "shape_passed": tuple(logits.shape) == expected_shape,
        "finite_logits": bool(torch.isfinite(logits).all().item()),
        "finite_loss": bool(torch.isfinite(loss).item()),
        "loss": float(loss.detach().cpu().item()),
        "gradient_norm": gradient_norm,
        "trainable_parameters": count_parameters(model),
        "device": str(device),
        "amp": use_amp,
    }
    if args.strict and not all([
        payload["shape_passed"], payload["finite_logits"],
        payload["finite_loss"], np.isfinite(gradient_norm),
    ]):
        raise RuntimeError(f"EEGNet preflight fallito: {payload}")
    save_json(payload, output_dir / "training_only_preflight.json")
    print_header("EEGNET TRAINING-ONLY PREFLIGHT COMPLETATO")
    print(json.dumps(payload, indent=2), flush=True)
    del model, features, targets, X
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return payload


# ----------------------------------------------------------------------
# DATA LOADER E METRICHE
# ----------------------------------------------------------------------

def make_loader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
    pin_memory: bool,
) -> DataLoader:
    tensor_x = torch.from_numpy(np.ascontiguousarray(X)).unsqueeze(1)
    tensor_y = torch.from_numpy(np.asarray(y, dtype=np.int64))
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        TensorDataset(tensor_x, tensor_y),
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        generator=generator,
    )


def expected_calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probability: np.ndarray,
    n_bins: int,
) -> tuple[float, pd.DataFrame]:
    confidence = probability.max(axis=1)
    correct = (y_true == y_pred).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rows: list[dict[str, Any]] = []
    for index in range(n_bins):
        lower, upper = edges[index], edges[index + 1]
        mask = (
            (confidence >= lower) & (confidence <= upper)
            if index == n_bins - 1
            else (confidence >= lower) & (confidence < upper)
        )
        count = int(mask.sum())
        mean_confidence = float(confidence[mask].mean()) if count else np.nan
        empirical_accuracy = float(correct[mask].mean()) if count else np.nan
        if count:
            ece += count / len(y_true) * abs(empirical_accuracy - mean_confidence)
        rows.append({
            "bin": index + 1,
            "lower": lower,
            "upper": upper,
            "count": count,
            "mean_confidence": mean_confidence,
            "empirical_accuracy": empirical_accuracy,
        })
    return float(ece), pd.DataFrame(rows)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probability: np.ndarray,
    n_classes: int,
    calibration_bins: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    one_hot = label_binarize(y_true, classes=np.arange(n_classes))
    ece, bins = expected_calibration_error(
        y_true, y_pred, probability, calibration_bins
    )
    try:
        auc_value = roc_auc_score(
            y_true,
            probability,
            labels=np.arange(n_classes),
            average="macro",
            multi_class="ovr",
        )
    except ValueError:
        auc_value = np.nan
    return {
        "n_trials": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_ovr_roc_auc": float(auc_value),
        "log_loss": float(log_loss(y_true, probability, labels=np.arange(n_classes))),
        "multiclass_brier": float(
            np.mean(np.sum((probability - one_hot) ** 2, axis=1))
        ),
        "ece": ece,
    }, bins


def classification_report_frame(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]
) -> pd.DataFrame:
    precision, recall, f1_values, support = precision_recall_fscore_support(
        y_true, y_pred, labels=np.arange(len(class_names)), zero_division=0
    )
    return pd.DataFrame({
        "class_id": np.arange(len(class_names)),
        "class_name": class_names,
        "precision": precision,
        "recall": recall,
        "f1": f1_values,
        "support": support,
    })


def compute_learning_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, float]:
    """Metriche leggere calcolate a ogni epoca per train/validation."""

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
    }


def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    calibration_bins: int,
    full_metrics: bool = True,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    true_rows: list[np.ndarray] = []
    prediction_rows: list[np.ndarray] = []
    probability_rows: list[np.ndarray] = []
    with torch.no_grad():
        for features, targets in loader:
            features = features.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with autocast_context(device, use_amp):
                logits = model(features)
                loss = criterion(logits, targets)
            probability = F.softmax(logits.float(), dim=1)
            prediction = probability.argmax(dim=1)
            total_loss += float(loss.item()) * len(targets)
            true_rows.append(targets.cpu().numpy())
            prediction_rows.append(prediction.cpu().numpy())
            probability_rows.append(probability.cpu().numpy())
    y_true = np.concatenate(true_rows)
    y_pred = np.concatenate(prediction_rows)
    probability = np.concatenate(probability_rows)
    if full_metrics:
        metrics, _ = compute_metrics(
            y_true, y_pred, probability, probability.shape[1], calibration_bins
        )
    else:
        metrics = compute_learning_metrics(y_true, y_pred)
    metrics["loss"] = float(total_loss / len(y_true))
    return metrics, y_true, y_pred, probability


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    grad_scaler: Any,
    device: torch.device,
    use_amp: bool,
    gradient_clip_norm: float,
    calibration_bins: int,
) -> dict[str, Any]:
    model.train()
    total_loss = 0.0
    true_rows: list[np.ndarray] = []
    prediction_rows: list[np.ndarray] = []
    probability_rows: list[np.ndarray] = []
    for features, targets in loader:
        features = features.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device, use_amp):
            logits = model(features)
            loss = criterion(logits, targets)
        grad_scaler.scale(loss).backward()
        if gradient_clip_norm > 0:
            grad_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm)
        grad_scaler.step(optimizer)
        grad_scaler.update()

        probability = F.softmax(logits.detach().float(), dim=1)
        prediction = probability.argmax(dim=1)
        total_loss += float(loss.item()) * len(targets)
        true_rows.append(targets.detach().cpu().numpy())
        prediction_rows.append(prediction.cpu().numpy())
        probability_rows.append(probability.cpu().numpy())

    y_true = np.concatenate(true_rows)
    y_pred = np.concatenate(prediction_rows)
    probability = np.concatenate(probability_rows)
    metrics = compute_learning_metrics(y_true, y_pred)
    metrics["loss"] = float(total_loss / len(y_true))
    return metrics


# ----------------------------------------------------------------------
# TRAINING: SELEZIONE DELL'EPOCA E REFIT
# ----------------------------------------------------------------------

def format_epoch_line(
    context: str,
    epoch: int,
    maximum: int,
    train_metrics: dict[str, Any],
    validation_metrics: dict[str, Any] | None,
    elapsed: float,
    improved: bool = False,
    patience_counter: int | None = None,
) -> str:
    line = (
        f"{context} | epoch {epoch:03d}/{maximum:03d} | "
        f"train loss={train_metrics['loss']:.4f} "
        f"acc={train_metrics['accuracy']:.4f} "
        f"bal_acc={train_metrics['balanced_accuracy']:.4f} "
        f"macro-F1={train_metrics['macro_f1']:.4f}"
    )
    if validation_metrics is not None:
        line += (
            f" | val loss={validation_metrics['loss']:.4f} "
            f"acc={validation_metrics['accuracy']:.4f} "
            f"bal_acc={validation_metrics['balanced_accuracy']:.4f} "
            f"macro-F1={validation_metrics['macro_f1']:.4f}"
        )
        if patience_counter is not None:
            line += f" | patience={patience_counter}"
    line += f" | {elapsed:.1f}s"
    if improved:
        line += " | BEST"
    return line


def selection_training(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    config: TrainingConfig,
    device: torch.device,
    use_amp: bool,
    calibration_bins: int,
    print_every: int,
    context: str,
) -> tuple[pd.DataFrame, int, dict[str, torch.Tensor], dict[str, Any]]:
    """Early stopping sulla sola inner validation; nessun accesso al test."""

    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    grad_scaler = make_grad_scaler(use_amp)
    best_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_validation: dict[str, Any] = {}
    bad_epochs = 0
    rows: list[dict[str, Any]] = []

    for epoch in range(1, config.max_epochs + 1):
        started = time.perf_counter()
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, grad_scaler,
            device, use_amp, config.gradient_clip_norm, calibration_bins,
        )
        validation_metrics, _, _, _ = evaluate_loader(
            model, validation_loader, criterion, device, use_amp,
            calibration_bins, full_metrics=False,
        )
        elapsed = time.perf_counter() - started
        improved = validation_metrics["loss"] < best_loss - config.min_delta
        if improved:
            best_loss = float(validation_metrics["loss"])
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_validation = copy.deepcopy(validation_metrics)
            bad_epochs = 0
        else:
            bad_epochs += 1
        row: dict[str, Any] = {
            "phase": "inner_selection",
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": elapsed,
            "is_best_epoch": improved,
            "patience_counter": bad_epochs,
        }
        row.update({f"train_{key}": value for key, value in train_metrics.items()
                    if key in ["loss", "accuracy", "balanced_accuracy", "macro_f1"]})
        row.update({f"val_{key}": value for key, value in validation_metrics.items()
                    if key in ["loss", "accuracy", "balanced_accuracy", "macro_f1"]})
        rows.append(row)
        if epoch % print_every == 0 or epoch == 1 or improved:
            print(format_epoch_line(
                context, epoch, config.max_epochs, train_metrics,
                validation_metrics, elapsed, improved, bad_epochs,
            ), flush=True)
        if bad_epochs >= config.patience:
            print(
                f"{context} | early stopping a epoca {epoch}; "
                f"best_epoch={best_epoch}, best_val_loss={best_loss:.4f}",
                flush=True,
            )
            break
    if best_state is None or best_epoch < 1:
        raise RuntimeError(f"{context}: nessun checkpoint di validation disponibile.")
    return pd.DataFrame(rows), best_epoch, best_state, best_validation


def refit_training(
    model: nn.Module,
    train_loader: DataLoader,
    selected_epochs: int,
    config: TrainingConfig,
    device: torch.device,
    use_amp: bool,
    calibration_bins: int,
    print_every: int,
    context: str,
) -> pd.DataFrame:
    """Refit sul completo outer train per un numero prespecificato di epoche."""

    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    grad_scaler = make_grad_scaler(use_amp)
    rows: list[dict[str, Any]] = []
    for epoch in range(1, selected_epochs + 1):
        started = time.perf_counter()
        train_metrics = train_epoch(
            model, train_loader, criterion, optimizer, grad_scaler,
            device, use_amp, config.gradient_clip_norm, calibration_bins,
        )
        elapsed = time.perf_counter() - started
        rows.append({
            "phase": "outer_refit",
            "epoch": epoch,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "epoch_seconds": elapsed,
            **{f"train_{key}": value for key, value in train_metrics.items()
               if key in ["loss", "accuracy", "balanced_accuracy", "macro_f1"]},
        })
        if epoch % print_every == 0 or epoch == 1 or epoch == selected_epochs:
            print(format_epoch_line(
                context, epoch, selected_epochs, train_metrics, None, elapsed
            ), flush=True)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# PREDIZIONI E AGGREGAZIONE
# ----------------------------------------------------------------------

def predictions_frame(
    data: dict[str, Any],
    indices: np.ndarray,
    y_pred: np.ndarray,
    probability: np.ndarray,
    protocol: str,
    unit: dict[str, Any],
    seed: int,
) -> pd.DataFrame:
    y_true = data["y"][indices]
    frame = pd.DataFrame({
        "protocol": protocol,
        "model": "eegnet",
        "unit_id": unit["unit_id"],
        "outer_fold": unit["outer_fold"],
        "held_out_subject": unit["held_out_subject"],
        "seed": seed,
        "canonical_trial_index": indices,
        "source_row_index": data["source_row_index"][indices],
        "subject": data["subject_ids"][indices],
        "session": data["session_ids"][indices],
        "run": data["run_ids"][indices],
        "y_true": y_true,
        "y_pred": y_pred,
        "true_label": [data["class_names"][value] for value in y_true],
        "predicted_label": [data["class_names"][value] for value in y_pred],
        "true_command": [data["command_names"][value] for value in y_true],
        "predicted_command": [data["command_names"][value] for value in y_pred],
        "confidence": probability.max(axis=1),
        "correct": y_true == y_pred,
    })
    for class_index, class_name in enumerate(data["class_names"]):
        frame[f"prob_{class_name}"] = probability[:, class_index]
    return frame


def metrics_from_prediction_frame(
    frame: pd.DataFrame, class_names: list[str], calibration_bins: int
) -> tuple[dict[str, Any], pd.DataFrame]:
    probability = frame[[f"prob_{name}" for name in class_names]].to_numpy(float)
    return compute_metrics(
        frame["y_true"].to_numpy(int),
        frame["y_pred"].to_numpy(int),
        probability,
        len(class_names),
        calibration_bins,
    )


def subject_metrics_from_predictions(
    predictions: pd.DataFrame, class_names: list[str], calibration_bins: int
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouping = ["seed", "subject"] if "seed" in predictions.columns else ["subject"]
    for keys, subset in predictions.groupby(grouping, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        metrics, _ = metrics_from_prediction_frame(subset, class_names, calibration_bins)
        row = dict(zip(grouping, keys))
        rows.append({**row, **metrics})
    return pd.DataFrame(rows)


def ensemble_predictions(
    predictions: pd.DataFrame, data: dict[str, Any], strict: bool
) -> pd.DataFrame:
    probability_columns = [f"prob_{name}" for name in data["class_names"]]
    expected_replicates = predictions["seed"].nunique()
    counts = predictions.groupby("canonical_trial_index")["seed"].nunique()
    if strict and not (counts == expected_replicates).all():
        raise ValueError("Non tutti i trial hanno una predizione per ciascun seed.")
    metadata_columns = [
        "protocol", "unit_id", "outer_fold", "held_out_subject",
        "canonical_trial_index", "source_row_index", "subject", "session",
        "run", "y_true", "true_label", "true_command",
    ]
    metadata = predictions.groupby("canonical_trial_index", as_index=False)[
        metadata_columns
    ].first()
    probabilities = predictions.groupby("canonical_trial_index", as_index=False)[
        probability_columns
    ].mean()
    result = metadata.merge(probabilities, on="canonical_trial_index", validate="one_to_one")
    probability = result[probability_columns].to_numpy(float)
    y_pred = probability.argmax(axis=1)
    result.insert(1, "model", "eegnet_seed_ensemble")
    result["seed"] = "ensemble"
    result["y_pred"] = y_pred
    result["predicted_label"] = [data["class_names"][value] for value in y_pred]
    result["predicted_command"] = [data["command_names"][value] for value in y_pred]
    result["confidence"] = probability.max(axis=1)
    result["correct"] = result["y_true"].to_numpy(int) == y_pred
    return result


def bootstrap_subject_summary(
    subject_metrics: pd.DataFrame, iterations: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for metric in METRIC_COLUMNS:
        values = subject_metrics[metric].to_numpy(float)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        samples = np.empty(iterations, dtype=float)
        for iteration in range(iterations):
            samples[iteration] = rng.choice(
                values, size=len(values), replace=True
            ).mean()
        rows.append({
            "metric": metric,
            "bootstrap_unit": "subject",
            "n_subjects": len(values),
            "subject_mean": float(values.mean()),
            "subject_std": float(values.std(ddof=1) if len(values) > 1 else 0.0),
            "ci95_low": float(np.quantile(samples, 0.025)),
            "ci95_high": float(np.quantile(samples, 0.975)),
            "iterations": iterations,
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# FIGURE DI APPRENDIMENTO E VALUTAZIONE
# ----------------------------------------------------------------------

def plot_selection_history(
    history: pd.DataFrame, best_epoch: int, directory: Path, dpi: int
) -> list[Path]:
    figure, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    definitions = [
        ("loss", "Loss", None),
        ("accuracy", "Accuracy", (0.0, 1.0)),
        ("balanced_accuracy", "Balanced accuracy", (0.0, 1.0)),
        ("macro_f1", "Macro-F1", (0.0, 1.0)),
    ]
    for axis, (column, label, limits) in zip(axes.ravel(), definitions):
        axis.plot(history["epoch"], history[f"train_{column}"], label="Inner train")
        axis.plot(history["epoch"], history[f"val_{column}"], label="Inner validation")
        axis.axvline(best_epoch, color="#D62728", linestyle="--", label="Selected epoch")
        axis.set_ylabel(label)
        if limits is not None:
            axis.set_ylim(*limits)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 1].set_xlabel("Epoch")
    figure.suptitle("EEGNet inner-training learning curves")
    figure.tight_layout()
    return save_figure_pair(figure, directory, "selection_learning_curves", dpi)


def plot_refit_history(
    history: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for axis, (column, label) in zip(axes.ravel(), [
        ("train_loss", "Cross-entropy loss"),
        ("train_accuracy", "Accuracy"),
        ("train_balanced_accuracy", "Balanced accuracy"),
        ("train_macro_f1", "Macro-F1"),
    ]):
        axis.plot(history["epoch"], history[column], color="#1F77B4")
        axis.set_xlabel("Epoch")
        axis.set_ylabel(label)
        if column != "train_loss":
            axis.set_ylim(0.0, 1.0)
        axis.grid(alpha=0.25)
    figure.suptitle("EEGNet outer-train refit curves (test not evaluated per epoch)")
    figure.tight_layout()
    return save_figure_pair(figure, directory, "refit_learning_curves", dpi)


def plot_average_learning_curves(
    histories: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    selection = histories[histories["phase"] == "inner_selection"].copy()
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for axis, metric, label in [
        (axes[0], "loss", "Loss"),
        (axes[1], "macro_f1", "Macro-F1"),
    ]:
        for role, color in [("train", "#1F77B4"), ("val", "#FF7F0E")]:
            column = f"{role}_{metric}"
            grouped = selection.groupby("epoch")[column].agg(["mean", "std", "count"])
            x = grouped.index.to_numpy()
            mean = grouped["mean"].to_numpy()
            std = grouped["std"].fillna(0.0).to_numpy()
            axis.plot(x, mean, label=role.capitalize(), color=color)
            axis.fill_between(x, mean - std, mean + std, color=color, alpha=0.18)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(label)
        if metric != "loss":
            axis.set_ylim(0.0, 1.0)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    figure.suptitle("Mean inner learning curves across units and seeds (mean ± SD)")
    figure.tight_layout()
    return save_figure_pair(figure, directory, "aggregate_selection_learning_curves", dpi)


def plot_confusion_matrices(
    predictions: pd.DataFrame, class_names: list[str], directory: Path, dpi: int
) -> list[Path]:
    counts = confusion_matrix(
        predictions["y_true"], predictions["y_pred"],
        labels=np.arange(len(class_names)),
    )
    normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for axis, matrix, title, value_format in [
        (axes[0], counts, "Counts", "d"),
        (axes[1], normalized, "Row-normalized", ".2f"),
    ]:
        image = axis.imshow(matrix, cmap="Blues", vmin=0)
        maximum = matrix.max() if matrix.size else 0
        for row in range(len(class_names)):
            for column in range(len(class_names)):
                axis.text(
                    column, row, format(matrix[row, column], value_format),
                    ha="center", va="center",
                    color="white" if maximum and matrix[row, column] > maximum / 2 else "black",
                )
        axis.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
        axis.set_yticks(range(len(class_names)), class_names)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046)
    figure.suptitle("EEGNet outer-test confusion matrices — seed ensemble")
    figure.tight_layout()
    return save_figure_pair(figure, directory, "ensemble_confusion_matrices", dpi)


def plot_roc_curves(
    predictions: pd.DataFrame, class_names: list[str], directory: Path, dpi: int
) -> list[Path]:
    y_true = predictions["y_true"].to_numpy(int)
    probability = predictions[[f"prob_{name}" for name in class_names]].to_numpy(float)
    one_hot = label_binarize(y_true, classes=np.arange(len(class_names)))
    figure, axis = plt.subplots(figsize=(8, 6.5))
    for index, class_name in enumerate(class_names):
        false_positive, true_positive, _ = roc_curve(one_hot[:, index], probability[:, index])
        auc_value = float(np.trapezoid(true_positive, false_positive))
        axis.plot(false_positive, true_positive, label=f"{class_name} (AUC={auc_value:.3f})")
    axis.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    axis.set_xlabel("False-positive rate")
    axis.set_ylabel("True-positive rate")
    axis.set_title("EEGNet ensemble one-vs-rest ROC curves")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    return save_figure_pair(figure, directory, "ensemble_roc_curves_ovr", dpi)


def plot_reliability(
    calibration: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    valid = calibration[calibration["count"] > 0]
    figure, axis = plt.subplots(figsize=(6.5, 6))
    axis.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    axis.plot(
        valid["mean_confidence"], valid["empirical_accuracy"],
        marker="o", linewidth=2, label="EEGNet ensemble",
    )
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xlabel("Mean confidence")
    axis.set_ylabel("Empirical accuracy")
    axis.set_title("Top-label reliability diagram")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    return save_figure_pair(figure, directory, "ensemble_reliability_diagram", dpi)


def plot_class_metrics(
    report: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    positions = np.arange(len(report))
    width = 0.25
    figure, axis = plt.subplots(figsize=(10, 5.5))
    for offset, column, label in [
        (-width, "precision", "Precision"),
        (0.0, "recall", "Recall"),
        (width, "f1", "F1"),
    ]:
        axis.bar(positions + offset, report[column], width, label=label)
    axis.set_xticks(positions, report["class_name"], rotation=25, ha="right")
    axis.set_ylim(0.0, 1.0)
    axis.set_ylabel("Score")
    axis.set_title("EEGNet ensemble class-wise metrics")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    return save_figure_pair(figure, directory, "ensemble_class_metrics", dpi)


def plot_confidence_distribution(
    predictions: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    figure, axis = plt.subplots(figsize=(8, 5.5))
    for correct, label, color in [
        (True, "Correct", "#2CA02C"),
        (False, "Incorrect", "#D62728"),
    ]:
        values = predictions.loc[predictions["correct"] == correct, "confidence"]
        axis.hist(values, bins=np.linspace(0.25, 1.0, 25), alpha=0.55,
                  density=True, label=label, color=color)
    axis.set_xlabel("Maximum predicted probability")
    axis.set_ylabel("Density")
    axis.set_title("EEGNet ensemble confidence distribution")
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    figure.tight_layout()
    return save_figure_pair(figure, directory, "ensemble_confidence_distribution", dpi)


def plot_subject_seed_heatmap(
    metrics: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    matrix = metrics.pivot(index="subject", columns="seed", values="macro_f1")
    figure, axis = plt.subplots(figsize=(9, 6))
    image = axis.imshow(matrix.to_numpy(), cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, f"{matrix.iloc[row, column]:.2f}",
                      ha="center", va="center", color="white")
    axis.set_xticks(range(matrix.shape[1]), [str(value) for value in matrix.columns])
    axis.set_yticks(range(matrix.shape[0]), [str(value) for value in matrix.index])
    axis.set_xlabel("Seed")
    axis.set_ylabel("Subject")
    axis.set_title("Outer-test macro-F1 by subject and seed")
    figure.colorbar(image, ax=axis, label="Macro-F1")
    figure.tight_layout()
    return save_figure_pair(figure, directory, "subject_seed_macro_f1_heatmap", dpi)


def plot_ensemble_subject_performance(
    metrics: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    ordered = metrics.sort_values("subject").reset_index(drop=True)
    positions = np.arange(len(ordered))
    width = 0.36
    figure, axis = plt.subplots(figsize=(11, 5.5))
    axis.bar(
        positions - width / 2, ordered["accuracy"], width, label="Accuracy"
    )
    axis.bar(
        positions + width / 2, ordered["macro_f1"], width, label="Macro-F1"
    )
    axis.axhline(
        CHANCE_LEVEL, linestyle="--", color="#D62728", label="Chance accuracy"
    )
    axis.set_xticks(positions, [str(value) for value in ordered["subject"]])
    axis.set_xlabel("Subject")
    axis.set_ylabel("Score")
    axis.set_ylim(0.0, 1.0)
    axis.set_title("EEGNet seed-ensemble performance by subject")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False)
    figure.tight_layout()
    return save_figure_pair(
        figure, directory, "ensemble_subject_performance", dpi
    )


def plot_seed_variability(
    seed_metrics: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, metric, label in [
        (axes[0], "accuracy", "Accuracy"),
        (axes[1], "macro_f1", "Macro-F1"),
    ]:
        axis.plot(seed_metrics["seed"].astype(str), seed_metrics[metric], marker="o")
        axis.axhline(seed_metrics[metric].mean(), linestyle="--", color="#D62728",
                     label=f"Mean={seed_metrics[metric].mean():.3f}")
        axis.set_ylim(0.0, 1.0)
        axis.set_xlabel("Seed")
        axis.set_ylabel(label)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False)
    figure.suptitle("EEGNet outer-test variability across prespecified seeds")
    figure.tight_layout()
    return save_figure_pair(figure, directory, "seed_variability", dpi)


def plot_selected_epochs(
    unit_metrics: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    figure, axis = plt.subplots(figsize=(9, 5.5))
    seeds = sorted(unit_metrics["seed"].unique())
    values = [
        unit_metrics.loc[unit_metrics["seed"] == seed, "selected_epoch"].to_numpy()
        for seed in seeds
    ]
    axis.boxplot(values, tick_labels=[str(seed) for seed in seeds], showmeans=True)
    axis.set_xlabel("Seed")
    axis.set_ylabel("Selected epoch")
    axis.set_title("Early-stopping epoch distribution across evaluation units")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return save_figure_pair(figure, directory, "selected_epoch_distribution", dpi)


# ----------------------------------------------------------------------
# ESECUZIONE DI UNA UNITÀ E DI UN PROTOCOLLO
# ----------------------------------------------------------------------

def run_unit_seed(
    protocol: str,
    unit: dict[str, Any],
    seed: int,
    seed_position: int,
    data: dict[str, Any],
    architecture: EEGNetConfig,
    training: TrainingConfig,
    device: torch.device,
    args: argparse.Namespace,
    protocol_dir: Path,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Seleziona l'epoca, rifitta e valuta una sola volta l'outer test."""

    validate_unit(unit, data, args.strict)
    unit_dir = protocol_dir / unit["unit_id"] / f"seed_{seed}"
    figure_dir = unit_dir / "figures"
    unit_dir.mkdir(parents=True, exist_ok=True)

    split_index = (seed_position + unit["outer_fold"] - 1) % len(unit["inner_splits"])
    inner_train, inner_validation = unit["inner_splits"][split_index]
    outer_train = np.asarray(unit["train_indices"], dtype=np.int64)
    outer_test = np.asarray(unit["test_indices"], dtype=np.int64)
    split_payload = {
        "protocol": protocol,
        "unit_id": unit["unit_id"],
        "outer_fold": unit["outer_fold"],
        "held_out_subject": unit["held_out_subject"],
        "seed": seed,
        "inner_split_index_zero_based": split_index,
        "inner_grouping": unit["inner_grouping"],
        "n_inner_train": len(inner_train),
        "n_inner_validation": len(inner_validation),
        "n_outer_train": len(outer_train),
        "n_outer_test": len(outer_test),
        "inner_train_subjects": sorted(np.unique(data["subject_ids"][inner_train]).tolist()),
        "inner_validation_subjects": sorted(
            np.unique(data["subject_ids"][inner_validation]).tolist()
        ),
        "outer_test_subjects": sorted(np.unique(data["subject_ids"][outer_test]).tolist()),
        "selection_policy": "validation_loss_early_stopping_train_only",
        "test_access_policy": "once_after_outer_refit_per_seed",
    }
    save_json(split_payload, unit_dir / "split_summary.json")
    np.savez_compressed(
        unit_dir / "split_indices.npz",
        inner_train_indices=inner_train,
        inner_validation_indices=inner_validation,
        outer_train_indices=outer_train,
        outer_test_indices=outer_test,
    )

    print_header(
        f"{protocol.upper()} | {unit['unit_id']} | SEED {seed} | INNER SELECTION"
    )
    print(
        f"inner train={len(inner_train)} validation={len(inner_validation)} | "
        f"outer train={len(outer_train)} test={len(outer_test)} | "
        f"validation subjects={split_payload['inner_validation_subjects']}",
        flush=True,
    )

    # FASE A: scaler fit esclusivamente sull'inner train.
    inner_mean, inner_std = fit_channel_scaler(
        data["X"], inner_train, args.scaler_epsilon, args.scaler_chunk_size
    )
    X_inner_train = apply_channel_scaler(
        data["X"], inner_train, inner_mean, inner_std, args.scaler_chunk_size
    )
    X_inner_validation = apply_channel_scaler(
        data["X"], inner_validation, inner_mean, inner_std, args.scaler_chunk_size
    )
    scaling_rows = [
        scaling_summary(X_inner_train, "inner_train"),
        scaling_summary(X_inner_validation, "inner_validation"),
    ]
    set_global_seed(seed)
    selection_model = build_model(data, architecture, device)
    train_loader = make_loader(
        X_inner_train, data["y"][inner_train], training.batch_size, True,
        seed, args.num_workers, device.type == "cuda",
    )
    validation_loader = make_loader(
        X_inner_validation, data["y"][inner_validation], training.batch_size,
        False, seed, args.num_workers, device.type == "cuda",
    )
    selection_history, selected_epoch, selected_state, best_validation = selection_training(
        selection_model,
        train_loader,
        validation_loader,
        training,
        device,
        bool(args.amp and device.type == "cuda"),
        args.calibration_bins,
        args.print_every,
        f"[{protocol}/{unit['unit_id']}/seed={seed}/selection]",
    )
    selection_history.to_csv(unit_dir / "selection_history.csv", index=False)
    plot_selection_history(selection_history, selected_epoch, figure_dir, args.figure_dpi)
    if args.save_models:
        torch.save({
            "model_state_dict": selected_state,
            "selected_epoch": selected_epoch,
            "best_validation_metrics": best_validation,
            "architecture": asdict(architecture),
            "training": asdict(training),
            "seed": seed,
            "split": split_payload,
        }, unit_dir / "inner_selection_best_checkpoint.pt")
    del selection_model, train_loader, validation_loader
    del X_inner_train, X_inner_validation
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # FASE B: nuovo scaler e modello reinizializzato sull'intero outer train.
    print_header(
        f"{protocol.upper()} | {unit['unit_id']} | SEED {seed} | OUTER REFIT"
    )
    print(
        f"selected_epoch={selected_epoch} da inner validation; "
        "il test non verrà valutato durante il refit.",
        flush=True,
    )
    outer_mean, outer_std = fit_channel_scaler(
        data["X"], outer_train, args.scaler_epsilon, args.scaler_chunk_size
    )
    X_outer_train = apply_channel_scaler(
        data["X"], outer_train, outer_mean, outer_std, args.scaler_chunk_size
    )
    X_outer_test = apply_channel_scaler(
        data["X"], outer_test, outer_mean, outer_std, args.scaler_chunk_size
    )
    scaling_rows.extend([
        scaling_summary(X_outer_train, "outer_train"),
        scaling_summary(X_outer_test, "outer_test"),
    ])
    pd.DataFrame(scaling_rows).to_csv(unit_dir / "scaling_checks.csv", index=False)
    np.savez_compressed(
        unit_dir / "outer_train_channel_scaler.npz",
        mean=outer_mean,
        std=outer_std,
        epsilon=np.asarray(args.scaler_epsilon),
        fit_scope=np.asarray("outer_train_only"),
    )

    set_global_seed(seed)
    final_model = build_model(data, architecture, device)
    outer_train_loader = make_loader(
        X_outer_train, data["y"][outer_train], training.batch_size, True,
        seed, args.num_workers, device.type == "cuda",
    )
    refit_history = refit_training(
        final_model,
        outer_train_loader,
        selected_epoch,
        training,
        device,
        bool(args.amp and device.type == "cuda"),
        args.calibration_bins,
        args.print_every,
        f"[{protocol}/{unit['unit_id']}/seed={seed}/refit]",
    )
    refit_history.to_csv(unit_dir / "refit_history.csv", index=False)
    plot_refit_history(refit_history, figure_dir, args.figure_dpi)

    # Unico accesso valutativo all'outer test per questa replica.
    test_loader = make_loader(
        X_outer_test, data["y"][outer_test], training.batch_size, False,
        seed, args.num_workers, device.type == "cuda",
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=training.label_smoothing)
    test_metrics, y_true, y_pred, probability = evaluate_loader(
        final_model,
        test_loader,
        criterion,
        device,
        bool(args.amp and device.type == "cuda"),
        args.calibration_bins,
    )
    test_metrics.update({
        "protocol": protocol,
        "unit_id": unit["unit_id"],
        "outer_fold": unit["outer_fold"],
        "held_out_subject": unit["held_out_subject"],
        "seed": seed,
        "selected_epoch": selected_epoch,
        "best_inner_validation_loss": best_validation["loss"],
        "best_inner_validation_accuracy": best_validation["accuracy"],
        "best_inner_validation_macro_f1": best_validation["macro_f1"],
        "trainable_parameters": count_parameters(final_model),
    })
    predictions = predictions_frame(
        data, outer_test, y_pred, probability, protocol, unit, seed
    )
    predictions.to_csv(unit_dir / "test_predictions.csv", index=False)
    save_json(test_metrics, unit_dir / "test_metrics.json")
    report = classification_report_frame(y_true, y_pred, data["class_names"])
    report.to_csv(unit_dir / "classification_report.csv", index=False)
    _, calibration = compute_metrics(
        y_true, y_pred, probability, len(data["class_names"]), args.calibration_bins
    )
    calibration.to_csv(unit_dir / "calibration_bins.csv", index=False)
    parameter_table(final_model).to_csv(unit_dir / "model_parameters.csv", index=False)
    (unit_dir / "model_architecture.txt").write_text(
        f"{final_model}\n\nFeature shape: {final_model.feature_shape}\n"
        f"Flattened features: {final_model.flattened_features}\n"
        f"Trainable parameters: {count_parameters(final_model)}\n",
        encoding="utf-8",
    )
    if args.save_models:
        torch.save({
            "model_state_dict": final_model.state_dict(),
            "architecture": asdict(architecture),
            "training": asdict(training),
            "selected_epoch": selected_epoch,
            "seed": seed,
            "protocol": protocol,
            "unit_id": unit["unit_id"],
            "class_names": data["class_names"],
            "command_names": data["command_names"],
            "channel_names": data["channel_names"],
            "test_metrics": test_metrics,
        }, unit_dir / "eegnet_outer_refit_model.pt")

    print(
        f"OUTER TEST | {protocol}/{unit['unit_id']}/seed={seed} | "
        f"accuracy={test_metrics['accuracy']:.4f} | "
        f"macro-F1={test_metrics['macro_f1']:.4f} | "
        f"kappa={test_metrics['kappa']:.4f} | "
        f"macro-AUC={test_metrics['macro_ovr_roc_auc']:.4f}",
        flush=True,
    )

    selection_history.insert(0, "seed", seed)
    selection_history.insert(0, "unit_id", unit["unit_id"])
    refit_history.insert(0, "seed", seed)
    refit_history.insert(0, "unit_id", unit["unit_id"])
    del final_model, outer_train_loader, test_loader
    del X_outer_train, X_outer_test
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions, test_metrics, selection_history, refit_history


def run_protocol(
    protocol: str,
    data: dict[str, Any],
    loso_dir: Path,
    architecture: EEGNetConfig,
    training: TrainingConfig,
    device: torch.device,
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    protocol_dir = output_dir / protocol
    preflight_protocol_directory(protocol_dir, args.overwrite)
    figures_dir = protocol_dir / "figures"
    # Gli split di base vengono costruiti con il primo seed; la rotazione tra
    # inner fold avviene esplicitamente tramite seed_position.
    units = units_for_protocol(
        protocol, data, loso_dir, args.seeds[0], args.strict
    )
    print_header(f"EEGNET PROTOCOL: {protocol.upper()}")
    print(f"Evaluation units: {len(units)}", flush=True)
    print(f"Seeds: {args.seeds}", flush=True)

    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    selection_histories: list[pd.DataFrame] = []
    refit_histories: list[pd.DataFrame] = []
    for unit_index, unit in enumerate(units, start=1):
        print(
            f"\nUnit {unit_index}/{len(units)}: {unit['unit_id']} | "
            f"train={len(unit['train_indices'])} test={len(unit['test_indices'])}",
            flush=True,
        )
        for seed_position, seed in enumerate(args.seeds):
            predictions, metrics, selection_history, refit_history = run_unit_seed(
                protocol, unit, seed, seed_position, data, architecture,
                training, device, args, protocol_dir,
            )
            prediction_frames.append(predictions)
            metric_rows.append(metrics)
            selection_histories.append(selection_history)
            refit_histories.append(refit_history)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    unit_metrics = pd.DataFrame(metric_rows)
    selection_history = pd.concat(selection_histories, ignore_index=True)
    refit_history = pd.concat(refit_histories, ignore_index=True)
    predictions.to_csv(protocol_dir / "predictions_all_seeds.csv", index=False)
    unit_metrics.to_csv(protocol_dir / "unit_seed_metrics.csv", index=False)
    selection_history.to_csv(protocol_dir / "selection_history_all.csv", index=False)
    refit_history.to_csv(protocol_dir / "refit_history_all.csv", index=False)

    expected_trials = 5184 if protocol == "loso" else 2592
    duplicate_count = int(
        predictions.duplicated(["seed", "canonical_trial_index"]).sum()
    )
    validation_checks = pd.DataFrame([
        {
            "check": "predictions_count",
            "expected": expected_trials * len(args.seeds),
            "observed": len(predictions),
            "passed": len(predictions) == expected_trials * len(args.seeds),
        },
        {
            "check": "no_duplicate_trial_within_seed",
            "expected": 0,
            "observed": duplicate_count,
            "passed": duplicate_count == 0,
        },
        {
            "check": "all_probabilities_finite",
            "expected": True,
            "observed": bool(np.isfinite(
                predictions[[f"prob_{name}" for name in data["class_names"]]]
            ).all().all()),
            "passed": bool(np.isfinite(
                predictions[[f"prob_{name}" for name in data["class_names"]]]
            ).all().all()),
        },
    ])
    validation_checks.to_csv(protocol_dir / "validation_checks.csv", index=False)
    if args.strict and not validation_checks["passed"].all():
        raise RuntimeError(
            f"{protocol}: controlli finali falliti: "
            f"{validation_checks.loc[~validation_checks['passed'], 'check'].tolist()}"
        )

    seed_rows: list[dict[str, Any]] = []
    for seed, subset in predictions.groupby("seed", sort=True):
        metrics, _ = metrics_from_prediction_frame(
            subset, data["class_names"], args.calibration_bins
        )
        seed_rows.append({"protocol": protocol, "seed": int(seed), **metrics})
    seed_metrics = pd.DataFrame(seed_rows)
    seed_metrics.to_csv(protocol_dir / "seed_aggregate_metrics.csv", index=False)

    subject_seed_metrics = subject_metrics_from_predictions(
        predictions, data["class_names"], args.calibration_bins
    )
    subject_seed_metrics.to_csv(protocol_dir / "subject_seed_metrics.csv", index=False)

    ensemble = ensemble_predictions(predictions, data, args.strict)
    ensemble.to_csv(protocol_dir / "ensemble_predictions.csv", index=False)
    ensemble_metrics, ensemble_calibration = metrics_from_prediction_frame(
        ensemble, data["class_names"], args.calibration_bins
    )
    ensemble_metrics.update({
        "protocol": protocol,
        "model": "eegnet_seed_ensemble",
        "n_seeds": len(args.seeds),
        "seeds": args.seeds,
        "evaluation_note": "outer test probabilities averaged across prespecified seeds",
    })
    save_json(ensemble_metrics, protocol_dir / "ensemble_metrics.json")
    pd.DataFrame([ensemble_metrics]).to_csv(
        protocol_dir / "ensemble_metrics.csv", index=False
    )
    ensemble_calibration.to_csv(protocol_dir / "ensemble_calibration_bins.csv", index=False)
    ensemble_report = classification_report_frame(
        ensemble["y_true"].to_numpy(int),
        ensemble["y_pred"].to_numpy(int),
        data["class_names"],
    )
    ensemble_report.to_csv(protocol_dir / "ensemble_classification_report.csv", index=False)
    ensemble_subject_metrics = subject_metrics_from_predictions(
        ensemble.drop(columns=["seed"]), data["class_names"], args.calibration_bins
    )
    ensemble_subject_metrics.to_csv(
        protocol_dir / "ensemble_subject_metrics.csv", index=False
    )
    bootstrap = bootstrap_subject_summary(
        ensemble_subject_metrics, args.bootstrap_iterations, args.seeds[0]
    )
    bootstrap.to_csv(protocol_dir / "ensemble_subject_bootstrap_ci.csv", index=False)

    plot_average_learning_curves(selection_history, figures_dir, args.figure_dpi)
    plot_confusion_matrices(ensemble, data["class_names"], figures_dir, args.figure_dpi)
    plot_roc_curves(ensemble, data["class_names"], figures_dir, args.figure_dpi)
    plot_reliability(ensemble_calibration, figures_dir, args.figure_dpi)
    plot_class_metrics(ensemble_report, figures_dir, args.figure_dpi)
    plot_confidence_distribution(ensemble, figures_dir, args.figure_dpi)
    plot_subject_seed_heatmap(subject_seed_metrics, figures_dir, args.figure_dpi)
    plot_ensemble_subject_performance(
        ensemble_subject_metrics, figures_dir, args.figure_dpi
    )
    plot_seed_variability(seed_metrics, figures_dir, args.figure_dpi)
    plot_selected_epochs(unit_metrics, figures_dir, args.figure_dpi)

    metric_summary_rows: list[dict[str, Any]] = []
    for metric in METRIC_COLUMNS:
        values = seed_metrics[metric].to_numpy(float)
        finite = values[np.isfinite(values)]
        metric_summary_rows.append({
            "protocol": protocol,
            "metric": metric,
            "n_seeds": len(finite),
            "seed_mean": float(finite.mean()) if len(finite) else np.nan,
            "seed_std": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
            "seed_min": float(finite.min()) if len(finite) else np.nan,
            "seed_max": float(finite.max()) if len(finite) else np.nan,
            "ensemble_value": ensemble_metrics[metric],
        })
    metric_summary = pd.DataFrame(metric_summary_rows)
    metric_summary.to_csv(protocol_dir / "seed_and_ensemble_summary.csv", index=False)

    protocol_manifest = {
        "protocol": protocol,
        "n_units": len(units),
        "n_seeds": len(args.seeds),
        "seeds": args.seeds,
        "outer_test_evaluations": "one per prespecified seed after refit",
        "seed_selection_on_test": False,
        "ensemble_prespecified": True,
        "inner_validation_policy": (
            "one group-disjoint inner split per seed, rotated across seeds; "
            "used only for early stopping"
        ),
        "architecture": asdict(architecture),
        "training": asdict(training),
        "ensemble_metrics": ensemble_metrics,
        "output_files": sorted(
            str(path.relative_to(protocol_dir))
            for path in protocol_dir.rglob("*") if path.is_file()
        ),
    }
    save_json(protocol_manifest, protocol_dir / "protocol_manifest.json")
    print(
        f"\nCompleted {protocol}: ensemble accuracy={ensemble_metrics['accuracy']:.4f}, "
        f"macro-F1={ensemble_metrics['macro_f1']:.4f}, "
        f"kappa={ensemble_metrics['kappa']:.4f}, "
        f"macro-AUC={ensemble_metrics['macro_ovr_roc_auc']:.4f}",
        flush=True,
    )
    return ensemble_metrics


# ----------------------------------------------------------------------
# FUNZIONE PRINCIPALE
# ----------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    data_path = args.data_path.resolve()
    loso_dir = args.loso_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    architecture = EEGNetConfig(
        f1=args.f1,
        depth_multiplier=args.depth_multiplier,
        f2=args.f2,
        temporal_kernel=args.temporal_kernel,
        separable_kernel=args.separable_kernel,
        pool1=args.pool1,
        pool2=args.pool2,
        dropout=args.dropout,
        spatial_max_norm=args.spatial_max_norm,
        classifier_max_norm=args.classifier_max_norm,
    )
    training = TrainingConfig(
        max_epochs=args.epochs,
        patience=args.patience,
        min_delta=args.min_delta,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        gradient_clip_norm=args.gradient_clip_norm,
    )
    device, device_info = resolve_device(args)

    print_header("MI EEGNET — LEAKAGE-SAFE MULTI-SEED EVALUATION")
    print(f"Canonical input: {data_path}")
    print(f"LOSO splits:     {loso_dir}")
    print(f"Output:          {output_dir}")
    print(f"Protocol:        {args.protocol}")
    print(f"Seeds:           {args.seeds}")
    print(f"Device:          {device}")
    if device.type == "cuda":
        print(f"GPU:             {device_info['gpu_name']}")
        print(f"GPU memory:      {device_info['gpu_memory_gib']:.1f} GiB")
    print(f"AMP:             {device_info['amp_enabled']}")
    print(f"Epoch log:       ogni {args.print_every} epoca/e")
    print(f"Strict mode:     {args.strict}")

    data = load_canonical_dataset(data_path)
    dataset_checks = validate_dataset(data, args.strict)
    dataset_checks.to_csv(output_dir / "dataset_validation_checks.csv", index=False)
    print(f"Data shape:       {data['X'].shape}")
    print(f"Classes:          {data['class_names']}")
    print(f"Commands:         {data['command_names']} (illustrative mapping)")

    # Salva una descrizione dell'architettura prima di iniziare i training.
    set_global_seed(args.seeds[0])
    preview_model = build_model(data, architecture, torch.device("cpu"))
    parameter_table(preview_model).to_csv(
        output_dir / "eegnet_parameter_table.csv", index=False
    )
    (output_dir / "eegnet_architecture.txt").write_text(
        f"{preview_model}\n\n"
        f"Input: (batch, 1, {data['X'].shape[1]}, {data['X'].shape[2]})\n"
        f"Feature shape: {preview_model.feature_shape}\n"
        f"Flattened features: {preview_model.flattened_features}\n"
        f"Trainable parameters: {count_parameters(preview_model)}\n",
        encoding="utf-8",
    )
    del preview_model

    if args.preflight_only:
        run_training_only_preflight(
            data, architecture, training, device, args, output_dir
        )
        return

    summaries: list[dict[str, Any]] = []
    for protocol in requested_protocols(args.protocol):
        summaries.append(run_protocol(
            protocol, data, loso_dir, architecture, training,
            device, args, output_dir,
        ))
    global_summary = pd.DataFrame(summaries)
    global_summary.to_csv(output_dir / "global_protocol_summary.csv", index=False)

    runtime = time.perf_counter() - started
    manifest = {
        "script": Path(__file__).name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "working_directory": str(Path.cwd()),
        "canonical_dataset": str(data_path),
        "canonical_dataset_sha256": sha256_file(data_path),
        "loso_directory": str(loso_dir),
        "output_directory": str(output_dir),
        "protocols": requested_protocols(args.protocol),
        "seeds": args.seeds,
        "architecture": asdict(architecture),
        "training": asdict(training),
        "device": device_info,
        "runtime_seconds": runtime,
        "test_usage_policy": (
            "outer test evaluated once per prespecified seed after full outer refit; "
            "never used for early stopping or seed selection"
        ),
        "clinical_scope": (
            "offline methodological evaluation; command mapping illustrative; "
            "not clinical validation and not real-time control"
        ),
        "versions": {
            "python": platform.python_version(),
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "scikit_learn": package_version("scikit-learn"),
            "matplotlib": package_version("matplotlib"),
            "torch": torch.__version__,
        },
        "git": git_provenance(Path.cwd()),
        "global_summary": summaries,
    }
    save_json(manifest, output_dir / "eegnet_run_manifest.json")

    print_header("EEGNET PIPELINE COMPLETATA")
    print(global_summary.to_string(index=False), flush=True)
    print(f"\nResults: {output_dir}")
    print(f"Runtime: {runtime / 60:.1f} minutes")
    print(
        "Interpretation reminder: cross-session e LOSO sono protocolli diversi; "
        "i loro point estimate non devono essere confrontati come se provenissero "
        "dallo stesso problema di generalizzazione.",
        flush=True,
    )


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        main()
