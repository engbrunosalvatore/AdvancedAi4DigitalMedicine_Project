#!/usr/bin/env python3

# ======================================================================
# 5 - BASELINE MI FLATTENED: CROSS-SESSION E NESTED LOSO
# ======================================================================
# Progetto:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# Questo script implementa baseline generiche, non EEG-specifiche, per il
# decoding Motor Imagery a quattro classi su BNCI2014_001:
#
# 1. Logistic Regression su epoche EEG flattenate;
# 2. XGBoost su epoche EEG flattenate, se xgboost è installato.
#
# PROTOCOLLO CROSS-SESSION
# -----------------------
# - training finale: sessione 0train;
# - test held-out: sessione 1test;
# - gli stessi nove soggetti compaiono in entrambe le sessioni;
# - gli iperparametri sono selezionati soltanto dentro 0train mediante
#   StratifiedGroupKFold subject-wise;
# - il test 1test non viene usato per preprocessing o model selection.
#
# PROTOCOLLO NESTED LOSO
# ---------------------
# - nove outer fold: un soggetto completamente escluso per volta;
# - otto inner fold subject-wise dentro ogni outer-training set;
# - scaler e classificatore vengono rifittati su ogni inner-training set;
# - dopo la selezione, il modello viene rifittato sull'outer train e valutato
#   una sola volta sul soggetto outer-test;
# - gli indici sono letti dagli output verificati del codice 4b.
#
# PREPROCESSING
# -------------
# L'input canonico del codice 4 non è standardizzato. Ogni trial viene
# flattenato da (canali, campioni) a un vettore 1D. Media e deviazione standard
# feature-wise sono calcolate con PyTorch CUDA esclusivamente sul training
# della fold corrente. Training e inferenza della Logistic Regression
# multinomiale avvengono sulla GPU. Questo impedisce preprocessing leakage.
#
# OUTPUT
# ------
# Per ogni protocollo/modello vengono salvati:
# - predizioni trial-level con soggetto, sessione e probabilità;
# - metriche aggregate e metriche per soggetto/fold;
# - intervalli bootstrap subject-level al 95%;
# - validation score e iperparametri selezionati;
# - classification report e confusion matrix;
# - figure PNG e PDF report-ready;
# - configurazione, provenance, hash e manifest.
#
# FIGURE
# ------
# 1. confusion matrix assoluta e normalizzata;
# 2. curve ROC one-vs-rest per classe;
# 3. accuracy e macro-F1 per soggetto;
# 4. reliability diagram e distribuzione della confidenza;
# 5. precision, recall e F1 per classe;
# 6. heatmap dei validation score usati per model selection;
# 7. confronto dei modelli, se ne viene eseguito più di uno.
#
# ESECUZIONE CONSIGLIATA INIZIALE
# -------------------------------
# python 5-baseline_simple.py \
#   --protocol cross-session \
#   --models logistic_regression \
#   --strict
#
# Successivamente:
# python 5-baseline_simple.py \
#   --protocol loso \
#   --models logistic_regression \
#   --strict
#
# XGBoost è opzionale e, quando disponibile, viene configurato con CUDA.
# Lo script rifiuta --device cuda se PyTorch non vede realmente una GPU.
# ======================================================================

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import matplotlib

# Backend headless per il cluster.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, label_binarize

try:
    import torch
    from torch import nn

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    nn = None
    TORCH_AVAILABLE = False

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


# ----------------------------------------------------------------------
# PARAMETRI GLOBALI
# ----------------------------------------------------------------------

EXPECTED_SHAPE = (5184, 22, 1001)
EXPECTED_SUBJECTS = list(range(1, 10))
EXPECTED_SESSIONS = ["0train", "1test"]
EXPECTED_CLASSES = [0, 1, 2, 3]
CHANCE_LEVEL = 0.25
SELECTION_METRIC = "macro_f1"

DEFAULT_DATA_PATH = (
    Path("results_new")
    / "preprocessing"
    / "bnci2014_001"
    / "bciciv2a_canonical_epochs_8_30.npz"
)
DEFAULT_LOSO_DIR = (
    Path("results_new")
    / "preprocessing"
    / "bnci2014_001"
    / "loso"
)
DEFAULT_OUTPUT_DIR = Path("results_new") / "mi" / "baseline_simple"

MODEL_CHOICES = ["logistic_regression", "xgboost"]
PROTOCOL_CHOICES = ["cross-session", "loso", "both"]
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


# ----------------------------------------------------------------------
# ARGOMENTI DA LINEA DI COMANDO
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Legge e valida la configurazione sperimentale."""

    parser = argparse.ArgumentParser(
        description=(
            "Baseline MI flattenate con cross-session leakage-safe e "
            "nested Leave-One-Subject-Out."
        )
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Artefatto canonico del codice 4 (default: {DEFAULT_DATA_PATH}).",
    )
    parser.add_argument(
        "--loso-dir",
        type=Path,
        default=DEFAULT_LOSO_DIR,
        help=f"Output degli split del codice 4b (default: {DEFAULT_LOSO_DIR}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory dei nuovi risultati (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--protocol",
        choices=PROTOCOL_CHOICES,
        default="cross-session",
        help="Protocollo da eseguire (default: cross-session).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_CHOICES,
        default=["logistic_regression"],
        help="Modelli da eseguire (default: logistic_regression).",
    )
    parser.add_argument(
        "--c-grid",
        nargs="+",
        type=float,
        default=[0.01, 0.1, 1.0],
        help="Valori di C per Logistic Regression.",
    )
    parser.add_argument(
        "--cross-session-cv-splits",
        type=int,
        default=3,
        help="Fold group-aware interni a 0train (default: 3).",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default="cuda",
        help=(
            "Dispositivo di calcolo. Default: cuda; il run si interrompe "
            "se CUDA non è realmente disponibile."
        ),
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=300,
        help="Iterazioni massime di PyTorch LBFGS (default: 300).",
    )
    parser.add_argument(
        "--lbfgs-history-size",
        type=int,
        default=20,
        help="Dimensione della storia LBFGS (default: 20).",
    )
    parser.add_argument(
        "--tolerance-grad",
        type=float,
        default=1e-5,
        help="Tolleranza sul gradiente per LBFGS (default: 1e-5).",
    )
    parser.add_argument(
        "--tolerance-change",
        type=float,
        default=1e-9,
        help="Tolleranza sul cambiamento per LBFGS (default: 1e-9).",
    )
    parser.add_argument(
        "--prediction-batch-size",
        type=int,
        default=1024,
        help="Batch GPU per l'inferenza (default: 1024).",
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="Abilita TF32 su GPU NVIDIA; disabilitato di default.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=8,
        help="Thread CPU per i modelli che li supportano (default: 8).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed principale (default: 42).",
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=5000,
        help="Bootstrap subject-level per CI 95%% (default: 5000).",
    )
    parser.add_argument(
        "--calibration-bins",
        type=int,
        default=10,
        help="Bin del reliability diagram/ECE (default: 10).",
    )
    parser.add_argument(
        "--figure-dpi",
        type=int,
        default=200,
        help="Risoluzione delle figure PNG (default: 200).",
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Salva checkpoint PyTorch o booster XGBoost finali.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Interrompe l'esecuzione se fallisce un controllo metodologico.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sostituisce gli output esistenti dello stesso protocollo/modello.",
    )
    args = parser.parse_args()

    if any(value <= 0 for value in args.c_grid):
        parser.error("Tutti i valori di --c-grid devono essere positivi.")
    if not 2 <= args.cross_session_cv_splits <= 9:
        parser.error("--cross-session-cv-splits deve essere tra 2 e 9.")
    if args.max_epochs <= 0:
        parser.error("--max-epochs deve essere positivo.")
    if args.lbfgs_history_size <= 0:
        parser.error("--lbfgs-history-size deve essere positivo.")
    if args.tolerance_grad <= 0 or args.tolerance_change <= 0:
        parser.error("Le tolleranze LBFGS devono essere positive.")
    if args.prediction_batch_size <= 0:
        parser.error("--prediction-batch-size deve essere positivo.")
    if args.n_jobs == 0:
        parser.error("--n-jobs non può essere zero.")
    if args.bootstrap_iterations <= 0:
        parser.error("--bootstrap-iterations deve essere positivo.")
    if args.calibration_bins < 2:
        parser.error("--calibration-bins deve essere almeno 2.")
    if args.figure_dpi <= 0:
        parser.error("--figure-dpi deve essere positivo.")
    if "xgboost" in args.models and not XGBOOST_AVAILABLE:
        parser.error(
            "xgboost non è installato nell'ambiente corrente. "
            "Rimuovere xgboost da --models o installare il pacchetto."
        )
    if (
        args.device == "cuda"
        and "logistic_regression" in args.models
        and not TORCH_AVAILABLE
    ):
        parser.error(
            "La Logistic Regression GPU richiede PyTorch. "
            "Il pacchetto torch non è disponibile."
        )
    return args


# ----------------------------------------------------------------------
# UTILITÀ GENERALI E PROVENANCE
# ----------------------------------------------------------------------

def print_header(title: str) -> None:
    """Stampa un'intestazione leggibile nei log del cluster."""

    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def sha256_file(path: Path) -> str:
    """Calcola l'hash SHA-256 di un file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(package_name: str) -> str | None:
    """Restituisce la versione installata di un pacchetto."""

    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


def git_provenance(repository_dir: Path) -> dict[str, Any]:
    """Registra commit e stato dirty senza modificare il repository."""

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


def decode_strings(values: np.ndarray) -> list[str]:
    """Decodifica array NumPy di stringhe o byte."""

    decoded: list[str] = []
    for value in np.ravel(values):
        if isinstance(value, bytes):
            decoded.append(value.decode("utf-8"))
        else:
            decoded.append(str(value))
    return decoded


def json_ready(value: Any) -> Any:
    """Converte ricorsivamente tipi NumPy in oggetti JSON serializzabili."""

    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        number = float(value)
        return number if np.isfinite(number) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(data: dict[str, Any], path: Path) -> None:
    """Scrive un JSON indentato e deterministico."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(data), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def preflight_output_directory(path: Path, overwrite: bool) -> None:
    """Previene la sovrascrittura accidentale di un run precedente."""

    if path.exists() and any(path.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output già esistenti in {path}. "
            "Usare --overwrite soltanto per una sostituzione intenzionale."
        )
    if path.exists() and overwrite:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def configure_compute_device(args: argparse.Namespace) -> dict[str, Any]:
    """Configura PyTorch e verifica che CUDA sia realmente disponibile."""

    if args.device == "cuda":
        # Richiesto da PyTorch/cuBLAS per matmul CUDA deterministiche.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if args.device == "cpu" and (not TORCH_AVAILABLE or torch is None):
        return {
            "requested_device": "cpu",
            "active_device": "cpu",
            "cuda_available": False,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_name": None,
            "gpu_total_memory_gib": None,
            "torch_version": None,
            "torch_cuda_version": None,
            "tf32_enabled": False,
            "deterministic_algorithms": False,
            "gpu_compute_probe_passed": None,
            "gpu_scope": None,
            "cpu_scope": "metrics, bootstrap, tables and figures",
        }
    if not TORCH_AVAILABLE or torch is None:
        raise RuntimeError(
            "PyTorch non è disponibile: impossibile inizializzare il backend."
        )
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "--device cuda richiesto, ma torch.cuda.is_available() è False. "
                "Eseguire lo script dentro una allocazione Slurm GPU e usare "
                "una build CUDA di PyTorch."
            )
        # Slurm limita CUDA_VISIBLE_DEVICES: cuda:0 indica la GPU assegnata,
        # non necessariamente la GPU fisica con indice zero sul nodo.
        torch.cuda.set_device(0)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = bool(args.allow_tf32)
        torch.set_float32_matmul_precision(
            "high" if args.allow_tf32 else "highest"
        )
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = bool(args.allow_tf32)
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            probe = torch.eye(4, device="cuda:0", dtype=torch.float32)
            probe_result = probe @ probe
            torch.cuda.synchronize(0)
            probe_passed = bool(
                probe_result.is_cuda
                and torch.allclose(probe_result, probe)
            )
            del probe, probe_result
        except RuntimeError as error:
            raise RuntimeError(
                "CUDA è visibile, ma il probe di calcolo PyTorch è fallito."
            ) from error
        if not probe_passed:
            raise RuntimeError("Il probe di calcolo CUDA non è valido.")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        properties = torch.cuda.get_device_properties(0)
        return {
            "requested_device": "cuda",
            "active_device": "cuda:0",
            "cuda_available": True,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_total_memory_gib": float(
                properties.total_memory / (1024 ** 3)
            ),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "tf32_enabled": bool(args.allow_tf32),
            "deterministic_algorithms": True,
            "cublas_workspace_config": os.environ.get(
                "CUBLAS_WORKSPACE_CONFIG"
            ),
            "gpu_compute_probe_passed": True,
            "gpu_scope": (
                "fold-wise scaling, model optimization and inference"
            ),
            "cpu_scope": "metrics, bootstrap, tables and figures",
        }
    torch.use_deterministic_algorithms(True)
    return {
        "requested_device": "cpu",
        "active_device": "cpu",
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": None,
        "gpu_total_memory_gib": None,
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "tf32_enabled": False,
        "deterministic_algorithms": True,
        "gpu_compute_probe_passed": None,
        "gpu_scope": None,
        "cpu_scope": "metrics, bootstrap, tables and figures",
    }


# ----------------------------------------------------------------------
# CARICAMENTO E VALIDAZIONE DELL'ARTEFATTO CANONICO
# ----------------------------------------------------------------------

def load_canonical_dataset(path: Path) -> dict[str, Any]:
    """Carica il singolo artefatto non standardizzato prodotto dal codice 4."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Artefatto canonico non trovato: {path}. "
            "Eseguire prima 4-split_and_preprocess.py."
        )

    required = [
        "X",
        "y",
        "subject_ids",
        "session_ids",
        "run_ids",
        "source_row_index",
        "cross_session_train_indices",
        "cross_session_test_indices",
        "class_names",
        "command_names",
        "channel_names",
        "sfreq_hz",
        "is_standardized",
    ]
    with np.load(path, allow_pickle=False) as loaded:
        missing = [key for key in required if key not in loaded.files]
        if missing:
            raise KeyError(
                f"Chiavi mancanti nell'artefatto canonico: {missing}."
            )
        return {
            "X": np.asarray(loaded["X"], dtype=np.float32),
            "y": np.asarray(loaded["y"], dtype=np.int64).ravel(),
            "subject_ids": np.asarray(
                loaded["subject_ids"], dtype=np.int64
            ).ravel(),
            "session_ids": np.asarray(loaded["session_ids"]).astype(str).ravel(),
            "run_ids": np.asarray(loaded["run_ids"]).astype(str).ravel(),
            "source_row_index": np.asarray(
                loaded["source_row_index"], dtype=np.int64
            ).ravel(),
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
            "is_standardized": bool(
                np.ravel(loaded["is_standardized"])[0]
            ),
        }


def validate_canonical_dataset(
    data: dict[str, Any],
    strict: bool,
) -> pd.DataFrame:
    """Verifica forma, metadata e protocollo cross-session canonico."""

    X = data["X"]
    y = data["y"]
    subjects = data["subject_ids"]
    sessions = data["session_ids"]
    train_indices = data["cross_session_train_indices"]
    test_indices = data["cross_session_test_indices"]
    checks: list[dict[str, Any]] = []

    def add(name: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append({
            "check": name,
            "expected": json.dumps(json_ready(expected), sort_keys=True),
            "observed": json.dumps(json_ready(observed), sort_keys=True),
            "passed": bool(passed),
        })

    add("shape", EXPECTED_SHAPE, X.shape, tuple(X.shape) == EXPECTED_SHAPE)
    add("dtype", "float32", str(X.dtype), X.dtype == np.float32)
    finite = bool(np.isfinite(X).all())
    add("finite", True, finite, finite)
    metadata_lengths = [len(y), len(subjects), len(sessions)]
    add(
        "metadata_lengths",
        [len(X)] * 3,
        metadata_lengths,
        all(length == len(X) for length in metadata_lengths),
    )
    found_subjects = sorted(int(value) for value in np.unique(subjects))
    add(
        "subjects",
        EXPECTED_SUBJECTS,
        found_subjects,
        found_subjects == EXPECTED_SUBJECTS,
    )
    found_sessions = sorted(np.unique(sessions).tolist())
    add(
        "sessions",
        EXPECTED_SESSIONS,
        found_sessions,
        found_sessions == EXPECTED_SESSIONS,
    )
    found_classes = sorted(int(value) for value in np.unique(y))
    add(
        "classes",
        EXPECTED_CLASSES,
        found_classes,
        found_classes == EXPECTED_CLASSES,
    )
    add(
        "input_not_standardized",
        False,
        data["is_standardized"],
        not data["is_standardized"],
    )
    add(
        "cross_session_sizes",
        [2592, 2592],
        [len(train_indices), len(test_indices)],
        len(train_indices) == 2592 and len(test_indices) == 2592,
    )
    overlap = np.intersect1d(train_indices, test_indices)
    add("cross_session_no_index_overlap", 0, len(overlap), len(overlap) == 0)
    partition = np.sort(np.concatenate([train_indices, test_indices]))
    complete_partition = bool(
        np.array_equal(partition, np.arange(len(X)))
    )
    add(
        "cross_session_complete_partition",
        True,
        complete_partition,
        complete_partition,
    )
    train_sessions = sorted(np.unique(sessions[train_indices]).tolist())
    test_sessions = sorted(np.unique(sessions[test_indices]).tolist())
    add(
        "cross_session_assignments",
        [["0train"], ["1test"]],
        [train_sessions, test_sessions],
        train_sessions == ["0train"] and test_sessions == ["1test"],
    )
    train_subjects = sorted(np.unique(subjects[train_indices]).tolist())
    test_subjects = sorted(np.unique(subjects[test_indices]).tolist())
    add(
        "cross_session_same_subjects_documented",
        EXPECTED_SUBJECTS,
        sorted(set(train_subjects).intersection(test_subjects)),
        train_subjects == EXPECTED_SUBJECTS
        and test_subjects == EXPECTED_SUBJECTS,
    )

    checks_df = pd.DataFrame(checks)
    failed = checks_df.loc[~checks_df["passed"]]
    if strict and not failed.empty:
        raise ValueError(
            "Validazione input fallita:\n"
            + failed[["check", "expected", "observed"]].to_string(index=False)
        )
    return checks_df


# ----------------------------------------------------------------------
# COSTRUZIONE DELLE UNITÀ DI VALUTAZIONE
# ----------------------------------------------------------------------

def cross_session_evaluation_units(
    data: dict[str, Any],
    n_splits: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Crea l'unica outer unit cross-session e CV interna group-aware."""

    y = data["y"]
    subjects = data["subject_ids"]
    outer_train = data["cross_session_train_indices"]
    outer_test = data["cross_session_test_indices"]
    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    inner_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for train_local, validation_local in splitter.split(
        np.zeros(len(outer_train)),
        y[outer_train],
        groups=subjects[outer_train],
    ):
        inner_splits.append((
            outer_train[train_local].astype(np.int64),
            outer_train[validation_local].astype(np.int64),
        ))
    return [{
        "unit_id": "cross_session",
        "outer_fold": 1,
        "held_out_subject": None,
        "train_indices": outer_train,
        "test_indices": outer_test,
        "inner_splits": inner_splits,
    }]


def validate_loso_unit(
    unit: dict[str, Any],
    data: dict[str, Any],
    strict: bool,
) -> None:
    """Controlla disgiunzione outer e nesting degli inner split LOSO."""

    subjects = data["subject_ids"]
    train_indices = unit["train_indices"]
    test_indices = unit["test_indices"]
    held_out_subject = int(unit["held_out_subject"])
    checks = {
        "outer_no_index_overlap": (
            len(np.intersect1d(train_indices, test_indices)) == 0
        ),
        "outer_no_subject_overlap": (
            len(set(subjects[train_indices]).intersection(subjects[test_indices]))
            == 0
        ),
        "held_subject_matches_test": np.array_equal(
            np.unique(subjects[test_indices]),
            np.asarray([held_out_subject]),
        ),
        "eight_inner_folds": len(unit["inner_splits"]) == 8,
    }
    outer_train_set = set(train_indices.tolist())
    outer_test_set = set(test_indices.tolist())
    for inner_train, inner_validation in unit["inner_splits"]:
        checks["inner_disjoint"] = checks.get("inner_disjoint", True) and (
            len(np.intersect1d(inner_train, inner_validation)) == 0
        )
        checks["inner_nested_in_outer_train"] = checks.get(
            "inner_nested_in_outer_train", True
        ) and set(inner_train.tolist()).issubset(outer_train_set) and set(
            inner_validation.tolist()
        ).issubset(outer_train_set)
        checks["outer_test_absent_from_inner"] = checks.get(
            "outer_test_absent_from_inner", True
        ) and not set(inner_train.tolist()).intersection(
            outer_test_set
        ) and not set(inner_validation.tolist()).intersection(outer_test_set)
        checks["inner_subject_disjoint"] = checks.get(
            "inner_subject_disjoint", True
        ) and not set(subjects[inner_train]).intersection(
            subjects[inner_validation]
        )
    failed = [name for name, passed in checks.items() if not passed]
    if strict and failed:
        raise ValueError(
            f"Fold LOSO {unit['outer_fold']} non valida: {failed}"
        )


def loso_evaluation_units(
    data: dict[str, Any],
    loso_dir: Path,
    strict: bool,
) -> list[dict[str, Any]]:
    """Carica i nove outer fold e i 72 inner fold prodotti dal codice 4b."""

    summary_path = loso_dir / "outer_folds.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Summary LOSO non trovata: {summary_path}. Eseguire prima il 4b."
        )
    outer_df = pd.read_csv(summary_path)
    units: list[dict[str, Any]] = []
    for row in outer_df.sort_values("outer_fold").itertuples(index=False):
        outer_fold = int(row.outer_fold)
        held_out_subject = int(row.held_out_subject)
        fold_dir = loso_dir / (
            f"fold_{outer_fold:02d}_subject_{held_out_subject}"
        )
        with np.load(
            fold_dir / "outer_split_indices.npz",
            allow_pickle=False,
        ) as outer_file:
            train_indices = np.asarray(
                outer_file["train_indices"], dtype=np.int64
            )
            test_indices = np.asarray(
                outer_file["test_indices"], dtype=np.int64
            )
        with np.load(
            fold_dir / "inner_split_indices.npz",
            allow_pickle=False,
        ) as inner_file:
            inner_train = np.asarray(
                inner_file["inner_train_indices"], dtype=np.int64
            )
            inner_validation = np.asarray(
                inner_file["inner_validation_indices"], dtype=np.int64
            )
        inner_splits = [
            (inner_train[index], inner_validation[index])
            for index in range(len(inner_train))
        ]
        unit = {
            "unit_id": f"subject_{held_out_subject}",
            "outer_fold": outer_fold,
            "held_out_subject": held_out_subject,
            "train_indices": train_indices,
            "test_indices": test_indices,
            "inner_splits": inner_splits,
        }
        validate_loso_unit(unit, data, strict)
        units.append(unit)

    if strict:
        if len(units) != 9:
            raise ValueError(f"Attese 9 outer fold LOSO, trovate {len(units)}.")
        held_subjects = sorted(int(unit["held_out_subject"]) for unit in units)
        if held_subjects != EXPECTED_SUBJECTS:
            raise ValueError(
                f"Soggetti outer-test inattesi: {held_subjects}."
            )
    return units


# ----------------------------------------------------------------------
# MODELLI E SPAZIO DEGLI IPERPARAMETRI
# ----------------------------------------------------------------------

def candidate_configurations(
    model_key: str,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Restituisce un piccolo spazio di ricerca dichiarato e tracciabile."""

    if model_key == "logistic_regression":
        return [
            {
                "C": float(c_value),
                "optimizer": (
                    "torch_lbfgs" if args.device == "cuda"
                    else "sklearn_lbfgs_cpu_debug"
                ),
                "max_epochs": int(args.max_epochs),
                "lbfgs_history_size": int(args.lbfgs_history_size),
                "tolerance_grad": float(args.tolerance_grad),
                "tolerance_change": float(args.tolerance_change),
            }
            for c_value in sorted(set(args.c_grid))
        ]
    if model_key == "xgboost":
        return [
            {
                "n_estimators": 200,
                "max_depth": 2,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.5,
                "reg_lambda": 5.0,
                "reg_alpha": 0.0,
            },
            {
                "n_estimators": 300,
                "max_depth": 3,
                "learning_rate": 0.03,
                "subsample": 0.8,
                "colsample_bytree": 0.5,
                "reg_lambda": 5.0,
                "reg_alpha": 0.0,
            },
            {
                "n_estimators": 300,
                "max_depth": 4,
                "learning_rate": 0.03,
                "subsample": 0.8,
                "colsample_bytree": 0.7,
                "reg_lambda": 10.0,
                "reg_alpha": 0.0,
            },
        ]
    raise ValueError(f"Modello non supportato: {model_key}")


class SklearnCPULogisticRegression:
    """Fallback CPU esplicito per smoke test e debugging locale.

    Questa classe viene usata esclusivamente con ``--device cpu``. Non viene
    mai selezionata automaticamente quando l'utente richiede CUDA.
    """

    def __init__(
        self,
        parameters: dict[str, Any],
        seed: int,
    ) -> None:
        self.parameters = dict(parameters)
        self.seed = int(seed)
        self.scaler_ = StandardScaler()
        self.classifier_ = LogisticRegression(
            C=float(self.parameters["C"]),
            solver="lbfgs",
            max_iter=int(self.parameters["max_epochs"]),
            random_state=self.seed,
        )
        self.optimizer_iterations_: int | None = None
        self.optimizer_converged_: bool | None = None
        self.active_device_ = "cpu"
        self.device_name_ = platform.processor() or "CPU"
        self.gpu_verified_ = False
        self.peak_gpu_memory_mib_ = 0.0

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "SklearnCPULogisticRegression":
        """Fitta scaler e classificatore sui soli dati di training."""

        transformed = self.scaler_.fit_transform(
            np.ascontiguousarray(X, dtype=np.float32)
        )
        self.classifier_.fit(transformed, y)
        self.optimizer_iterations_ = int(
            np.max(np.asarray(self.classifier_.n_iter_))
        )
        self.optimizer_converged_ = bool(
            self.optimizer_iterations_ < int(self.parameters["max_epochs"])
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Calcola probabilità con lo scaler appreso nel fit corrente."""

        return self.classifier_.predict_proba(self.scaler_.transform(X))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Calcola le classi predette sul percorso CPU esplicito."""

        return self.classifier_.predict(self.scaler_.transform(X))

    def save_checkpoint(self, path: Path) -> None:
        """Salva il fallback CPU con il modulo standard pickle."""

        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as handle:
            pickle.dump({
                "backend": "sklearn_cpu_logistic_regression",
                "parameters": self.parameters,
                "scaler": self.scaler_,
                "classifier": self.classifier_,
            }, handle, protocol=pickle.HIGHEST_PROTOCOL)


class TorchMultinomialLogisticRegression:
    """Regressione logistica multinomiale con scaling e training PyTorch.

    Lo scaler viene appreso esclusivamente dai campioni passati a ``fit``.
    Sulla GPU, media, deviazione standard, trasformazione, loss, gradiente e
    aggiornamenti LBFGS rimangono tutti in CUDA. Il termine L2 non include il
    bias e usa C come inverso della regolarizzazione.
    """

    def __init__(
        self,
        parameters: dict[str, Any],
        n_classes: int,
        seed: int,
        device: str,
        prediction_batch_size: int,
    ) -> None:
        self.parameters = dict(parameters)
        self.n_classes = int(n_classes)
        self.seed = int(seed)
        self.device_requested = str(device)
        self.prediction_batch_size = int(prediction_batch_size)
        self.model_: Any = None
        self.mean_: Any = None
        self.scale_: Any = None
        self.classes_ = np.arange(self.n_classes, dtype=np.int64)
        self.optimizer_iterations_: int | None = None
        self.optimizer_converged_: bool | None = None
        self.function_evaluations_: int | None = None
        self.final_objective_: float | None = None
        self.active_device_: str | None = None
        self.device_name_: str | None = None
        self.gpu_verified_: bool = False
        self.peak_gpu_memory_mib_: float = 0.0

    def _device(self) -> Any:
        if not TORCH_AVAILABLE or torch is None:
            raise RuntimeError("PyTorch non è disponibile.")
        if self.device_requested == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "CUDA richiesta durante il fit, ma non disponibile."
                )
            return torch.device("cuda:0")
        return torch.device("cpu")

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> "TorchMultinomialLogisticRegression":
        """Apprende scaler e modello solo sui dati di questa fold."""

        if nn is None or torch is None:
            raise RuntimeError("La Logistic Regression richiede PyTorch.")
        device = self._device()
        torch.manual_seed(self.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(self.seed)
            torch.cuda.reset_peak_memory_stats(device)

        X_array = np.ascontiguousarray(X, dtype=np.float32)
        y_array = np.ascontiguousarray(y, dtype=np.int64)
        if X_array.ndim != 2 or len(X_array) != len(y_array):
            raise ValueError("Shape X/y non valida per il classificatore.")
        if sorted(np.unique(y_array).tolist()) != self.classes_.tolist():
            raise ValueError(
                "Ogni training fold deve contenere tutte le classi."
            )

        X_tensor = torch.as_tensor(
            X_array, dtype=torch.float32, device=device
        )
        y_tensor = torch.as_tensor(
            y_array, dtype=torch.long, device=device
        )
        self.mean_ = X_tensor.mean(dim=0, keepdim=True)
        self.scale_ = X_tensor.std(
            dim=0, unbiased=False, keepdim=True
        ).clamp_min_(1e-8)
        X_tensor.sub_(self.mean_).div_(self.scale_)

        self.model_ = nn.Linear(
            X_tensor.shape[1],
            self.n_classes,
            bias=True,
            device=device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            self.model_.weight.zero_()
            self.model_.bias.zero_()

        max_epochs = int(self.parameters["max_epochs"])
        optimizer = torch.optim.LBFGS(
            self.model_.parameters(),
            lr=1.0,
            max_iter=max_epochs,
            max_eval=max_epochs * 5,
            history_size=int(self.parameters["lbfgs_history_size"]),
            tolerance_grad=float(self.parameters["tolerance_grad"]),
            tolerance_change=float(self.parameters["tolerance_change"]),
            line_search_fn="strong_wolfe",
        )
        # sklearn minimizza mean(loss) + ||W||^2 / (2 * C * n).
        l2_strength = 1.0 / (
            float(self.parameters["C"]) * float(len(X_tensor))
        )

        def closure() -> Any:
            optimizer.zero_grad(set_to_none=True)
            logits = self.model_(X_tensor)
            objective = nn.functional.cross_entropy(logits, y_tensor)
            objective = objective + 0.5 * l2_strength * torch.sum(
                self.model_.weight.square()
            )
            objective.backward()
            return objective

        optimizer.step(closure)
        with torch.no_grad():
            final_logits = self.model_(X_tensor)
            final_objective = nn.functional.cross_entropy(
                final_logits, y_tensor
            ) + 0.5 * l2_strength * torch.sum(
                self.model_.weight.square()
            )
            self.final_objective_ = float(final_objective.detach().cpu())

        parameter_state = optimizer.state[
            next(iter(self.model_.parameters()))
        ]
        self.optimizer_iterations_ = int(parameter_state.get("n_iter", 0))
        self.function_evaluations_ = int(
            parameter_state.get("func_evals", 0)
        )
        self.optimizer_converged_ = bool(
            self.optimizer_iterations_ < max_epochs
        )
        self.active_device_ = str(device)
        self.gpu_verified_ = bool(
            device.type == "cuda"
            and self.model_.weight.is_cuda
            and self.mean_.is_cuda
            and self.scale_.is_cuda
        )
        self.device_name_ = (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else platform.processor() or "CPU"
        )
        self.peak_gpu_memory_mib_ = (
            float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
            if device.type == "cuda"
            else 0.0
        )

        del X_tensor, y_tensor, final_logits, final_objective, optimizer
        if device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Calcola le probabilità in batch sullo stesso device del modello."""

        if self.model_ is None or torch is None:
            raise RuntimeError("Il classificatore deve essere prima fittato.")
        device = self.model_.weight.device
        X_array = np.ascontiguousarray(X, dtype=np.float32)
        probabilities: list[np.ndarray] = []
        self.model_.eval()
        with torch.inference_mode():
            for start in range(0, len(X_array), self.prediction_batch_size):
                stop = min(start + self.prediction_batch_size, len(X_array))
                batch = torch.as_tensor(
                    X_array[start:stop], dtype=torch.float32, device=device
                )
                batch = (batch - self.mean_) / self.scale_
                probability = torch.softmax(self.model_(batch), dim=1)
                probabilities.append(probability.cpu().numpy())
                del batch, probability
        return np.concatenate(probabilities, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Restituisce l'indice della classe con probabilità massima."""

        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def save_checkpoint(self, path: Path) -> None:
        """Salva pesi, scaler e configurazione in un checkpoint portabile."""

        if self.model_ is None or torch is None:
            raise RuntimeError("Nessun modello fittato da salvare.")
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "backend": "pytorch_multinomial_logistic_regression",
            "parameters": self.parameters,
            "n_classes": self.n_classes,
            "classes": self.classes_,
            "state_dict": {
                key: value.detach().cpu()
                for key, value in self.model_.state_dict().items()
            },
            "feature_mean": self.mean_.detach().cpu(),
            "feature_scale": self.scale_.detach().cpu(),
            "optimizer_iterations": self.optimizer_iterations_,
            "optimizer_converged": self.optimizer_converged_,
        }, path)


class GPUXGBoostClassifier:
    """Wrapper che forza e verifica il backend CUDA di XGBoost."""

    def __init__(
        self,
        parameters: dict[str, Any],
        n_classes: int,
        seed: int,
        n_jobs: int,
        device: str,
    ) -> None:
        self.parameters = dict(parameters)
        self.n_classes = int(n_classes)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.device_requested = str(device)
        self.classifier_: Any = None
        self.optimizer_iterations_: int | None = None
        self.optimizer_converged_: bool | None = True
        self.active_device_: str | None = None
        self.device_name_: str | None = None
        self.gpu_verified_: bool = False
        self.peak_gpu_memory_mib_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GPUXGBoostClassifier":
        """Addestra alberi histogram sul dispositivo richiesto."""

        if not XGBOOST_AVAILABLE or XGBClassifier is None:
            raise RuntimeError("XGBoost richiesto ma non disponibile.")
        major_version = int((package_version("xgboost") or "0").split(".")[0])
        device_parameters: dict[str, Any]
        if self.device_requested == "cuda":
            if major_version >= 2:
                device_parameters = {"tree_method": "hist", "device": "cuda"}
            else:
                device_parameters = {
                    "tree_method": "gpu_hist",
                    "predictor": "gpu_predictor",
                }
        else:
            device_parameters = {"tree_method": "hist"}

        self.classifier_ = XGBClassifier(
            **self.parameters,
            **device_parameters,
            objective="multi:softprob",
            num_class=self.n_classes,
            eval_metric="mlogloss",
            random_state=self.seed,
            n_jobs=self.n_jobs,
            verbosity=0,
        )
        self.classifier_.fit(
            np.ascontiguousarray(X, dtype=np.float32),
            np.ascontiguousarray(y, dtype=np.int64),
        )
        booster_config = self.classifier_.get_booster().save_config().lower()
        self.gpu_verified_ = bool(
            self.device_requested == "cuda"
            and (
                "cuda" in booster_config
                or "gpu_hist" in booster_config
            )
        )
        if self.device_requested == "cuda" and not self.gpu_verified_:
            raise RuntimeError(
                "XGBoost non conferma l'uso del backend CUDA nel booster."
            )
        self.active_device_ = (
            "cuda" if self.device_requested == "cuda" else "cpu"
        )
        self.device_name_ = (
            torch.cuda.get_device_name(0)
            if self.device_requested == "cuda"
            and torch is not None
            and torch.cuda.is_available()
            else "CPU"
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Restituisce le probabilità multiclass del booster."""

        return np.asarray(
            self.classifier_.predict_proba(
                np.ascontiguousarray(X, dtype=np.float32)
            )
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Restituisce le classi predette dal booster."""

        return np.asarray(
            self.classifier_.predict(
                np.ascontiguousarray(X, dtype=np.float32)
            ),
            dtype=np.int64,
        )

    def save_checkpoint(self, path: Path) -> None:
        """Salva il booster XGBoost in formato JSON."""

        path.parent.mkdir(parents=True, exist_ok=True)
        self.classifier_.save_model(str(path))


def build_estimator(
    model_key: str,
    parameters: dict[str, Any],
    n_classes: int,
    args: argparse.Namespace,
) -> Any:
    """Costruisce un estimatore sul device richiesto."""

    if model_key == "logistic_regression":
        if args.device == "cpu":
            return SklearnCPULogisticRegression(
                parameters=parameters,
                seed=args.seed,
            )
        return TorchMultinomialLogisticRegression(
            parameters=parameters,
            n_classes=n_classes,
            seed=args.seed,
            device=args.device,
            prediction_batch_size=args.prediction_batch_size,
        )
    if model_key == "xgboost":
        return GPUXGBoostClassifier(
            parameters=parameters,
            n_classes=n_classes,
            seed=args.seed,
            n_jobs=args.n_jobs,
            device=args.device,
        )
    raise ValueError(f"Modello non supportato: {model_key}")


# ----------------------------------------------------------------------
# METRICHE, CALIBRAZIONE E BOOTSTRAP
# ----------------------------------------------------------------------

def expected_calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probability: np.ndarray,
    n_bins: int,
) -> tuple[float, pd.DataFrame]:
    """Calcola top-label ECE e dati del reliability diagram multiclass."""

    confidence = np.max(y_probability, axis=1)
    correctness = (y_pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    ece = 0.0
    for bin_index in range(n_bins):
        lower = edges[bin_index]
        upper = edges[bin_index + 1]
        if bin_index == n_bins - 1:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        count = int(mask.sum())
        if count:
            mean_confidence = float(confidence[mask].mean())
            empirical_accuracy = float(correctness[mask].mean())
            ece += (count / len(y_true)) * abs(
                empirical_accuracy - mean_confidence
            )
        else:
            mean_confidence = np.nan
            empirical_accuracy = np.nan
        rows.append({
            "bin": bin_index + 1,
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
    y_probability: np.ndarray,
    n_classes: int,
    calibration_bins: int,
) -> tuple[dict[str, float | int], pd.DataFrame]:
    """Calcola metriche multiclass e calibration summary."""

    one_hot = label_binarize(y_true, classes=np.arange(n_classes))
    ece, calibration_df = expected_calibration_error(
        y_true,
        y_pred,
        y_probability,
        calibration_bins,
    )
    try:
        macro_auc = float(roc_auc_score(
            y_true,
            y_probability,
            labels=np.arange(n_classes),
            average="macro",
            multi_class="ovr",
        ))
    except ValueError:
        macro_auc = float("nan")
    metrics: dict[str, float | int] = {
        "n_trials": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_ovr_roc_auc": macro_auc,
        "log_loss": float(
            log_loss(y_true, y_probability, labels=np.arange(n_classes))
        ),
        "multiclass_brier": float(
            np.mean(np.sum((y_probability - one_hot) ** 2, axis=1))
        ),
        "ece": ece,
    }
    return metrics, calibration_df


def bootstrap_unit_summary(
    unit_metrics: pd.DataFrame,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    """Calcola CI 95% ricampionando soggetti, non singoli trial."""

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    n_units = len(unit_metrics)
    for metric in METRIC_COLUMNS:
        values = unit_metrics[metric].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        bootstrap_means = np.empty(iterations, dtype=float)
        for iteration in range(iterations):
            sample = rng.choice(values, size=len(values), replace=True)
            bootstrap_means[iteration] = sample.mean()
        rows.append({
            "metric": metric,
            "n_units": int(n_units),
            "mean": float(values.mean()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "median": float(np.median(values)),
            "minimum": float(values.min()),
            "maximum": float(values.max()),
            "ci95_low": float(np.percentile(bootstrap_means, 2.5)),
            "ci95_high": float(np.percentile(bootstrap_means, 97.5)),
            "bootstrap_unit": "subject",
            "bootstrap_iterations": int(iterations),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# VALIDATION E MODEL SELECTION
# ----------------------------------------------------------------------

def select_hyperparameters(
    X_flat: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    unit: dict[str, Any],
    model_key: str,
    candidates: list[dict[str, Any]],
    n_classes: int,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Seleziona gli iperparametri soltanto sulle inner fold."""

    records: list[dict[str, Any]] = []
    for candidate_index, candidate in enumerate(candidates, start=1):
        candidate_id = f"candidate_{candidate_index:02d}"
        for inner_fold, (inner_train, inner_validation) in enumerate(
            unit["inner_splits"],
            start=1,
        ):
            if set(subjects[inner_train]).intersection(
                subjects[inner_validation]
            ):
                raise RuntimeError(
                    "Subject overlap nella validation interna."
                )
            estimator = build_estimator(
                model_key,
                candidate,
                n_classes,
                args,
            )
            started = time.time()
            estimator.fit(X_flat[inner_train], y[inner_train])
            fit_seconds = time.time() - started
            optimizer_iterations = estimator.optimizer_iterations_
            optimizer_converged = estimator.optimizer_converged_
            if args.device == "cuda" and not estimator.gpu_verified_:
                raise RuntimeError(
                    f"Il fit {model_key} non risulta eseguito su CUDA."
                )
            y_pred = estimator.predict(
                X_flat[inner_validation]
            ).astype(int)
            y_probability = estimator.predict_proba(
                X_flat[inner_validation]
            )
            metrics, _ = compute_metrics(
                y[inner_validation],
                y_pred,
                y_probability,
                n_classes,
                args.calibration_bins,
            )
            records.append({
                "unit_id": unit["unit_id"],
                "outer_fold": unit["outer_fold"],
                "held_out_subject": unit["held_out_subject"],
                "candidate_id": candidate_id,
                "candidate_order": candidate_index,
                "candidate_parameters": json.dumps(
                    json_ready(candidate), sort_keys=True
                ),
                "inner_fold": inner_fold,
                "inner_train_subjects": ",".join(
                    str(value)
                    for value in sorted(np.unique(subjects[inner_train]))
                ),
                "inner_validation_subjects": ",".join(
                    str(value)
                    for value in sorted(np.unique(subjects[inner_validation]))
                ),
                "fit_seconds": fit_seconds,
                "optimizer_iterations": optimizer_iterations,
                "optimizer_converged": optimizer_converged,
                "compute_device": estimator.active_device_,
                "device_name": estimator.device_name_,
                "gpu_verified": estimator.gpu_verified_,
                "peak_gpu_memory_mib": estimator.peak_gpu_memory_mib_,
                **metrics,
            })
            if args.strict and optimizer_converged is False:
                raise RuntimeError(
                    f"Logistic Regression non convergente: {candidate_id}, "
                    f"inner fold {inner_fold}. Aumentare --max-epochs."
                )
            del estimator, y_pred, y_probability
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()

    validation_df = pd.DataFrame(records)
    summary = (
        validation_df
        .groupby(
            [
                "candidate_id",
                "candidate_order",
                "candidate_parameters",
            ],
            as_index=False,
        )[SELECTION_METRIC]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values(
            ["mean", "std", "candidate_order"],
            ascending=[False, True, True],
        )
    )
    best = summary.iloc[0]
    selected_id = str(best["candidate_id"])
    selected_index = int(best["candidate_order"]) - 1
    selection = {
        "unit_id": unit["unit_id"],
        "outer_fold": unit["outer_fold"],
        "held_out_subject": unit["held_out_subject"],
        "selection_metric": SELECTION_METRIC,
        "selected_candidate_id": selected_id,
        "selected_parameters": json.dumps(
            json_ready(candidates[selected_index]), sort_keys=True
        ),
        "validation_mean": float(best["mean"]),
        "validation_std": float(best["std"]),
        "n_inner_folds": int(len(unit["inner_splits"])),
    }
    validation_df["selected_for_outer_refit"] = (
        validation_df["candidate_id"] == selected_id
    )
    return candidates[selected_index], validation_df, selection


# ----------------------------------------------------------------------
# PREDIZIONI E VALUTAZIONE DI UNA OUTER UNIT
# ----------------------------------------------------------------------

def predictions_dataframe(
    data: dict[str, Any],
    indices: np.ndarray,
    y_pred: np.ndarray,
    y_probability: np.ndarray,
    protocol: str,
    model_key: str,
    unit: dict[str, Any],
) -> pd.DataFrame:
    """Crea una tabella trial-level tracciabile fino all'artefatto canonico."""

    y_true = data["y"][indices]
    class_names = data["class_names"]
    command_names = data["command_names"]
    frame = pd.DataFrame({
        "protocol": protocol,
        "model": model_key,
        "unit_id": unit["unit_id"],
        "outer_fold": unit["outer_fold"],
        "held_out_subject": unit["held_out_subject"],
        "canonical_trial_index": indices,
        "source_row_index": data["source_row_index"][indices],
        "subject": data["subject_ids"][indices],
        "session": data["session_ids"][indices],
        "run": data["run_ids"][indices],
        "y_true": y_true,
        "y_pred": y_pred,
        "true_label": [class_names[int(value)] for value in y_true],
        "predicted_label": [class_names[int(value)] for value in y_pred],
        "true_command": [command_names[int(value)] for value in y_true],
        "predicted_command": [command_names[int(value)] for value in y_pred],
        "confidence": np.max(y_probability, axis=1),
        "correct": y_true == y_pred,
    })
    for class_index, class_name in enumerate(class_names):
        frame[f"prob_{class_name}"] = y_probability[:, class_index]
    return frame


def run_outer_unit(
    X_flat: np.ndarray,
    data: dict[str, Any],
    unit: dict[str, Any],
    protocol: str,
    model_key: str,
    candidates: list[dict[str, Any]],
    args: argparse.Namespace,
    model_directory: Path,
) -> tuple[pd.DataFrame, dict[str, Any], pd.DataFrame, dict[str, Any]]:
    """Esegue tuning interno, refit outer e test held-out di una unità."""

    y = data["y"]
    n_classes = len(data["class_names"])
    selected_parameters, validation_df, selection = select_hyperparameters(
        X_flat,
        y,
        data["subject_ids"],
        unit,
        model_key,
        candidates,
        n_classes,
        args,
    )
    final_estimator = build_estimator(
        model_key,
        selected_parameters,
        n_classes,
        args,
    )
    started = time.time()
    final_estimator.fit(
        X_flat[unit["train_indices"]],
        y[unit["train_indices"]],
    )
    fit_seconds = time.time() - started
    final_iterations = final_estimator.optimizer_iterations_
    final_converged = final_estimator.optimizer_converged_
    if args.device == "cuda" and not final_estimator.gpu_verified_:
        raise RuntimeError(
            f"Il refit finale {model_key} non risulta eseguito su CUDA."
        )
    if args.strict and final_converged is False:
        raise RuntimeError(
            "Logistic Regression finale non convergente per "
            f"{unit['unit_id']}. Aumentare --max-epochs."
        )
    test_indices = unit["test_indices"]
    y_pred = final_estimator.predict(X_flat[test_indices]).astype(int)
    y_probability = final_estimator.predict_proba(X_flat[test_indices])
    metrics, _ = compute_metrics(
        y[test_indices],
        y_pred,
        y_probability,
        n_classes,
        args.calibration_bins,
    )
    metrics.update({
        "protocol": protocol,
        "model": model_key,
        "unit_id": unit["unit_id"],
        "outer_fold": unit["outer_fold"],
        "held_out_subject": unit["held_out_subject"],
        "n_train": int(len(unit["train_indices"])),
        "n_test": int(len(test_indices)),
        "fit_seconds": float(fit_seconds),
        "optimizer_iterations": final_iterations,
        "optimizer_converged": final_converged,
        "compute_device": final_estimator.active_device_,
        "device_name": final_estimator.device_name_,
        "gpu_verified": final_estimator.gpu_verified_,
        "peak_gpu_memory_mib": final_estimator.peak_gpu_memory_mib_,
        "selected_candidate_id": selection["selected_candidate_id"],
    })
    prediction_df = predictions_dataframe(
        data,
        test_indices,
        y_pred,
        y_probability,
        protocol,
        model_key,
        unit,
    )

    if args.save_models:
        models_dir = model_directory / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        if model_key == "xgboost":
            suffix = ".json"
        elif args.device == "cuda":
            suffix = ".pt"
        else:
            suffix = ".pkl"
        final_estimator.save_checkpoint(
            models_dir / f"{unit['unit_id']}{suffix}"
        )

    del final_estimator, y_pred, y_probability
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()
    return prediction_df, metrics, validation_df, selection


# ----------------------------------------------------------------------
# AGGREGAZIONE DELLE METRICHE E REPORT PER CLASSE/SOGGETTO
# ----------------------------------------------------------------------

def probability_matrix(
    predictions: pd.DataFrame,
    class_names: list[str],
) -> np.ndarray:
    """Estrae la matrice di probabilità dalla tabella trial-level."""

    return predictions[[f"prob_{name}" for name in class_names]].to_numpy()


def grouped_subject_metrics(
    predictions: pd.DataFrame,
    class_names: list[str],
    calibration_bins: int,
) -> pd.DataFrame:
    """Calcola le metriche separatamente per ogni soggetto."""

    rows: list[dict[str, Any]] = []
    for subject, group in predictions.groupby("subject", sort=True):
        metrics, _ = compute_metrics(
            group["y_true"].to_numpy(dtype=int),
            group["y_pred"].to_numpy(dtype=int),
            probability_matrix(group, class_names),
            len(class_names),
            calibration_bins,
        )
        rows.append({"subject": int(subject), **metrics})
    return pd.DataFrame(rows)


def class_report_dataframe(
    predictions: pd.DataFrame,
    class_names: list[str],
) -> pd.DataFrame:
    """Produce precision, recall, F1 e support per classe."""

    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        zero_division=0,
    )
    return pd.DataFrame({
        "class_id": np.arange(len(class_names)),
        "class_name": class_names,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support.astype(int),
    })


# ----------------------------------------------------------------------
# FIGURE REPORT-READY
# ----------------------------------------------------------------------

def save_figure_pair(
    figure: plt.Figure,
    figures_dir: Path,
    basename: str,
    dpi: int,
) -> list[Path]:
    """Salva ogni figura in PNG e PDF."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        figures_dir / f"{basename}.png",
        figures_dir / f"{basename}.pdf",
    ]
    figure.savefig(paths[0], dpi=dpi, bbox_inches="tight", facecolor="white")
    figure.savefig(paths[1], bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return paths


def plot_confusion_matrices(
    predictions: pd.DataFrame,
    class_names: list[str],
    figures_dir: Path,
    dpi: int,
) -> list[Path]:
    """Mostra conteggi assoluti e recall normalizzato per classe."""

    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    counts = confusion_matrix(
        y_true, y_pred, labels=np.arange(len(class_names))
    )
    normalized = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        normalize="true",
    )
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    specifications = [
        (axes[0], counts, "Trial counts", "d"),
        (axes[1], normalized, "Row-normalized recall", ".2f"),
    ]
    for axis, matrix, title, format_string in specifications:
        image = axis.imshow(matrix, cmap="Blues", aspect="equal")
        threshold = (float(matrix.min()) + float(matrix.max())) / 2.0
        for row in range(matrix.shape[0]):
            for column in range(matrix.shape[1]):
                axis.text(
                    column,
                    row,
                    format(matrix[row, column], format_string),
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if matrix[row, column] > threshold
                        else "black"
                    ),
                )
        axis.set_xticks(
            np.arange(len(class_names)),
            class_names,
            rotation=30,
            ha="right",
        )
        axis.set_yticks(np.arange(len(class_names)), class_names)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle("Confusion matrices", fontsize=15)
    figure.tight_layout()
    return save_figure_pair(
        figure, figures_dir, "confusion_matrices", dpi
    )


def plot_multiclass_roc(
    predictions: pd.DataFrame,
    class_names: list[str],
    figures_dir: Path,
    dpi: int,
) -> list[Path]:
    """Disegna ROC one-vs-rest per ogni classe e macro-average."""

    y_true = predictions["y_true"].to_numpy(dtype=int)
    probabilities = probability_matrix(predictions, class_names)
    y_binary = label_binarize(y_true, classes=np.arange(len(class_names)))
    figure, axis = plt.subplots(figsize=(8, 7))
    mean_fpr = np.linspace(0.0, 1.0, 1001)
    interpolated_tpr: list[np.ndarray] = []
    for class_index, class_name in enumerate(class_names):
        fpr, tpr, _ = roc_curve(
            y_binary[:, class_index], probabilities[:, class_index]
        )
        class_auc = auc(fpr, tpr)
        axis.plot(
            fpr,
            tpr,
            linewidth=1.8,
            label=f"{class_name} (AUC={class_auc:.3f})",
        )
        interpolated = np.interp(mean_fpr, fpr, tpr)
        interpolated[0] = 0.0
        interpolated_tpr.append(interpolated)
    macro_tpr = np.mean(interpolated_tpr, axis=0)
    macro_tpr[-1] = 1.0
    macro_auc = auc(mean_fpr, macro_tpr)
    axis.plot(
        mean_fpr,
        macro_tpr,
        color="black",
        linewidth=2.8,
        linestyle="--",
        label=f"Macro-average (AUC={macro_auc:.3f})",
    )
    axis.plot([0, 1], [0, 1], color="gray", linestyle=":", label="Chance")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("False-positive rate")
    axis.set_ylabel("True-positive rate")
    axis.set_title("Multiclass one-vs-rest ROC curves")
    axis.legend(loc="lower right", frameon=False)
    axis.grid(alpha=0.2)
    figure.tight_layout()
    return save_figure_pair(figure, figures_dir, "multiclass_roc", dpi)


def plot_subject_performance(
    subject_metrics: pd.DataFrame,
    figures_dir: Path,
    dpi: int,
) -> list[Path]:
    """Confronta accuracy e macro-F1 dei nove soggetti."""

    ordered = subject_metrics.sort_values("subject")
    positions = np.arange(len(ordered))
    width = 0.38
    figure, axis = plt.subplots(figsize=(11, 5.8))
    axis.bar(
        positions - width / 2,
        ordered["accuracy"],
        width,
        label="Accuracy",
        color="#4C78A8",
    )
    axis.bar(
        positions + width / 2,
        ordered["macro_f1"],
        width,
        label="Macro-F1",
        color="#F58518",
    )
    axis.axhline(
        CHANCE_LEVEL,
        color="#E45756",
        linestyle="--",
        linewidth=1.5,
        label="Four-class chance level",
    )
    axis.set_xticks(
        positions,
        [f"S{value}" for value in ordered["subject"]],
    )
    axis.set_ylim(0, 1)
    axis.set_xlabel("Subject")
    axis.set_ylabel("Score")
    axis.set_title("Subject-level decoding performance")
    axis.legend(frameon=False, ncol=3)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return save_figure_pair(
        figure, figures_dir, "subject_level_performance", dpi
    )


def plot_calibration_and_confidence(
    predictions: pd.DataFrame,
    class_names: list[str],
    calibration_bins: int,
    figures_dir: Path,
    dpi: int,
) -> tuple[list[Path], pd.DataFrame]:
    """Mostra affidabilità della confidenza e separazione correct/error."""

    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    probabilities = probability_matrix(predictions, class_names)
    _, calibration_df = expected_calibration_error(
        y_true,
        y_pred,
        probabilities,
        calibration_bins,
    )
    valid = calibration_df["count"] > 0
    correct_confidence = predictions.loc[
        predictions["correct"], "confidence"
    ].to_numpy()
    incorrect_confidence = predictions.loc[
        ~predictions["correct"], "confidence"
    ].to_numpy()
    figure, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].plot(
        [0, 1],
        [0, 1],
        color="gray",
        linestyle=":",
        label="Perfect calibration",
    )
    axes[0].plot(
        calibration_df.loc[valid, "mean_confidence"],
        calibration_df.loc[valid, "empirical_accuracy"],
        marker="o",
        linewidth=2,
        color="#4C78A8",
        label="Model",
    )
    axes[0].set_xlim(0, 1)
    axes[0].set_ylim(0, 1)
    axes[0].set_xlabel("Mean predicted confidence")
    axes[0].set_ylabel("Empirical accuracy")
    axes[0].set_title("Top-label reliability diagram")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.2)

    bins = np.linspace(CHANCE_LEVEL, 1.0, 16)
    axes[1].hist(
        correct_confidence,
        bins=bins,
        density=True,
        alpha=0.65,
        color="#54A24B",
        label=f"Correct (n={len(correct_confidence)})",
    )
    axes[1].hist(
        incorrect_confidence,
        bins=bins,
        density=True,
        alpha=0.65,
        color="#E45756",
        label=f"Incorrect (n={len(incorrect_confidence)})",
    )
    axes[1].set_xlim(CHANCE_LEVEL, 1.0)
    axes[1].set_xlabel("Maximum predicted probability")
    axes[1].set_ylabel("Density")
    axes[1].set_title("Confidence distribution")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.2)
    figure.tight_layout()
    paths = save_figure_pair(
        figure, figures_dir, "calibration_and_confidence", dpi
    )
    return paths, calibration_df


def plot_class_performance(
    class_report: pd.DataFrame,
    figures_dir: Path,
    dpi: int,
) -> list[Path]:
    """Mostra precision, recall e F1 per classe."""

    positions = np.arange(len(class_report))
    width = 0.25
    figure, axis = plt.subplots(figsize=(10, 5.8))
    for offset, metric, label, color in [
        (-width, "precision", "Precision", "#4C78A8"),
        (0.0, "recall", "Recall", "#F58518"),
        (width, "f1", "F1", "#54A24B"),
    ]:
        axis.bar(
            positions + offset,
            class_report[metric],
            width,
            label=label,
            color=color,
        )
    axis.set_xticks(
        positions,
        class_report["class_name"],
        rotation=25,
        ha="right",
    )
    axis.set_ylim(0, 1)
    axis.set_xlabel("Motor-imagery class")
    axis.set_ylabel("Score")
    axis.set_title("Class-wise performance")
    axis.legend(frameon=False, ncol=3)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return save_figure_pair(figure, figures_dir, "class_performance", dpi)


def plot_validation_heatmap(
    validation_df: pd.DataFrame,
    selection_df: pd.DataFrame,
    figures_dir: Path,
    dpi: int,
) -> list[Path]:
    """Visualizza mean inner-validation score e scelta di ogni outer fold."""

    summary = (
        validation_df
        .groupby(["unit_id", "candidate_id"], as_index=False)[SELECTION_METRIC]
        .mean()
    )
    unit_order = selection_df.sort_values("outer_fold")["unit_id"].tolist()
    candidate_order = sorted(summary["candidate_id"].unique().tolist())
    matrix = (
        summary
        .pivot(index="unit_id", columns="candidate_id", values=SELECTION_METRIC)
        .reindex(index=unit_order, columns=candidate_order)
        .to_numpy()
    )
    selected_by_unit = dict(zip(
        selection_df["unit_id"],
        selection_df["selected_candidate_id"],
    ))
    figure_height = max(4.5, 0.6 * len(unit_order) + 2.5)
    figure, axis = plt.subplots(figsize=(8.5, figure_height))
    image = axis.imshow(
        matrix,
        cmap="viridis",
        aspect="auto",
        vmin=0,
        vmax=1,
    )
    for row, unit_id in enumerate(unit_order):
        for column, candidate_id in enumerate(candidate_order):
            suffix = " ★" if selected_by_unit[unit_id] == candidate_id else ""
            axis.text(
                column,
                row,
                f"{matrix[row, column]:.3f}{suffix}",
                ha="center",
                va="center",
                color="white" if matrix[row, column] < 0.65 else "black",
                fontsize=9,
            )
    axis.set_xticks(np.arange(len(candidate_order)), candidate_order)
    axis.set_yticks(np.arange(len(unit_order)), unit_order)
    axis.set_xlabel("Hyperparameter candidate")
    axis.set_ylabel("Evaluation unit")
    axis.set_title("Inner-validation macro-F1 used for model selection")
    figure.colorbar(image, ax=axis, label="Mean macro-F1", pad=0.02)
    figure.tight_layout()
    return save_figure_pair(
        figure, figures_dir, "validation_model_selection", dpi
    )


def create_all_model_figures(
    predictions: pd.DataFrame,
    subject_metrics: pd.DataFrame,
    class_report: pd.DataFrame,
    validation_df: pd.DataFrame,
    selection_df: pd.DataFrame,
    class_names: list[str],
    figures_dir: Path,
    args: argparse.Namespace,
) -> tuple[list[Path], pd.DataFrame]:
    """Genera il set completo di figure diagnostiche e report-ready."""

    figure_paths: list[Path] = []
    figure_paths.extend(plot_confusion_matrices(
        predictions, class_names, figures_dir, args.figure_dpi
    ))
    figure_paths.extend(plot_multiclass_roc(
        predictions, class_names, figures_dir, args.figure_dpi
    ))
    figure_paths.extend(plot_subject_performance(
        subject_metrics, figures_dir, args.figure_dpi
    ))
    calibration_paths, calibration_df = plot_calibration_and_confidence(
        predictions,
        class_names,
        args.calibration_bins,
        figures_dir,
        args.figure_dpi,
    )
    figure_paths.extend(calibration_paths)
    figure_paths.extend(plot_class_performance(
        class_report, figures_dir, args.figure_dpi
    ))
    figure_paths.extend(plot_validation_heatmap(
        validation_df, selection_df, figures_dir, args.figure_dpi
    ))
    return figure_paths, calibration_df


# ----------------------------------------------------------------------
# SALVATAGGIO DI UN RUN PROTOCOLLO/MODELLO
# ----------------------------------------------------------------------

def save_model_run(
    protocol: str,
    model_key: str,
    data_path: Path,
    loso_dir: Path,
    model_directory: Path,
    data: dict[str, Any],
    input_checks: pd.DataFrame,
    predictions: pd.DataFrame,
    unit_metrics: pd.DataFrame,
    validation_df: pd.DataFrame,
    selection_df: pd.DataFrame,
    candidates: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Calcola aggregati, salva artefatti e restituisce le metriche globali."""

    class_names = data["class_names"]
    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    probabilities = probability_matrix(predictions, class_names)
    overall_metrics, _ = compute_metrics(
        y_true,
        y_pred,
        probabilities,
        len(class_names),
        args.calibration_bins,
    )
    overall_metrics.update({
        "protocol": protocol,
        "model": model_key,
        "chance_level": CHANCE_LEVEL,
        "n_subjects": int(predictions["subject"].nunique()),
        "n_evaluation_units": int(unit_metrics["unit_id"].nunique()),
        "selection_metric": SELECTION_METRIC,
    })
    subject_metrics = grouped_subject_metrics(
        predictions, class_names, args.calibration_bins
    )
    bootstrap_summary = bootstrap_unit_summary(
        subject_metrics,
        args.bootstrap_iterations,
        args.seed,
    )
    class_report = class_report_dataframe(predictions, class_names)
    cm_counts = confusion_matrix(
        y_true, y_pred, labels=np.arange(len(class_names))
    )
    cm_normalized = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        normalize="true",
    )

    predictions.to_csv(model_directory / "predictions.csv", index=False)
    pd.DataFrame([overall_metrics]).to_csv(
        model_directory / "metrics_overall.csv", index=False
    )
    write_json(overall_metrics, model_directory / "metrics_overall.json")
    unit_metrics.to_csv(model_directory / "outer_unit_metrics.csv", index=False)
    subject_metrics.to_csv(model_directory / "subject_metrics.csv", index=False)
    bootstrap_summary.to_csv(
        model_directory / "subject_bootstrap_summary.csv", index=False
    )
    validation_df.to_csv(
        model_directory / "inner_validation_scores.csv", index=False
    )
    selection_df.to_csv(
        model_directory / "selected_hyperparameters.csv", index=False
    )
    class_report.to_csv(
        model_directory / "classification_report.csv", index=False
    )
    pd.DataFrame(
        cm_counts, index=class_names, columns=class_names
    ).to_csv(model_directory / "confusion_matrix_counts.csv")
    pd.DataFrame(
        cm_normalized, index=class_names, columns=class_names
    ).to_csv(model_directory / "confusion_matrix_normalized.csv")
    input_checks.to_csv(
        model_directory / "input_validation_checks.csv", index=False
    )

    figures_dir = model_directory / "figures"
    figure_paths, calibration_df = create_all_model_figures(
        predictions,
        subject_metrics,
        class_report,
        validation_df,
        selection_df,
        class_names,
        figures_dir,
        args,
    )
    calibration_df.to_csv(
        model_directory / "calibration_bins.csv", index=False
    )

    script_path = Path(__file__).resolve()
    artifacts = sorted(
        path
        for path in model_directory.rglob("*")
        if path.is_file()
        and path.name != "run_manifest.json"
        and ".tmp-" not in path.name
    )
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "flattened_generic_mi_baseline",
        "protocol": {
            "name": protocol,
            "cross_session_interpretation": (
                "train 0train; test 1test; same subjects in both sessions"
            ),
            "loso_interpretation": (
                "nested subject-independent outer evaluation"
            ),
            "test_used_for_model_selection": False,
        },
        "model": {
            "key": model_key,
            "representation": "flattened 8-30 Hz EEG epochs",
            "pipeline": (
                "PyTorch feature-wise standardization fitted on each "
                "training fold -> PyTorch multinomial linear softmax"
                if model_key == "logistic_regression" and args.device == "cuda"
                else (
                    "scikit-learn StandardScaler fitted on each training "
                    "fold -> CPU LogisticRegression (debug mode)"
                    if model_key == "logistic_regression"
                    else "XGBoost histogram trees; no scaling (tree invariant)"
                )
            ),
            "candidate_configurations": candidates,
            "selection_metric": SELECTION_METRIC,
        },
        "source": {
            "canonical_dataset": str(data_path),
            "canonical_dataset_sha256": sha256_file(data_path),
            "loso_directory": str(loso_dir) if protocol == "loso" else None,
            "shape": list(data["X"].shape),
            "class_names": class_names,
            "command_names": data["command_names"],
            "input_standardized": data["is_standardized"],
        },
        "results": {
            "overall_metrics": overall_metrics,
            "bootstrap_unit": "subject",
            "figure_files": [
                str(path.relative_to(model_directory)) for path in figure_paths
            ],
        },
        "execution": {
            "command": sys.argv,
            "seed": args.seed,
            "strict": args.strict,
            "compute": args.compute_runtime,
            "gpu_verified_all_outer_units": bool(
                unit_metrics["gpu_verified"].all()
                if args.device == "cuda"
                else False
            ),
            "gpu_verified_all_inner_fits": bool(
                validation_df["gpu_verified"].all()
                if args.device == "cuda"
                else False
            ),
            "n_inner_fits": int(len(validation_df)),
            "maximum_outer_peak_gpu_memory_mib": float(
                unit_metrics["peak_gpu_memory_mib"].max()
            ),
            "maximum_inner_peak_gpu_memory_mib": float(
                validation_df["peak_gpu_memory_mib"].max()
            ),
            "python": sys.version,
            "platform": platform.platform(),
            "package_versions": {
                name: package_version(name)
                for name in [
                    "numpy",
                    "pandas",
                    "matplotlib",
                    "scikit-learn",
                    "torch",
                    "xgboost",
                ]
            },
            "git": git_provenance(script_path.parent),
            "script": script_path.name,
            "script_sha256": sha256_file(script_path),
        },
        "artifact_sha256": {
            str(path.relative_to(model_directory)): sha256_file(path)
            for path in artifacts
        },
    }
    write_json(manifest, model_directory / "run_manifest.json")
    return overall_metrics


# ----------------------------------------------------------------------
# ESECUZIONE DI UN MODELLO SU UN PROTOCOLLO
# ----------------------------------------------------------------------

def run_protocol_model(
    protocol: str,
    model_key: str,
    data_path: Path,
    loso_dir: Path,
    output_dir: Path,
    data: dict[str, Any],
    input_checks: pd.DataFrame,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Esegue tutte le evaluation unit e salva il run completo."""

    model_directory = output_dir / protocol / model_key
    preflight_output_directory(model_directory, args.overwrite)
    if protocol == "cross_session":
        units = cross_session_evaluation_units(
            data, args.cross_session_cv_splits, args.seed
        )
    elif protocol == "loso":
        units = loso_evaluation_units(data, loso_dir, args.strict)
    else:
        raise ValueError(f"Protocollo non supportato: {protocol}")

    X_flat = data["X"].reshape(len(data["X"]), -1)
    candidates = candidate_configurations(model_key, args)
    prediction_frames: list[pd.DataFrame] = []
    unit_metric_rows: list[dict[str, Any]] = []
    validation_frames: list[pd.DataFrame] = []
    selection_rows: list[dict[str, Any]] = []

    print_header(f"{protocol.upper()} | {model_key}")
    print(f"Input flattened shape: {X_flat.shape}")
    print(f"Evaluation units: {len(units)}")
    print(f"Hyperparameter candidates: {len(candidates)}")

    for unit_number, unit in enumerate(units, start=1):
        print(
            f"Unit {unit_number}/{len(units)}: {unit['unit_id']} | "
            f"train={len(unit['train_indices'])} "
            f"test={len(unit['test_indices'])} "
            f"inner={len(unit['inner_splits'])}"
        )
        predictions, metrics, validation_df, selection = run_outer_unit(
            X_flat,
            data,
            unit,
            protocol,
            model_key,
            candidates,
            args,
            model_directory,
        )
        prediction_frames.append(predictions)
        unit_metric_rows.append(metrics)
        validation_frames.append(validation_df)
        selection_rows.append(selection)
        print(
            f"  selected={selection['selected_candidate_id']} | "
            f"accuracy={metrics['accuracy']:.4f} | "
            f"macro-F1={metrics['macro_f1']:.4f}"
        )

    predictions_all = pd.concat(prediction_frames, ignore_index=True)
    unit_metrics = pd.DataFrame(unit_metric_rows)
    validation_all = pd.concat(validation_frames, ignore_index=True)
    selection_df = pd.DataFrame(selection_rows)

    if args.strict:
        expected_test_trials = 2592 if protocol == "cross_session" else 5184
        if len(predictions_all) != expected_test_trials:
            raise ValueError(
                f"Attese {expected_test_trials} predizioni {protocol}, "
                f"trovate {len(predictions_all)}."
            )
        if protocol == "loso":
            trial_counts = predictions_all[
                "canonical_trial_index"
            ].value_counts()
            if not (trial_counts == 1).all() or len(trial_counts) != 5184:
                raise ValueError(
                    "Nel LOSO ogni trial deve apparire una sola volta negli "
                    "outer test."
                )

    overall = save_model_run(
        protocol,
        model_key,
        data_path,
        loso_dir,
        model_directory,
        data,
        input_checks,
        predictions_all,
        unit_metrics,
        validation_all,
        selection_df,
        candidates,
        args,
    )
    print(
        f"Completed {protocol}/{model_key}: "
        f"accuracy={overall['accuracy']:.4f}, "
        f"macro-F1={overall['macro_f1']:.4f}, "
        f"kappa={overall['kappa']:.4f}, "
        f"macro-AUC={overall['macro_ovr_roc_auc']:.4f}"
    )
    return overall


# ----------------------------------------------------------------------
# CONFRONTO REPORT-READY DEI MODELLI
# ----------------------------------------------------------------------

def save_protocol_comparison(
    protocol: str,
    metrics: list[dict[str, Any]],
    output_dir: Path,
    dpi: int,
) -> None:
    """Salva tabella e grouped bar chart dei modelli dello stesso protocollo."""

    protocol_dir = output_dir / protocol
    comparison_df = pd.DataFrame(metrics)
    comparison_df.to_csv(protocol_dir / "model_comparison.csv", index=False)
    selected_metrics = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "kappa",
        "macro_ovr_roc_auc",
    ]
    positions = np.arange(len(selected_metrics))
    width = 0.8 / max(1, len(comparison_df))
    figure, axis = plt.subplots(figsize=(11, 6))
    for model_index, row in comparison_df.iterrows():
        offset = (model_index - (len(comparison_df) - 1) / 2) * width
        axis.bar(
            positions + offset,
            [row[metric] for metric in selected_metrics],
            width,
            label=row["model"],
        )
    axis.axhline(
        CHANCE_LEVEL,
        color="#E45756",
        linestyle="--",
        label="Chance accuracy",
    )
    axis.set_xticks(
        positions,
        [
            "Accuracy",
            "Balanced accuracy",
            "Macro-F1",
            "Kappa",
            "Macro OvR AUC",
        ],
        rotation=25,
        ha="right",
    )
    axis.set_ylim(-0.05, 1.0)
    axis.set_ylabel("Score")
    axis.set_title(f"Flattened baseline comparison — {protocol}")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    save_figure_pair(
        figure,
        protocol_dir,
        "model_comparison",
        dpi,
    )


# ----------------------------------------------------------------------
# FUNZIONE PRINCIPALE
# ----------------------------------------------------------------------

def main() -> None:
    """Esegue i protocolli e i modelli senza usare il test nel tuning."""

    args = parse_args()
    started = time.time()
    data_path = args.data_path.resolve()
    loso_dir = args.loso_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print_header("MI FLATTENED BASELINES — LEAKAGE-SAFE EVALUATION")
    print(f"Canonical input: {data_path}")
    print(f"LOSO splits:     {loso_dir}")
    print(f"Output:          {output_dir}")
    print(f"Protocol:        {args.protocol}")
    print(f"Models:          {args.models}")
    print(f"Seed:            {args.seed}")
    print(f"Strict mode:     {args.strict}")

    args.compute_runtime = configure_compute_device(args)
    print(f"Compute device:  {args.compute_runtime['active_device']}")
    if args.device == "cuda":
        print(f"GPU:             {args.compute_runtime['gpu_name']}")
        print(
            "GPU memory:      "
            f"{args.compute_runtime['gpu_total_memory_gib']:.1f} GiB"
        )
        print(
            "PyTorch CUDA:    "
            f"{args.compute_runtime['torch_cuda_version']}"
        )
        print(
            "CUDA probe:      "
            f"{args.compute_runtime['gpu_compute_probe_passed']}"
        )
        print(
            "GPU scope:        fold scaling, optimization and inference; "
            "metrics/figures remain on CPU"
        )
    else:
        print("Compute scope:    explicit CPU debug run")

    data = load_canonical_dataset(data_path)
    input_checks = validate_canonical_dataset(data, args.strict)
    protocols = (
        ["cross_session", "loso"]
        if args.protocol == "both"
        else [args.protocol.replace("-", "_")]
    )

    for protocol in protocols:
        protocol_metrics: list[dict[str, Any]] = []
        for model_key in args.models:
            protocol_metrics.append(run_protocol_model(
                protocol,
                model_key,
                data_path,
                loso_dir,
                output_dir,
                data,
                input_checks,
                args,
            ))
        save_protocol_comparison(
            protocol,
            protocol_metrics,
            output_dir,
            args.figure_dpi,
        )

    print_header("BASELINE PIPELINE COMPLETATA")
    print(f"Results: {output_dir}")
    print(f"Runtime: {time.time() - started:.1f} s")
    print(
        "Interpretation reminder: cross-session uses the same subjects in "
        "train/test; LOSO evaluates unseen subjects. Their point estimates "
        "must not be treated as the same evaluation protocol."
    )


# ----------------------------------------------------------------------
# ENTRY POINT
# ----------------------------------------------------------------------

if __name__ == "__main__":
    main()
