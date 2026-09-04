#!/usr/bin/env python3

# ======================================================================
# 8 - BASELINE RIEMANNIANE MI: CROSS-SESSION, SUBJECT-WISE E NESTED LOSO
# ======================================================================
# Progetto:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# SCOPO
# -----
# Questo script addestra e valuta quattro modelli basati sulla geometria
# Riemanniana per il decoding Motor Imagery a quattro classi:
#
# 1. OAS covariance -> Minimum Distance to Mean (MDM);
# 2. OAS covariance -> Tangent Space -> LDA;
# 3. OAS covariance -> Tangent Space -> Logistic Regression;
# 4. OAS covariance -> Tangent Space -> XGBoost.
#
# MDM e TS-LR sono le baseline Riemanniane principali. TS-LDA e TS-XGBoost
# costituiscono una classifier ablation sulla stessa rappresentazione tangente.
# Questo consente confronti representation-controlled con i codici 5 e 6:
#
#   raw LR      vs FBCSP-LR      vs TS-LR
#   raw XGBoost vs FBCSP-XGBoost vs TS-XGBoost
#   FBCSP-LDA   vs TS-LDA
#
# ----------------------------------------------------------------------
# FORMULE UTILIZZATE
# ----------------------------------------------------------------------
# Sia X in R^(p x T) un trial con p canali e T campioni. Ogni canale viene
# centrato nel tempo:
#
#   X_c = X - mu,     mu_j = (1/T) * sum_t X[j,t]
#
# La covarianza empirica centrata è:
#
#   S = (1/(T-1)) * X_c * X_c^T
#
# Con p=22, S è una matrice 22x22 simmetrica. OAS applica shrinkage verso una
# matrice isotropa per aumentare stabilità e definita positività:
#
#   C_OAS = (1-lambda) * S + lambda * (tr(S)/p) * I
#
# dove lambda è stimato analiticamente da OAS per ogni trial. La covarianza è
# calcolata indipendentemente per trial: nessuna statistica attraversa train e
# test in questa trasformazione fissa.
#
# Per due matrici SPD C1 e C2, la distanza affine-invariant Riemanniana è:
#
#   d_R(C1,C2) = || log(C1^(-1/2) C2 C1^(-1/2)) ||_F
#
# MDM apprende, per ogni classe k, la media geometrica:
#
#   G_k = argmin_G sum_{i:y_i=k} d_R(G,C_i)^2
#
# e predice:
#
#   y_hat = argmin_k d_R(C_test,G_k)
#
# Il Tangent Space apprende un riferimento G usando SOLO il training e applica
# una log-map. Nella forma whitened:
#
#   T_C = log(G^(-1/2) C G^(-1/2))
#
# La matrice simmetrica T_C viene vettorializzata, moltiplicando gli elementi
# fuori diagonale per sqrt(2) per preservare il prodotto di Frobenius. La
# dimensionalità risultante è:
#
#   p(p+1)/2 = 22*23/2 = 253 feature
#
# Il riferimento G non viene mai aggiornato usando validation o test
# (TangentSpace(tsupdate=False)).
#
# ----------------------------------------------------------------------
# PROTOCOLLI
# ----------------------------------------------------------------------
# CROSS-SESSION POOLED
# - outer train: tutti i soggetti in 0train;
# - outer test: tutti i soggetti in 1test;
# - tuning interno: StratifiedGroupKFold raggruppato per soggetto su 0train.
# Misura generalizzazione cross-session su soggetti già osservati.
#
# SUBJECT-WISE CROSS-SESSION
# - nove modelli separati;
# - train: 0train del soggetto;
# - test: 1test dello stesso soggetto;
# - tuning interno: fold raggruppati per run dentro 0train.
# Misura adattamento individuale, non generalizzazione a soggetti nuovi.
#
# NESTED LOSO
# - nove outer fold: un soggetto completamente escluso per volta;
# - otto inner fold subject-wise dentro ogni outer train;
# - gli split vengono letti e verificati dagli output del codice 4b.
# Misura generalizzazione verso un soggetto non osservato.
#
# ----------------------------------------------------------------------
# CONTROLLO DEL LEAKAGE
# ----------------------------------------------------------------------
# - Centering e OAS sono applicati separatamente a ogni singolo trial.
# - MDM class means sono fitted solo sul training della fold corrente.
# - Il riferimento Tangent Space è fitted solo sul training corrente.
# - StandardScaler, LDA, LR e XGBoost sono fitted solo sul training corrente.
# - Gli iperparametri sono selezionati nelle inner fold e l'outer test viene
#   valutato una sola volta dopo il refit completo sull'outer train.
#
# ----------------------------------------------------------------------
# INTERPRETAZIONE
# ----------------------------------------------------------------------
# Le feature tangent-space e i coefficienti dei modelli descrivono il
# comportamento predittivo. Gli elementi fuori diagonale delle covarianze NON
# devono essere interpretati come connettività cerebrale causale.
#
# ----------------------------------------------------------------------
# ESECUZIONE COMPLETA
# ----------------------------------------------------------------------
# python 8-baseline_riemannian.py \
#   --data-path results_new/preprocessing/bnci2014_001/bciciv2a_canonical_epochs_8_30.npz \
#   --loso-dir results_new/preprocessing/bnci2014_001/loso \
#   --output-dir results_new/mi/riemannian_complete_seed42 \
#   --protocol all \
#   --models all \
#   --device cpu \
#   --n-jobs 8 \
#   --save-models \
#   --strict
#
# --device cuda riguarda esclusivamente TS-XGBoost. Covarianze, MDM, Tangent
# Space, LDA e Logistic Regression vengono eseguiti su CPU.
# ======================================================================

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import matplotlib

# Backend headless per i compute node.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, label_binarize

try:
    from pyriemann.classification import MDM
    from pyriemann.estimation import Covariances
    from pyriemann.tangentspace import TangentSpace

    PYRIEMANN_AVAILABLE = True
except ImportError:
    MDM = None
    Covariances = None
    TangentSpace = None
    PYRIEMANN_AVAILABLE = False

try:
    import xgboost as xgb
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    xgb = None
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


# ----------------------------------------------------------------------
# COSTANTI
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
    Path("results_new") / "preprocessing" / "bnci2014_001" / "loso"
)
DEFAULT_OUTPUT_DIR = Path("results_new") / "mi" / "riemannian"

MODEL_CHOICES = ["mdm", "ts_lda", "ts_lr", "ts_xgboost"]
MODEL_DISPLAY = {
    "mdm": "OAS + Riemannian MDM",
    "ts_lda": "OAS + Tangent Space + LDA",
    "ts_lr": "OAS + Tangent Space + Logistic Regression",
    "ts_xgboost": "OAS + Tangent Space + XGBoost",
}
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
class RiemannianConfig:
    """Parametri della rappresentazione fissati prima degli outer test."""

    covariance_estimator: str = "oas"
    metric: str = "riemann"
    center_trials: bool = True
    tangent_space_update_on_test: bool = False
    seed: int = 42


# ----------------------------------------------------------------------
# ARGOMENTI CLI
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Legge e valida gli argomenti forniti da linea di comando."""

    parser = argparse.ArgumentParser(
        description=(
            "Baseline Riemanniane leakage-safe per MI: MDM e classifier "
            "ablation su Tangent Space."
        )
    )
    parser.add_argument(
        "--data-path", "--data_path",
        dest="data_path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Artefatto canonico del codice 4 (default: {DEFAULT_DATA_PATH}).",
    )
    parser.add_argument(
        "--loso-dir", "--loso_dir",
        dest="loso_dir",
        type=Path,
        default=DEFAULT_LOSO_DIR,
        help=f"Split nested LOSO prodotti dal codice 4b (default: {DEFAULT_LOSO_DIR}).",
    )
    parser.add_argument(
        "--output-dir", "--output_dir",
        dest="output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory dei nuovi risultati (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--protocol",
        choices=PROTOCOL_CHOICES,
        default="cross-session",
        help=(
            "cross-session, subjectwise-cross-session, loso, both "
            "(cross-session+loso) oppure all."
        ),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="all oppure uno o più tra mdm ts_lda ts_lr ts_xgboost.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device del solo TS-XGBoost; gli altri step restano CPU.",
    )
    parser.add_argument(
        "--cross-session-cv-splits",
        type=int,
        default=3,
        help="Fold interni subject-grouped nel pooled cross-session.",
    )
    parser.add_argument(
        "--bootstrap-iterations",
        type=int,
        default=2000,
        help="Numero di ricampionamenti bootstrap subject-level.",
    )
    parser.add_argument(
        "--calibration-bins",
        type=int,
        default=10,
        help="Bin del reliability diagram multiclass top-label.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=8,
        help="Thread CPU per MDM e XGBoost.",
    )
    parser.add_argument("--seed", "--random_state", type=int, default=42)
    parser.add_argument("--figure-dpi", type=int, default=300)
    parser.add_argument("--save-models", "--save_models", action="store_true")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Interrompe il run se fallisce un controllo metodologico.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sostituisce soltanto le directory dei protocolli richiesti.",
    )
    args = parser.parse_args()
    args.models = normalize_models(args.models)
    if args.cross_session_cv_splits < 2:
        parser.error("--cross-session-cv-splits deve essere >= 2.")
    if args.bootstrap_iterations < 100:
        parser.error("--bootstrap-iterations deve essere >= 100.")
    if args.calibration_bins < 2:
        parser.error("--calibration-bins deve essere >= 2.")
    if args.n_jobs < 1:
        parser.error("--n-jobs deve essere >= 1.")
    return args


def normalize_models(values: list[str]) -> list[str]:
    """Accetta sia lista separata sia sintassi storica con virgole."""

    tokens = [
        token.strip().lower()
        for value in values
        for token in value.split(",")
        if token.strip()
    ]
    if "all" in tokens or "both" in tokens:
        tokens = MODEL_CHOICES.copy()
    unknown = sorted(set(tokens).difference(MODEL_CHOICES))
    if unknown:
        raise ValueError(f"Modelli non validi: {unknown}.")
    if not tokens:
        raise ValueError("Selezionare almeno un modello.")
    return list(dict.fromkeys(tokens))


def requested_protocols(value: str) -> list[str]:
    """Restituisce i nomi canonici dei protocolli da eseguire."""

    if value == "all":
        return ["cross_session", "subjectwise_cross_session", "loso"]
    if value == "both":
        return ["cross_session", "loso"]
    return [value.replace("-", "_")]


# ----------------------------------------------------------------------
# UTILITÀ, SERIALIZZAZIONE E PROVENANCE
# ----------------------------------------------------------------------

def print_header(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_ready(payload), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def git_provenance(directory: Path) -> dict[str, Any]:
    def run(*command: str) -> str | None:
        try:
            return subprocess.check_output(
                command,
                cwd=directory,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("git", "status", "--porcelain")
    return {
        "commit": run("git", "rev-parse", "HEAD"),
        "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(status) if status is not None else None,
    }


def save_figure_pair(
    figure: plt.Figure,
    directory: Path,
    stem: str,
    dpi: int,
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    png_path = directory / f"{stem}.png"
    pdf_path = directory / f"{stem}.pdf"
    figure.savefig(png_path, dpi=dpi, bbox_inches="tight")
    figure.savefig(pdf_path, bbox_inches="tight")
    plt.close(figure)
    return [png_path, pdf_path]


def preflight_directory(path: Path, overwrite: bool) -> None:
    """Evita di mescolare output provenienti da run differenti."""

    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Directory non vuota: {path}. Usare un nuovo output oppure "
                "specificare --overwrite."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# CARICAMENTO E VALIDAZIONE DELL'ARTEFATTO CANONICO
# ----------------------------------------------------------------------

def decode_strings(array: np.ndarray) -> list[str]:
    return [
        item.decode("utf-8") if isinstance(item, bytes) else str(item)
        for item in np.ravel(array)
    ]


def load_canonical_dataset(path: Path) -> dict[str, Any]:
    """Carica l'artefatto non standardizzato creato dal codice 4."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Artefatto canonico non trovato: {path}. Eseguire prima il codice 4."
        )
    required = [
        "X", "y", "subject_ids", "session_ids", "run_ids",
        "source_row_index", "cross_session_train_indices",
        "cross_session_test_indices", "class_names", "command_names",
        "channel_names", "sfreq_hz", "is_standardized",
    ]
    with np.load(path, allow_pickle=False) as loaded:
        missing = [key for key in required if key not in loaded.files]
        if missing:
            raise KeyError(f"Chiavi mancanti nell'artefatto: {missing}.")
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
            "is_standardized": bool(np.ravel(loaded["is_standardized"])[0]),
        }


def validate_canonical_dataset(
    data: dict[str, Any], strict: bool
) -> pd.DataFrame:
    """Verifica shape, metadata e partizione cross-session canonica."""

    X = data["X"]
    y = data["y"]
    subjects = data["subject_ids"]
    sessions = data["session_ids"]
    train = data["cross_session_train_indices"]
    test = data["cross_session_test_indices"]
    checks: list[dict[str, Any]] = []

    def add(name: str, expected: Any, observed: Any, passed: bool) -> None:
        checks.append({
            "check": name,
            "expected": json.dumps(json_ready(expected), sort_keys=True),
            "observed": json.dumps(json_ready(observed), sort_keys=True),
            "passed": bool(passed),
        })

    finite = bool(np.isfinite(X).all())
    add("shape", EXPECTED_SHAPE, X.shape, tuple(X.shape) == EXPECTED_SHAPE)
    add("dtype", "float32", str(X.dtype), X.dtype == np.float32)
    add("finite", True, finite, finite)
    add("classes", EXPECTED_CLASSES, sorted(np.unique(y).tolist()),
        sorted(np.unique(y).tolist()) == EXPECTED_CLASSES)
    add("subjects", EXPECTED_SUBJECTS, sorted(np.unique(subjects).tolist()),
        sorted(np.unique(subjects).tolist()) == EXPECTED_SUBJECTS)
    add("sessions", EXPECTED_SESSIONS, sorted(np.unique(sessions).tolist()),
        sorted(np.unique(sessions).tolist()) == EXPECTED_SESSIONS)
    add("input_not_standardized", False, data["is_standardized"],
        not data["is_standardized"])
    add("cross_session_sizes", [2592, 2592], [len(train), len(test)],
        len(train) == 2592 and len(test) == 2592)
    overlap = np.intersect1d(train, test)
    add("cross_session_no_overlap", 0, len(overlap), len(overlap) == 0)
    add("cross_session_train_assignment", ["0train"],
        sorted(np.unique(sessions[train]).tolist()),
        sorted(np.unique(sessions[train]).tolist()) == ["0train"])
    add("cross_session_test_assignment", ["1test"],
        sorted(np.unique(sessions[test]).tolist()),
        sorted(np.unique(sessions[test]).tolist()) == ["1test"])
    same_subjects = np.array_equal(
        np.unique(subjects[train]), np.unique(subjects[test])
    )
    add("cross_session_same_subjects_documented", True, same_subjects,
        same_subjects)

    table = pd.DataFrame(checks)
    failed = table.loc[~table["passed"]]
    if strict and not failed.empty:
        raise ValueError(
            "Validazione input fallita:\n"
            + failed[["check", "expected", "observed"]].to_string(index=False)
        )
    return table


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
    """Crea split stratificati e group-disjoint con indici globali."""

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed,
    )
    rows: list[tuple[np.ndarray, np.ndarray]] = []
    for train_local, validation_local in splitter.split(
        np.zeros(len(indices)), y[indices], groups[indices]
    ):
        rows.append((indices[train_local], indices[validation_local]))
    return rows


def cross_session_units(
    data: dict[str, Any], n_splits: int, seed: int
) -> list[dict[str, Any]]:
    train = data["cross_session_train_indices"]
    test = data["cross_session_test_indices"]
    inner = grouped_inner_splits(
        train, data["y"], data["subject_ids"], n_splits, seed
    )
    return [{
        "unit_id": "cross_session",
        "outer_fold": 1,
        "held_out_subject": None,
        "train_indices": train,
        "test_indices": test,
        "inner_splits": inner,
        "inner_grouping": "subject",
    }]


def subjectwise_cross_session_units(
    data: dict[str, Any], seed: int, strict: bool
) -> list[dict[str, Any]]:
    """Crea nove modelli individuali con validation raggruppata per run."""

    y = data["y"]
    subjects = data["subject_ids"]
    sessions = data["session_ids"]
    runs = data["run_ids"]
    units: list[dict[str, Any]] = []
    for fold, subject in enumerate(np.unique(subjects), start=1):
        train = np.flatnonzero((subjects == subject) & (sessions == "0train"))
        test = np.flatnonzero((subjects == subject) & (sessions == "1test"))
        unique_runs = np.unique(runs[train])
        if strict and (len(train) != 288 or len(test) != 288):
            raise ValueError(
                f"Soggetto {subject}: attesi 288 train e 288 test, "
                f"trovati {len(train)} e {len(test)}."
            )
        if len(unique_runs) < 2:
            raise ValueError(
                f"Soggetto {subject}: servono almeno due run in 0train."
            )
        inner = grouped_inner_splits(
            train, y, runs, len(unique_runs), seed + int(subject)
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
    """Legge e verifica outer e inner fold prodotte dal codice 4b."""

    summary_path = loso_dir / "outer_folds.csv"
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Split LOSO non trovati in {loso_dir}. Eseguire prima il codice 4b."
        )
    summary = pd.read_csv(summary_path)
    units: list[dict[str, Any]] = []
    for row in summary.itertuples(index=False):
        fold = int(row.outer_fold)
        held = int(row.held_out_subject)
        fold_dir = loso_dir / f"fold_{fold:02d}_subject_{held}"
        with np.load(
            fold_dir / "outer_split_indices.npz", allow_pickle=False
        ) as outer:
            train = np.asarray(outer["train_indices"], dtype=np.int64)
            test = np.asarray(outer["test_indices"], dtype=np.int64)
        with np.load(
            fold_dir / "inner_split_indices.npz", allow_pickle=False
        ) as inner:
            inner_train = np.asarray(
                inner["inner_train_indices"], dtype=np.int64
            )
            inner_validation = np.asarray(
                inner["inner_validation_indices"], dtype=np.int64
            )
        inner_splits = [
            (inner_train[index], inner_validation[index])
            for index in range(len(inner_train))
        ]
        observed_test_subjects = np.unique(data["subject_ids"][test]).tolist()
        passed = (
            len(train) == 4608
            and len(test) == 576
            and len(inner_splits) == 8
            and observed_test_subjects == [held]
            and len(np.intersect1d(train, test)) == 0
        )
        if strict and not passed:
            raise ValueError(f"Fold LOSO {fold} non coerente con il codice 4b.")
        units.append({
            "unit_id": f"subject_{held}",
            "outer_fold": fold,
            "held_out_subject": held,
            "train_indices": train,
            "test_indices": test,
            "inner_splits": inner_splits,
            "inner_grouping": "subject_within_outer_train",
        })
    if strict and len(units) != 9:
        raise ValueError(f"Attese 9 outer fold LOSO, trovate {len(units)}.")
    return units


def validate_unit(unit: dict[str, Any], strict: bool) -> None:
    """Controlla che outer test non appaia in nessuna inner fold."""

    train = unit["train_indices"]
    test = unit["test_indices"]
    train_set = set(train.tolist())
    test_set = set(test.tolist())
    failures: list[str] = []
    if train_set.intersection(test_set):
        failures.append("outer_train_test_overlap")
    for fold, (inner_train, inner_validation) in enumerate(
        unit["inner_splits"], start=1
    ):
        inner_train_set = set(inner_train.tolist())
        inner_validation_set = set(inner_validation.tolist())
        if inner_train_set.intersection(inner_validation_set):
            failures.append(f"inner_{fold}_train_validation_overlap")
        if not inner_train_set.issubset(train_set):
            failures.append(f"inner_{fold}_train_outside_outer_train")
        if not inner_validation_set.issubset(train_set):
            failures.append(f"inner_{fold}_validation_outside_outer_train")
        if test_set.intersection(inner_train_set | inner_validation_set):
            failures.append(f"inner_{fold}_contains_outer_test")
    if strict and failures:
        raise ValueError(f"{unit['unit_id']}: split non validi: {failures}")


# ----------------------------------------------------------------------
# COVARIANZE OAS E CONTROLLI SPD
# ----------------------------------------------------------------------

def precompute_oas_covariances(
    X: np.ndarray,
    config: RiemannianConfig,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Centra ogni trial e calcola OAS separatamente per trial.

    Questa trasformazione non apprende statistiche condivise tra trial.
    Precalcolarla sull'intero dataset è quindi equivalente ad applicarla
    separatamente dentro ogni fold, ma evita centinaia di ricalcoli identici.
    """

    if not PYRIEMANN_AVAILABLE:
        raise ImportError(
            "pyriemann non installato. Attivare l'ambiente del progetto."
        )
    centered = X.astype(np.float64, copy=True)
    if config.center_trials:
        centered -= centered.mean(axis=-1, keepdims=True)
    covariance_transformer = Covariances(
        estimator=config.covariance_estimator
    )
    covariances = np.asarray(
        covariance_transformer.fit_transform(centered), dtype=np.float64
    )
    del centered

    symmetry_error = np.max(
        np.abs(covariances - np.swapaxes(covariances, -1, -2)), axis=(1, 2)
    )
    eigenvalues = np.linalg.eigvalsh(covariances)
    minimum_eigenvalue = eigenvalues.min(axis=1)
    condition_number = eigenvalues.max(axis=1) / minimum_eigenvalue
    diagnostics = pd.DataFrame([{
        "n_trials": len(covariances),
        "matrix_shape": str(tuple(covariances.shape[1:])),
        "estimator": config.covariance_estimator,
        "trials_centered": config.center_trials,
        "maximum_symmetry_error": float(symmetry_error.max()),
        "minimum_eigenvalue_global": float(minimum_eigenvalue.min()),
        "median_minimum_eigenvalue": float(np.median(minimum_eigenvalue)),
        "maximum_condition_number": float(condition_number.max()),
        "median_condition_number": float(np.median(condition_number)),
        "all_finite": bool(np.isfinite(covariances).all()),
        "all_symmetric_tolerance_1e_10": bool(
            np.all(symmetry_error < 1e-10)
        ),
        "all_positive_definite": bool(np.all(minimum_eigenvalue > 0.0)),
    }])
    return covariances, diagnostics


def validate_covariances(
    covariances: np.ndarray,
    diagnostics: pd.DataFrame,
    n_trials: int,
    n_channels: int,
    strict: bool,
) -> None:
    expected_shape = (n_trials, n_channels, n_channels)
    failures: list[str] = []
    if covariances.shape != expected_shape:
        failures.append(
            f"shape={covariances.shape}, expected={expected_shape}"
        )
    row = diagnostics.iloc[0]
    if not bool(row["all_finite"]):
        failures.append("non_finite_covariances")
    if not bool(row["all_symmetric_tolerance_1e_10"]):
        failures.append("non_symmetric_covariances")
    if not bool(row["all_positive_definite"]):
        failures.append("non_positive_definite_covariances")
    if strict and failures:
        raise ValueError(f"Controlli OAS falliti: {failures}")


def tangent_feature_metadata(channel_names: list[str]) -> pd.DataFrame:
    """Mappa le p(p+1)/2 coordinate tangenti alle coppie di canali."""

    row_indices, column_indices = np.triu_indices(len(channel_names))
    rows: list[dict[str, Any]] = []
    for feature_index, (row, column) in enumerate(
        zip(row_indices, column_indices)
    ):
        rows.append({
            "feature_index": feature_index,
            "feature_name": (
                f"variance_{channel_names[row]}"
                if row == column
                else f"covariance_{channel_names[row]}__{channel_names[column]}"
            ),
            "channel_a_index": int(row),
            "channel_b_index": int(column),
            "channel_a": channel_names[row],
            "channel_b": channel_names[column],
            "diagonal": bool(row == column),
            "vectorization_weight": 1.0 if row == column else float(np.sqrt(2.0)),
            "interpretation_warning": (
                "predictive tangent-space coordinate; not causal connectivity"
            ),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# MODELLI E GRIGLIE DI IPERPARAMETRI
# ----------------------------------------------------------------------

def candidate_configurations(model_name: str) -> list[dict[str, Any]]:
    """Griglie piccole dichiarate prima di osservare gli outer test."""

    if model_name == "mdm":
        return [{"metric": "riemann"}]
    if model_name == "ts_lda":
        return [
            {"shrinkage": "auto"},
            {"shrinkage": 0.1},
            {"shrinkage": 0.5},
        ]
    if model_name == "ts_lr":
        return [{"C": value} for value in [0.1, 1.0, 10.0]]
    if model_name == "ts_xgboost":
        return [
            {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.05},
            {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03},
            {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.03},
        ]
    raise ValueError(f"Modello non supportato: {model_name}.")


def build_mdm(
    parameters: dict[str, Any], args: argparse.Namespace
):
    """Costruisce MDM, che apprenderà una media SPD per classe."""

    return MDM(metric=parameters["metric"], n_jobs=args.n_jobs)


def build_tangent_classifier(
    model_name: str,
    parameters: dict[str, Any],
    n_classes: int,
    args: argparse.Namespace,
):
    """Costruisce il classificatore downstream sulle coordinate tangenti."""

    if model_name == "ts_lda":
        return Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LinearDiscriminantAnalysis(
                    solver="lsqr", shrinkage=parameters["shrinkage"]
                ),
            ),
        ])
    if model_name == "ts_lr":
        return Pipeline([
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    penalty="l2",
                    C=float(parameters["C"]),
                    solver="lbfgs",
                    max_iter=3000,
                    random_state=args.seed,
                ),
            ),
        ])
    if model_name == "ts_xgboost":
        if not XGBOOST_AVAILABLE:
            raise ImportError("TS-XGBoost richiesto ma xgboost non installato.")
        return XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            num_class=n_classes,
            tree_method="hist",
            device=args.device,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            reg_alpha=0.0,
            random_state=args.seed,
            n_jobs=args.n_jobs,
            verbosity=0,
            **parameters,
        )
    raise ValueError(f"Classificatore tangent-space non supportato: {model_name}.")


def fit_tangent_classifier(
    model_name: str,
    parameters: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    args: argparse.Namespace,
) -> tuple[Any, str]:
    """Fit del decision model e controllo della convergenza/device."""

    model = build_tangent_classifier(
        model_name, parameters, n_classes, args
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X_train, y_train)
    convergence = [
        item for item in caught
        if issubclass(item.category, ConvergenceWarning)
    ]
    if args.strict and convergence:
        raise RuntimeError(
            f"{model_name} non converge: {convergence[0].message}"
        )

    device = "cpu"
    if model_name == "ts_xgboost":
        try:
            booster_config = json.loads(model.get_booster().save_config())
            device = str(
                booster_config["learner"]["generic_param"]["device"]
            )
        except (KeyError, TypeError, ValueError):
            device = "unknown"
        if args.device == "cuda" and not device.startswith("cuda"):
            raise RuntimeError(
                f"TS-XGBoost richiesto su CUDA ma dichiara device={device}."
            )
    return model, device


def fit_tangent_space(
    covariances: np.ndarray,
    train_indices: np.ndarray,
    config: RiemannianConfig,
) -> tuple[Any, np.ndarray]:
    """Fit del riferimento G esclusivamente sulle covarianze di training."""

    tangent = TangentSpace(
        metric=config.metric,
        tsupdate=config.tangent_space_update_on_test,
    )
    train_features = np.asarray(
        tangent.fit_transform(covariances[train_indices]), dtype=np.float64
    )
    return tangent, train_features


def transform_tangent_space(
    tangent: Any,
    covariances: np.ndarray,
    indices: np.ndarray,
) -> np.ndarray:
    """Applica il riferimento train-fitted senza aggiornarlo sul test."""

    return np.asarray(tangent.transform(covariances[indices]), dtype=np.float64)


def aligned_probabilities(
    model: Any,
    X: np.ndarray,
    n_classes: int,
    model_name: str,
) -> tuple[np.ndarray, str]:
    """
    Restituisce probabilità nell'ordine canonico 0..3.

    PyRiemann MDM espone predict_proba in versioni recenti. Come fallback,
    viene applicata una softmax alle distanze negative al quadrato, coerente
    con la trasformazione usata da PyRiemann; in entrambi i casi le
    probabilità MDM sono score di confidenza non calibrati clinicamente.
    """

    probability_source = "predict_proba"
    if hasattr(model, "predict_proba"):
        raw = np.asarray(model.predict_proba(X), dtype=float)
    elif model_name == "mdm" and hasattr(model, "transform"):
        distances = np.asarray(model.transform(X), dtype=float)
        logits = -(distances ** 2)
        logits -= logits.max(axis=1, keepdims=True)
        raw = np.exp(logits)
        raw /= raw.sum(axis=1, keepdims=True)
        probability_source = "softmax_negative_squared_riemannian_distances"
    else:
        raise AttributeError(f"{model_name} non produce probabilità.")

    classes = np.asarray(model.classes_, dtype=int)
    aligned = np.zeros((len(X), n_classes), dtype=float)
    aligned[:, classes] = raw
    row_sum = aligned.sum(axis=1, keepdims=True)
    if np.any(row_sum <= 0) or not np.isfinite(aligned).all():
        raise FloatingPointError("Probabilità non finite o non normalizzabili.")
    return aligned / row_sum, probability_source


# ----------------------------------------------------------------------
# NESTED MODEL SELECTION
# ----------------------------------------------------------------------

def select_hyperparameters(
    covariances: np.ndarray,
    data: dict[str, Any],
    unit: dict[str, Any],
    models: list[str],
    config: RiemannianConfig,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    """Rifitta MDM/Tangent Space e classificatori in ogni inner fold."""

    y = data["y"]
    n_classes = len(data["class_names"])
    candidates = {
        model_name: candidate_configurations(model_name)
        for model_name in models
    }
    tangent_models = [name for name in models if name != "mdm"]
    records: list[dict[str, Any]] = []

    for inner_fold, (train, validation) in enumerate(
        unit["inner_splits"], start=1
    ):
        tangent = None
        X_train_tangent = None
        X_validation_tangent = None
        if tangent_models:
            tangent, X_train_tangent = fit_tangent_space(
                covariances, train, config
            )
            X_validation_tangent = transform_tangent_space(
                tangent, covariances, validation
            )

        for model_name in models:
            for candidate_order, parameters in enumerate(
                candidates[model_name], start=1
            ):
                if model_name == "mdm":
                    model = build_mdm(parameters, args)
                    model.fit(covariances[train], y[train])
                    prediction = model.predict(
                        covariances[validation]
                    ).astype(int)
                    device = "cpu"
                else:
                    model, device = fit_tangent_classifier(
                        model_name,
                        parameters,
                        X_train_tangent,
                        y[train],
                        n_classes,
                        args,
                    )
                    prediction = model.predict(
                        X_validation_tangent
                    ).astype(int)
                records.append({
                    "unit_id": unit["unit_id"],
                    "outer_fold": unit["outer_fold"],
                    "held_out_subject": unit["held_out_subject"],
                    "inner_fold": inner_fold,
                    "inner_grouping": unit["inner_grouping"],
                    "model": model_name,
                    "candidate_id": f"candidate_{candidate_order:02d}",
                    "candidate_order": candidate_order,
                    "candidate_parameters": json.dumps(
                        parameters, sort_keys=True
                    ),
                    "n_train": len(train),
                    "n_validation": len(validation),
                    "accuracy": accuracy_score(y[validation], prediction),
                    "macro_f1": f1_score(
                        y[validation], prediction, average="macro"
                    ),
                    "device": device,
                    "outer_test_accessed": False,
                })
        del tangent, X_train_tangent, X_validation_tangent

    validation = pd.DataFrame(records)
    validation["selected_for_outer_refit"] = False
    selected: dict[str, dict[str, Any]] = {}
    selection_rows: list[dict[str, Any]] = []
    for model_name in models:
        subset = validation.loc[validation["model"] == model_name]
        summary = (
            subset.groupby(
                ["candidate_id", "candidate_order", "candidate_parameters"],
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
        parameters = json.loads(best["candidate_parameters"])
        selected[model_name] = parameters
        selection_rows.append({
            "unit_id": unit["unit_id"],
            "outer_fold": unit["outer_fold"],
            "held_out_subject": unit["held_out_subject"],
            "model": model_name,
            "selection_metric": SELECTION_METRIC,
            "selected_candidate_id": best["candidate_id"],
            "selected_parameters": json.dumps(parameters, sort_keys=True),
            "validation_mean": float(best["mean"]),
            "validation_std": float(best["std"]),
            "n_inner_folds": len(unit["inner_splits"]),
        })
        mask = (
            (validation["model"] == model_name)
            & (validation["candidate_id"] == best["candidate_id"])
        )
        validation.loc[mask, "selected_for_outer_refit"] = True
    return selected, validation, pd.DataFrame(selection_rows)


# ----------------------------------------------------------------------
# METRICHE, CALIBRAZIONE E PREDIZIONI
# ----------------------------------------------------------------------

def expected_calibration_error(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probability: np.ndarray,
    n_bins: int,
) -> tuple[float, pd.DataFrame]:
    confidence = probability.max(axis=1)
    correct = (y_true == y_pred).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    ece = 0.0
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
            ece += count / len(y_true) * abs(
                empirical_accuracy - mean_confidence
            )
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
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
        "kappa": float(cohen_kappa_score(y_true, y_pred)),
        "macro_ovr_roc_auc": float(auc_value),
        "log_loss": float(
            log_loss(y_true, probability, labels=np.arange(n_classes))
        ),
        "multiclass_brier": float(
            np.mean(np.sum((probability - one_hot) ** 2, axis=1))
        ),
        "ece": ece,
    }, bins


def predictions_frame(
    data: dict[str, Any],
    indices: np.ndarray,
    prediction: np.ndarray,
    probability: np.ndarray,
    protocol: str,
    model_name: str,
    unit: dict[str, Any],
    probability_source: str,
) -> pd.DataFrame:
    y_true = data["y"][indices]
    frame = pd.DataFrame({
        "protocol": protocol,
        "model": model_name,
        "unit_id": unit["unit_id"],
        "outer_fold": unit["outer_fold"],
        "held_out_subject": unit["held_out_subject"],
        "canonical_trial_index": indices,
        "source_row_index": data["source_row_index"][indices],
        "subject": data["subject_ids"][indices],
        "session": data["session_ids"][indices],
        "run": data["run_ids"][indices],
        "y_true": y_true,
        "y_pred": prediction,
        "true_label": [data["class_names"][value] for value in y_true],
        "predicted_label": [data["class_names"][value] for value in prediction],
        "true_command": [data["command_names"][value] for value in y_true],
        "predicted_command": [
            data["command_names"][value] for value in prediction
        ],
        "confidence": probability.max(axis=1),
        "probability_source": probability_source,
        "correct": y_true == prediction,
    })
    for class_index, class_name in enumerate(data["class_names"]):
        frame[f"prob_{class_name}"] = probability[:, class_index]
    return frame


def metrics_by_subject(
    predictions: pd.DataFrame,
    class_names: list[str],
    calibration_bins: int,
) -> pd.DataFrame:
    probability_columns = [f"prob_{name}" for name in class_names]
    rows: list[dict[str, Any]] = []
    for subject, subset in predictions.groupby("subject", sort=True):
        metrics, _ = compute_metrics(
            subset["y_true"].to_numpy(dtype=int),
            subset["y_pred"].to_numpy(dtype=int),
            subset[probability_columns].to_numpy(dtype=float),
            len(class_names),
            calibration_bins,
        )
        rows.append({"subject": int(subject), **metrics})
    return pd.DataFrame(rows)


def bootstrap_subject_summary(
    subject_metrics: pd.DataFrame,
    iterations: int,
    seed: int,
) -> pd.DataFrame:
    """Bootstrap con soggetto, non trial, come unità indipendente."""

    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for metric in METRIC_COLUMNS:
        values = subject_metrics[metric].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if not len(values):
            continue
        samples = np.empty(iterations, dtype=float)
        for index in range(iterations):
            samples[index] = rng.choice(
                values, size=len(values), replace=True
            ).mean()
        rows.append({
            "metric": metric,
            "bootstrap_unit": "subject",
            "n_subjects": len(values),
            "subject_mean": float(values.mean()),
            "subject_std": float(
                values.std(ddof=1) if len(values) > 1 else 0.0
            ),
            "ci95_low": float(np.quantile(samples, 0.025)),
            "ci95_high": float(np.quantile(samples, 0.975)),
        })
    return pd.DataFrame(rows)


def classification_report_frame(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    precision, recall, f1_values, support = precision_recall_fscore_support(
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
        "f1": f1_values,
        "support": support,
    })


# ----------------------------------------------------------------------
# FEATURE IMPORTANCE TANGENT-SPACE
# ----------------------------------------------------------------------

def classifier_importance(
    model: Any,
    model_name: str,
) -> np.ndarray | None:
    """Estrae importanza descrittiva, non evidenza neurofisiologica causale."""

    estimator = (
        model.named_steps["classifier"]
        if isinstance(model, Pipeline)
        else model
    )
    if hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float)
        if coefficients.ndim == 1:
            coefficients = coefficients[None, :]
        return np.mean(np.abs(coefficients), axis=0)
    if model_name == "ts_xgboost" and hasattr(estimator, "feature_importances_"):
        return np.asarray(estimator.feature_importances_, dtype=float)
    return None


def feature_importance_rows(
    importance: np.ndarray,
    metadata: pd.DataFrame,
    protocol: str,
    unit: dict[str, Any],
    model_name: str,
) -> list[dict[str, Any]]:
    if len(importance) != len(metadata):
        raise ValueError(
            f"Feature importance {len(importance)} != metadata {len(metadata)}."
        )
    rows: list[dict[str, Any]] = []
    for row, value in zip(metadata.to_dict(orient="records"), importance):
        rows.append({
            "protocol": protocol,
            "unit_id": unit["unit_id"],
            "outer_fold": unit["outer_fold"],
            "held_out_subject": unit["held_out_subject"],
            "model": model_name,
            **row,
            "importance": float(value),
        })
    return rows


# ----------------------------------------------------------------------
# FIGURE REPORT-READY
# ----------------------------------------------------------------------

def create_model_figures(
    predictions: pd.DataFrame,
    subject_metrics: pd.DataFrame,
    class_report: pd.DataFrame,
    validation: pd.DataFrame,
    class_names: list[str],
    directory: Path,
    args: argparse.Namespace,
) -> tuple[list[Path], pd.DataFrame]:
    paths: list[Path] = []
    y_true = predictions["y_true"].to_numpy(dtype=int)
    y_pred = predictions["y_pred"].to_numpy(dtype=int)
    probability = predictions[
        [f"prob_{name}" for name in class_names]
    ].to_numpy(dtype=float)

    counts = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    normalized = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    for matrix, stem, value_format, title in [
        (counts, "confusion_matrix_counts", "d", "Confusion matrix — counts"),
        (
            normalized,
            "confusion_matrix_normalized",
            ".2f",
            "Confusion matrix — row-normalized",
        ),
    ]:
        figure, axis = plt.subplots(figsize=(7, 6))
        image = axis.imshow(matrix, cmap="Blues", vmin=0)
        maximum = matrix.max() if matrix.size else 0
        for row in range(len(class_names)):
            for column in range(len(class_names)):
                axis.text(
                    column,
                    row,
                    format(matrix[row, column], value_format),
                    ha="center",
                    va="center",
                    color=(
                        "white"
                        if maximum and matrix[row, column] > maximum / 2
                        else "black"
                    ),
                )
        axis.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
        axis.set_yticks(range(len(class_names)), class_names)
        axis.set_xlabel("Predicted class")
        axis.set_ylabel("True class")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046)
        figure.tight_layout()
        paths.extend(save_figure_pair(figure, directory, stem, args.figure_dpi))

    one_hot = label_binarize(y_true, classes=np.arange(len(class_names)))
    figure, axis = plt.subplots(figsize=(8, 6))
    for class_index, class_name in enumerate(class_names):
        false_positive, true_positive, _ = roc_curve(
            one_hot[:, class_index], probability[:, class_index]
        )
        class_auc = np.trapezoid(true_positive, false_positive)
        axis.plot(
            false_positive,
            true_positive,
            label=f"{class_name} ({class_auc:.3f})",
        )
    axis.plot([0, 1], [0, 1], "--", color="grey", label="Chance")
    axis.set_xlabel("False-positive rate")
    axis.set_ylabel("True-positive rate")
    axis.set_title("One-vs-rest ROC curves")
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    paths.extend(save_figure_pair(figure, directory, "roc_curves_ovr", args.figure_dpi))

    figure, axis = plt.subplots(figsize=(10, 5.5))
    positions = np.arange(len(subject_metrics))
    width = 0.36
    axis.bar(
        positions - width / 2,
        subject_metrics["accuracy"],
        width,
        label="Accuracy",
    )
    axis.bar(
        positions + width / 2,
        subject_metrics["macro_f1"],
        width,
        label="Macro-F1",
    )
    axis.axhline(
        CHANCE_LEVEL,
        linestyle="--",
        color="#D62728",
        label="Chance accuracy",
    )
    axis.set_xticks(positions, subject_metrics["subject"].astype(str))
    axis.set_ylim(0, 1)
    axis.set_xlabel("Subject")
    axis.set_ylabel("Score")
    axis.set_title("Performance by subject")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    paths.extend(save_figure_pair(figure, directory, "performance_by_subject", args.figure_dpi))

    figure, axis = plt.subplots(figsize=(9, 5.5))
    positions = np.arange(len(class_report))
    width = 0.25
    for offset, metric in enumerate(["precision", "recall", "f1"]):
        axis.bar(
            positions + (offset - 1) * width,
            class_report[metric],
            width,
            label=metric.capitalize(),
        )
    axis.set_xticks(
        positions,
        class_report["class_name"],
        rotation=25,
        ha="right",
    )
    axis.set_ylim(0, 1)
    axis.set_ylabel("Score")
    axis.set_title("Class-wise performance")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    paths.extend(save_figure_pair(figure, directory, "classwise_metrics", args.figure_dpi))

    _, calibration = expected_calibration_error(
        y_true, y_pred, probability, args.calibration_bins
    )
    nonempty = calibration.loc[calibration["count"] > 0]
    figure, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], "--", color="grey", label="Perfect calibration")
    axis.plot(
        nonempty["mean_confidence"],
        nonempty["empirical_accuracy"],
        marker="o",
        label="Model",
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xlabel("Mean confidence")
    axis.set_ylabel("Empirical accuracy")
    axis.set_title("Top-label reliability diagram")
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    paths.extend(save_figure_pair(figure, directory, "reliability_diagram", args.figure_dpi))

    figure, axis = plt.subplots(figsize=(8, 5))
    correct = predictions.loc[predictions["correct"], "confidence"]
    wrong = predictions.loc[~predictions["correct"], "confidence"]
    bins = np.linspace(0, 1, 21)
    axis.hist(correct, bins=bins, alpha=0.65, label="Correct", density=True)
    axis.hist(wrong, bins=bins, alpha=0.65, label="Incorrect", density=True)
    axis.set_xlabel("Top-class confidence")
    axis.set_ylabel("Density")
    axis.set_title("Confidence distribution")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    paths.extend(save_figure_pair(figure, directory, "confidence_distribution", args.figure_dpi))

    if not validation.empty:
        summary = (
            validation.groupby(["model", "candidate_id"], as_index=False)["macro_f1"]
            .mean()
        )
        pivot = summary.pivot(
            index="model", columns="candidate_id", values="macro_f1"
        )
        figure, axis = plt.subplots(figsize=(8, 4.5))
        image = axis.imshow(pivot.to_numpy(), cmap="viridis", vmin=0, vmax=1)
        for row in range(len(pivot.index)):
            for column in range(len(pivot.columns)):
                value = pivot.iloc[row, column]
                axis.text(
                    column,
                    row,
                    f"{value:.3f}",
                    ha="center",
                    va="center",
                    color="white",
                )
        axis.set_xticks(range(len(pivot.columns)), pivot.columns)
        axis.set_yticks(range(len(pivot.index)), pivot.index)
        axis.set_xlabel("Candidate")
        axis.set_ylabel("Model")
        axis.set_title("Mean inner-validation macro-F1")
        figure.colorbar(image, ax=axis, label="Macro-F1")
        paths.extend(save_figure_pair(
            figure, directory, "inner_validation_scores", args.figure_dpi
        ))
    return paths, calibration


def create_tangent_importance_figure(
    importance: pd.DataFrame,
    channel_names: list[str],
    directory: Path,
    dpi: int,
) -> list[Path]:
    """Visualizza importanza predittiva media; non connettività causale."""

    if importance.empty:
        return []
    summary = (
        importance.groupby(
            [
                "feature_index", "feature_name", "channel_a_index",
                "channel_b_index", "channel_a", "channel_b", "diagonal",
            ],
            as_index=False,
        )["importance"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "mean_importance", "std": "std_importance"})
        .sort_values("mean_importance", ascending=False)
    )
    directory.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(directory.parent / "tangent_feature_importance_summary.csv", index=False)

    top = summary.head(20).sort_values("mean_importance")
    figure, axis = plt.subplots(figsize=(10, 7))
    axis.barh(top["feature_name"], top["mean_importance"], color="#4C78A8")
    axis.set_xlabel("Mean absolute coefficient / feature importance")
    axis.set_title("Top tangent-space predictive features (non-causal)")
    axis.grid(axis="x", alpha=0.25)
    paths = save_figure_pair(
        figure, directory, "top_tangent_features", dpi
    )

    matrix = np.zeros((len(channel_names), len(channel_names)), dtype=float)
    for row in summary.itertuples(index=False):
        i = int(row.channel_a_index)
        j = int(row.channel_b_index)
        matrix[i, j] = float(row.mean_importance)
        matrix[j, i] = float(row.mean_importance)
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(matrix, cmap="magma")
    axis.set_xticks(range(len(channel_names)), channel_names, rotation=90)
    axis.set_yticks(range(len(channel_names)), channel_names)
    axis.set_title("Tangent feature importance by channel pair (non-causal)")
    figure.colorbar(image, ax=axis, label="Mean importance")
    paths.extend(save_figure_pair(
        figure, directory, "tangent_channel_pair_importance", dpi
    ))
    return paths


def create_protocol_comparison(
    metrics: list[dict[str, Any]],
    directory: Path,
    dpi: int,
) -> None:
    frame = pd.DataFrame(metrics)
    frame.to_csv(directory / "model_comparison.csv", index=False)
    selected_metrics = [
        "accuracy", "balanced_accuracy", "macro_f1", "kappa",
        "macro_ovr_roc_auc",
    ]
    positions = np.arange(len(selected_metrics))
    width = 0.8 / len(frame)
    figure, axis = plt.subplots(figsize=(12, 6))
    for index, row in frame.iterrows():
        offset = (index - (len(frame) - 1) / 2) * width
        axis.bar(
            positions + offset,
            [row[column] for column in selected_metrics],
            width,
            label=row["model"],
        )
    axis.axhline(
        CHANCE_LEVEL,
        linestyle="--",
        color="#D62728",
        label="Chance accuracy",
    )
    axis.set_xticks(
        positions,
        ["Accuracy", "Balanced accuracy", "Macro-F1", "Kappa", "Macro OvR AUC"],
        rotation=25,
        ha="right",
    )
    axis.set_ylim(-0.05, 1)
    axis.set_ylabel("Score")
    axis.set_title("Riemannian model comparison")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    save_figure_pair(figure, directory / "figures", "model_comparison", dpi)


# ----------------------------------------------------------------------
# ESECUZIONE OUTER DEL PROTOCOLLO
# ----------------------------------------------------------------------

def run_protocol(
    protocol: str,
    units: list[dict[str, Any]],
    covariances: np.ndarray,
    covariance_diagnostics: pd.DataFrame,
    tangent_metadata: pd.DataFrame,
    data: dict[str, Any],
    config: RiemannianConfig,
    data_path: Path,
    loso_dir: Path,
    input_checks: pd.DataFrame,
    output_dir: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Esegue nested validation, refit e outer test per tutte le unità."""

    protocol_dir = output_dir / protocol
    preflight_directory(protocol_dir, args.overwrite)
    shared_dir = protocol_dir / "riemannian_representation"
    shared_dir.mkdir(parents=True, exist_ok=True)
    input_checks.to_csv(protocol_dir / "input_validation_checks.csv", index=False)
    covariance_diagnostics.to_csv(
        shared_dir / "oas_covariance_diagnostics.csv", index=False
    )
    tangent_metadata.to_csv(
        shared_dir / "tangent_feature_metadata.csv", index=False
    )

    prediction_frames = {name: [] for name in args.models}
    metric_rows = {name: [] for name in args.models}
    validation_frames = {name: [] for name in args.models}
    selection_frames = {name: [] for name in args.models}
    importance_rows = {name: [] for name in args.models if name != "mdm"}

    print_header(f"{protocol.upper()} | RIEMANNIAN MODEL ABLATION")
    print(f"Evaluation units: {len(units)}")
    print(f"Models:           {args.models}")
    print(f"Covariance:       {config.covariance_estimator.upper()}")
    print(f"Metric:           {config.metric}")
    print(f"Tangent features: {len(tangent_metadata)}")

    for unit_number, unit in enumerate(units, start=1):
        validate_unit(unit, args.strict)
        print(
            f"Unit {unit_number}/{len(units)}: {unit['unit_id']} | "
            f"train={len(unit['train_indices'])} "
            f"test={len(unit['test_indices'])} "
            f"inner={len(unit['inner_splits'])}"
        )
        selected, validation, selection = select_hyperparameters(
            covariances, data, unit, args.models, config, args
        )

        tangent_models = [name for name in args.models if name != "mdm"]
        tangent = None
        X_train_tangent = None
        X_test_tangent = None
        if tangent_models:
            tangent, X_train_tangent = fit_tangent_space(
                covariances, unit["train_indices"], config
            )
            X_test_tangent = transform_tangent_space(
                tangent, covariances, unit["test_indices"]
            )
            if args.strict and X_train_tangent.shape[1] != len(tangent_metadata):
                raise ValueError(
                    f"Dimensione Tangent Space {X_train_tangent.shape[1]} "
                    f"!= attesa {len(tangent_metadata)}."
                )

        for model_name in args.models:
            if model_name == "mdm":
                model = build_mdm(selected[model_name], args)
                model.fit(
                    covariances[unit["train_indices"]],
                    data["y"][unit["train_indices"]],
                )
                test_input = covariances[unit["test_indices"]]
                device = "cpu"
            else:
                model, device = fit_tangent_classifier(
                    model_name,
                    selected[model_name],
                    X_train_tangent,
                    data["y"][unit["train_indices"]],
                    len(data["class_names"]),
                    args,
                )
                test_input = X_test_tangent

            prediction = np.asarray(model.predict(test_input), dtype=int)
            probability, probability_source = aligned_probabilities(
                model,
                test_input,
                len(data["class_names"]),
                model_name,
            )
            metrics, _ = compute_metrics(
                data["y"][unit["test_indices"]],
                prediction,
                probability,
                len(data["class_names"]),
                args.calibration_bins,
            )
            metrics.update({
                "protocol": protocol,
                "model": model_name,
                "display_name": MODEL_DISPLAY[model_name],
                "unit_id": unit["unit_id"],
                "outer_fold": unit["outer_fold"],
                "held_out_subject": unit["held_out_subject"],
                "n_train": len(unit["train_indices"]),
                "n_test": len(unit["test_indices"]),
                "device": device,
                "probability_source": probability_source,
            })
            prediction_frames[model_name].append(predictions_frame(
                data,
                unit["test_indices"],
                prediction,
                probability,
                protocol,
                model_name,
                unit,
                probability_source,
            ))
            metric_rows[model_name].append(metrics)
            validation_frames[model_name].append(
                validation.loc[validation["model"] == model_name].copy()
            )
            selection_frames[model_name].append(
                selection.loc[selection["model"] == model_name].copy()
            )

            if model_name != "mdm":
                importance = classifier_importance(model, model_name)
                if importance is not None:
                    importance_rows[model_name].extend(
                        feature_importance_rows(
                            importance,
                            tangent_metadata,
                            protocol,
                            unit,
                            model_name,
                        )
                    )

            if args.save_models:
                models_dir = protocol_dir / model_name / "models"
                models_dir.mkdir(parents=True, exist_ok=True)
                payload: dict[str, Any] = {
                    "model_name": model_name,
                    "selected_parameters": selected[model_name],
                    "covariance_estimator": config.covariance_estimator,
                    "center_trials": config.center_trials,
                    "class_names": data["class_names"],
                    "command_names": data["command_names"],
                    "channel_names": data["channel_names"],
                    "model": model,
                }
                if model_name != "mdm":
                    payload["tangent_space"] = tangent
                    payload["tangent_feature_metadata"] = tangent_metadata
                joblib.dump(payload, models_dir / f"{unit['unit_id']}.joblib")

            if model_name == "mdm" and hasattr(model, "covmeans_"):
                centroids_dir = shared_dir / "mdm_class_means"
                centroids_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    centroids_dir / f"{unit['unit_id']}_class_means.npz",
                    class_means=np.asarray(model.covmeans_),
                    classes=np.asarray(model.classes_),
                )

            print(
                f"  {model_name}: selected={selected[model_name]} | "
                f"accuracy={metrics['accuracy']:.4f} | "
                f"macro-F1={metrics['macro_f1']:.4f}"
            )
        del tangent, X_train_tangent, X_test_tangent

    expected_predictions = 5184 if protocol == "loso" else 2592
    protocol_metrics: list[dict[str, Any]] = []

    for model_name in args.models:
        model_dir = protocol_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        predictions = pd.concat(prediction_frames[model_name], ignore_index=True)
        units_table = pd.DataFrame(metric_rows[model_name])
        validation = pd.concat(validation_frames[model_name], ignore_index=True)
        selection = pd.concat(selection_frames[model_name], ignore_index=True)

        if args.strict and len(predictions) != expected_predictions:
            raise ValueError(
                f"{protocol}/{model_name}: attese {expected_predictions} "
                f"predizioni, trovate {len(predictions)}."
            )
        if args.strict and protocol == "loso":
            counts = predictions["canonical_trial_index"].value_counts()
            if len(counts) != 5184 or not (counts == 1).all():
                raise ValueError(
                    "Nel LOSO ogni trial deve apparire una sola volta negli "
                    "outer test."
                )

        probability = predictions[
            [f"prob_{name}" for name in data["class_names"]]
        ].to_numpy(dtype=float)
        overall, _ = compute_metrics(
            predictions["y_true"].to_numpy(dtype=int),
            predictions["y_pred"].to_numpy(dtype=int),
            probability,
            len(data["class_names"]),
            args.calibration_bins,
        )
        overall.update({
            "protocol": protocol,
            "model": model_name,
            "display_name": MODEL_DISPLAY[model_name],
        })
        subject_metrics = metrics_by_subject(
            predictions, data["class_names"], args.calibration_bins
        )
        bootstrap = bootstrap_subject_summary(
            subject_metrics, args.bootstrap_iterations, args.seed
        )
        class_report = classification_report_frame(
            predictions["y_true"].to_numpy(dtype=int),
            predictions["y_pred"].to_numpy(dtype=int),
            data["class_names"],
        )
        cm = confusion_matrix(
            predictions["y_true"],
            predictions["y_pred"],
            labels=np.arange(len(data["class_names"])),
        )
        normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

        predictions.to_csv(model_dir / "predictions.csv", index=False)
        units_table.to_csv(model_dir / "unit_metrics.csv", index=False)
        validation.to_csv(model_dir / "inner_validation_scores.csv", index=False)
        selection.to_csv(model_dir / "selected_hyperparameters.csv", index=False)
        subject_metrics.to_csv(model_dir / "subject_metrics.csv", index=False)
        bootstrap.to_csv(model_dir / "subject_bootstrap_summary.csv", index=False)
        class_report.to_csv(model_dir / "classification_report.csv", index=False)
        pd.DataFrame(
            cm, index=data["class_names"], columns=data["class_names"]
        ).to_csv(model_dir / "confusion_matrix_counts.csv")
        pd.DataFrame(
            normalized,
            index=data["class_names"],
            columns=data["class_names"],
        ).to_csv(model_dir / "confusion_matrix_normalized.csv")
        write_json(overall, model_dir / "overall_metrics.json")
        pd.DataFrame([overall]).to_csv(
            model_dir / "overall_metrics.csv", index=False
        )

        figure_paths, calibration = create_model_figures(
            predictions,
            subject_metrics,
            class_report,
            validation,
            data["class_names"],
            model_dir / "figures",
            args,
        )
        calibration.to_csv(model_dir / "calibration_bins.csv", index=False)

        importance_paths: list[Path] = []
        if model_name != "mdm":
            importance = pd.DataFrame(importance_rows[model_name])
            importance.to_csv(
                model_dir / "outer_tangent_feature_importance.csv", index=False
            )
            importance_paths = create_tangent_importance_figure(
                importance,
                data["channel_names"],
                model_dir / "figures",
                args.figure_dpi,
            )

        script_path = Path(__file__).resolve()
        manifest: dict[str, Any] = {
            "schema_version": "1.0",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "leakage_safe_riemannian_mi_baseline",
            "protocol": {
                "name": protocol,
                "outer_test_used_for_model_selection": False,
                "interpretation": {
                    "cross_session": (
                        "train 0train; test 1test; same subjects in both"
                    ),
                    "subjectwise_cross_session": (
                        "one model per subject; train 0train; test 1test"
                    ),
                    "loso": (
                        "nested subject-independent evaluation; one unseen "
                        "subject per outer fold"
                    ),
                }[protocol],
            },
            "representation": {
                **asdict(config),
                "centered_covariance_formula": (
                    "S=(1/(T-1))*(X-mean(X))*(X-mean(X))^T"
                ),
                "oas_formula": (
                    "C=(1-lambda)*S+lambda*(trace(S)/p)*I"
                ),
                "riemannian_distance": (
                    "d_R(C1,C2)=||log(C1^(-1/2) C2 C1^(-1/2))||_F"
                ),
                "tangent_dimension": len(tangent_metadata),
                "global_covariance_precompute_is_safe_because": (
                    "centering and OAS are applied independently per trial; "
                    "no statistic is estimated across trials"
                ),
                "interpretation_warning": (
                    "tangent coefficients and covariance entries describe "
                    "model behavior; they are not causal brain connectivity"
                ),
            },
            "model": {
                "name": model_name,
                "display_name": MODEL_DISPLAY[model_name],
                "role": (
                    "primary_riemannian_baseline"
                    if model_name in {"mdm", "ts_lr"}
                    else "secondary_classifier_ablation"
                ),
                "candidate_configurations": candidate_configurations(model_name),
                "selection_metric": SELECTION_METRIC,
                "observed_outer_devices": sorted(
                    str(value)
                    for value in units_table["device"].dropna().unique()
                ),
                "probability_sources": sorted(
                    str(value)
                    for value in units_table[
                        "probability_source"
                    ].dropna().unique()
                ),
                "confidence_note": (
                    "model confidence is not clinical calibration; reject "
                    "thresholds must be selected on validation data"
                ),
            },
            "source": {
                "canonical_dataset": str(data_path),
                "canonical_dataset_sha256": args.data_sha256,
                "loso_directory": str(loso_dir) if protocol == "loso" else None,
                "shape": list(data["X"].shape),
                "class_names": data["class_names"],
                "command_names": data["command_names"],
                "channel_names": data["channel_names"],
            },
            "results": {
                "overall_metrics": overall,
                "bootstrap_unit": "subject",
                "figure_files": [
                    str(path.relative_to(model_dir))
                    for path in figure_paths + importance_paths
                ],
            },
            "execution": {
                "command": sys.argv,
                "seed": args.seed,
                "strict": args.strict,
                "hostname": platform.node(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "python": sys.version,
                "platform": platform.platform(),
                "packages": {
                    package: package_version(package)
                    for package in [
                        "numpy", "pandas", "scipy", "matplotlib",
                        "pyriemann", "scikit-learn", "xgboost", "joblib",
                    ]
                },
                "git": git_provenance(script_path.parent),
                "script": script_path.name,
                "script_sha256": sha256_file(script_path),
            },
        }
        artifact_files = sorted(
            [
                path for path in model_dir.rglob("*")
                if path.is_file() and path.name != "run_manifest.json"
            ]
            + [path for path in shared_dir.rglob("*") if path.is_file()]
        )
        manifest["artifact_sha256"] = {
            str(path.relative_to(protocol_dir)): sha256_file(path)
            for path in artifact_files
        }
        write_json(manifest, model_dir / "run_manifest.json")
        protocol_metrics.append(overall)

        print(
            f"Completed {protocol}/{model_name}: "
            f"accuracy={overall['accuracy']:.4f}, "
            f"macro-F1={overall['macro_f1']:.4f}, "
            f"kappa={overall['kappa']:.4f}, "
            f"macro-AUC={overall['macro_ovr_roc_auc']:.4f}"
        )

    create_protocol_comparison(
        protocol_metrics, protocol_dir, args.figure_dpi
    )
    return protocol_metrics


# ----------------------------------------------------------------------
# DEVICE E MAIN
# ----------------------------------------------------------------------

def validate_device(args: argparse.Namespace) -> dict[str, Any]:
    """Verifica dipendenze e backend richiesti prima del calcolo costoso."""

    if not PYRIEMANN_AVAILABLE:
        raise ImportError(
            "pyriemann è richiesto. Attivare l'ambiente ssvep-research/eeg-mi."
        )
    if "ts_xgboost" in args.models and not XGBOOST_AVAILABLE:
        raise ImportError("TS-XGBoost selezionato ma xgboost non installato.")

    info: dict[str, Any] = {
        "covariance_device": "cpu",
        "mdm_device": "cpu",
        "tangent_space_device": "cpu",
        "lda_device": "cpu",
        "logistic_regression_device": "cpu",
        "requested_xgboost_device": args.device,
        "pyriemann_version": package_version("pyriemann"),
        "xgboost_version": package_version("xgboost"),
    }
    if args.device == "cuda" and "ts_xgboost" in args.models:
        build_info = xgb.build_info()
        if not bool(build_info.get("USE_CUDA", False)):
            raise RuntimeError("La build XGBoost installata non include CUDA.")
        try:
            gpu_name = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=name",
                    "--format=csv,noheader",
                ],
                text=True,
                stderr=subprocess.STDOUT,
            ).strip().splitlines()[0]
        except (OSError, subprocess.CalledProcessError, IndexError) as error:
            raise RuntimeError(
                "--device cuda richiesto ma nessuna GPU NVIDIA è visibile. "
                "Eseguire dentro una allocazione Slurm GPU."
            ) from error
        info.update({
            "xgboost_build_info": build_info,
            "gpu_name": gpu_name,
        })
    return info


def main() -> None:
    """Esegue tutti i protocolli senza usare gli outer test nel tuning."""

    args = parse_args()
    started = time.time()
    np.random.seed(args.seed)

    data_path = args.data_path.resolve()
    loso_dir = args.loso_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print_header("MI RIEMANNIAN BASELINES — LEAKAGE-SAFE EVALUATION")
    print(f"Canonical input: {data_path}")
    print(f"LOSO splits:     {loso_dir}")
    print(f"Output:          {output_dir}")
    print(f"Protocol:        {args.protocol}")
    print(f"Models:          {args.models}")
    print(f"Seed:            {args.seed}")
    print(f"Strict mode:     {args.strict}")

    compute = validate_device(args)
    print("Riemannian scope: CPU")
    print(f"XGBoost device:  {args.device}")
    if compute.get("gpu_name"):
        print(f"GPU:             {compute['gpu_name']}")

    data = load_canonical_dataset(data_path)
    input_checks = validate_canonical_dataset(data, args.strict)
    args.data_sha256 = sha256_file(data_path)
    config = RiemannianConfig(seed=args.seed)

    tangent_metadata = tangent_feature_metadata(data["channel_names"])
    print(f"Input shape:      {data['X'].shape}")
    print(f"Covariance shape: ({len(data['channel_names'])}, {len(data['channel_names'])})")
    print(f"Tangent features: {len(tangent_metadata)}")

    print_header("PRECOMPUTE CENTERED OAS COVARIANCES PER TRIAL")
    covariances, covariance_diagnostics = precompute_oas_covariances(
        data["X"], config
    )
    validate_covariances(
        covariances,
        covariance_diagnostics,
        len(data["X"]),
        len(data["channel_names"]),
        args.strict,
    )
    print(covariance_diagnostics.to_string(index=False))

    all_summary: list[dict[str, Any]] = []
    for protocol in requested_protocols(args.protocol):
        if protocol == "cross_session":
            units = cross_session_units(
                data, args.cross_session_cv_splits, args.seed
            )
        elif protocol == "subjectwise_cross_session":
            units = subjectwise_cross_session_units(
                data, args.seed, args.strict
            )
        elif protocol == "loso":
            units = loso_units(data, loso_dir, args.strict)
        else:
            raise ValueError(f"Protocollo non supportato: {protocol}.")

        all_summary.extend(run_protocol(
            protocol,
            units,
            covariances,
            covariance_diagnostics,
            tangent_metadata,
            data,
            config,
            data_path,
            loso_dir,
            input_checks,
            output_dir,
            args,
        ))

    summary = pd.DataFrame(all_summary)
    summary.to_csv(
        output_dir / "global_protocol_model_summary.csv", index=False
    )
    write_json(
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "compute": compute,
            "results": all_summary,
        },
        output_dir / "global_summary.json",
    )

    print_header("RIEMANNIAN PIPELINE COMPLETATA")
    print(f"Results: {output_dir}")
    print(f"Runtime: {time.time() - started:.1f} s")
    print(
        "Interpretation reminder: cross-session pooled, subject-wise "
        "cross-session e unseen-subject LOSO rispondono a domande differenti. "
        "Non confrontare i loro point estimate come se fossero lo stesso test."
    )


if __name__ == "__main__":
    main()
