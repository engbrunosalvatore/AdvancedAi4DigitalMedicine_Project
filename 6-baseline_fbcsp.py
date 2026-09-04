#!/usr/bin/env python3

# ======================================================================
# 6 - FBCSP MOTOR IMAGERY: CROSS-SESSION, SUBJECT-WISE E NESTED LOSO
# ======================================================================
# Progetto:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# SCOPO
# -----
# Questo script implementa una rappresentazione EEG-specifica per il ramo
# Motor Imagery di BNCI2014_001:
#
#   epoca 8-30 Hz -> filter bank -> CSP -> mutual information -> classificatore
#
# I classificatori confrontati sulla STESSA rappresentazione FBCSP sono:
#
# 1. Linear Discriminant Analysis (LDA);
# 2. Logistic Regression multinomiale;
# 3. XGBoost.
#
# PROTOCOLLI
# ----------
# 1. cross-session:
#    train finale su 0train e test held-out su 1test; gli stessi nove
#    soggetti compaiono in entrambe le sessioni. Il tuning interno usa fold
#    raggruppati per soggetto e non accede mai a 1test.
#
# 2. subjectwise-cross-session:
#    un modello separato per soggetto; train sulla sua 0train e test sulla
#    sua 1test. Il tuning interno usa i run della sola sessione 0train come
#    gruppi. Questo protocollo misura adattamento subject-specific.
#
# 3. nested LOSO:
#    nove outer fold, ciascuna con un soggetto completamente escluso. Le otto
#    inner fold prodotte dal codice 4b selezionano gli iperparametri usando
#    soltanto gli otto soggetti dell'outer train.
#
# CONTROLLO DEL LEAKAGE
# --------------------
# - Il filter bank è una trasformazione fissa applicata trial per trial e può
#   essere calcolato una sola volta senza mescolare informazioni tra trial.
# - CSP, mutual-information feature selection e scaler dei classificatori
#   vengono fitted nuovamente sul training di OGNI inner/outer fold.
# - Gli outer test non partecipano a preprocessing, feature selection o
#   scelta degli iperparametri.
# - La configurazione della rappresentazione (bande, componenti CSP e numero
#   di feature) è fissata a priori; non viene scelta sul test.
#
# OUTPUT PRINCIPALI
# -----------------
# Per ogni protocollo e classificatore vengono salvati:
# - predizioni trial-level tracciabili all'artefatto canonico;
# - metriche aggregate, per unità e per soggetto;
# - intervalli bootstrap 95% con soggetto come unità di ricampionamento;
# - validation score e iperparametri selezionati;
# - confusion matrix, ROC, reliability, class metrics e grafici subject-level;
# - frequenze di selezione MI per banda/componente e pattern CSP train-fitted;
# - manifest con configurazione, versioni, hash, comando e provenance Git.
#
# ESECUZIONE COMPLETA
# -------------------
# python 6-baseline_fbcsp.py \
#   --data-path results_new/preprocessing/bnci2014_001/bciciv2a_canonical_epochs_8_30.npz \
#   --loso-dir results_new/preprocessing/bnci2014_001/loso \
#   --output-dir results_new/mi/fbcsp_complete_seed42 \
#   --protocol all \
#   --classifiers all \
#   --device cpu \
#   --strict
#
# NOTA SUL DEVICE
# ---------------
# Filtering, CSP, mutual information, LDA e Logistic Regression sono CPU.
# --device cuda riguarda soltanto XGBoost. Con 12 feature il vantaggio GPU è
# limitato: una CPU multi-core è normalmente la scelta più efficiente.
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
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import joblib
import matplotlib

# Backend non interattivo per i nodi del cluster.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mne import set_log_level
from mne.decoding import CSP
from scipy.signal import butter, sosfiltfilt
from sklearn.base import clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, mutual_info_classif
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
    import xgboost as xgb
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    xgb = None
    XGBClassifier = None
    XGBOOST_AVAILABLE = False


# ----------------------------------------------------------------------
# COSTANTI DI PROGETTO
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
DEFAULT_OUTPUT_DIR = Path("results_new") / "mi" / "fbcsp"

CLASSIFIER_CHOICES = ["lda", "logistic_regression", "xgboost"]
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
class FBCSPConfig:
    """Configurazione fissata a priori della rappresentazione FBCSP."""

    sfreq_hz: float = 250.0
    bands: tuple[tuple[float, float], ...] = (
        (8.0, 12.0),
        (12.0, 16.0),
        (16.0, 20.0),
        (20.0, 24.0),
        (24.0, 28.0),
        (28.0, 30.0),
    )
    n_csp_components: int = 4
    k_features: int = 12
    filter_order: int = 4
    csp_reg: str | None = None
    seed: int = 42


# ----------------------------------------------------------------------
# ARGOMENTI
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Legge e normalizza la configurazione sperimentale."""

    parser = argparse.ArgumentParser(
        description=(
            "FBCSP leakage-safe per MI: cross-session, subject-wise "
            "cross-session e nested LOSO."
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
        help=f"Split nested LOSO del codice 4b (default: {DEFAULT_LOSO_DIR}).",
    )
    parser.add_argument(
        "--output-dir", "--output_dir",
        dest="output_dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory dei risultati (default: {DEFAULT_OUTPUT_DIR}).",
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
        "--classifiers",
        nargs="+",
        default=["all"],
        help="all oppure uno o più tra lda logistic_regression xgboost.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device del solo XGBoost; FBCSP, LDA e LR restano su CPU.",
    )
    parser.add_argument(
        "--n-csp-components", "--n_csp_components",
        dest="n_csp_components",
        type=int,
        default=4,
        help="Componenti CSP per banda, fissate prima dell'esperimento.",
    )
    parser.add_argument(
        "--k-features", "--k_features",
        dest="k_features",
        type=int,
        default=12,
        help="Feature FBCSP selezionate via MI dentro ogni training fold.",
    )
    parser.add_argument(
        "--filter-order", "--filter_order",
        dest="filter_order",
        type=int,
        default=4,
        help="Ordine dei filtri Butterworth SOS.",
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
        help="Iterazioni bootstrap subject-level.",
    )
    parser.add_argument(
        "--calibration-bins",
        type=int,
        default=10,
        help="Bin del reliability diagram top-label.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=8,
        help="Thread CPU per i classificatori che li supportano.",
    )
    parser.add_argument("--seed", "--random_state", type=int, default=42)
    parser.add_argument("--figure-dpi", type=int, default=300)
    parser.add_argument("--save-models", "--save_models", action="store_true")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Interrompe l'esecuzione quando un controllo metodologico fallisce.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sostituisce soltanto le directory dei protocolli richiesti.",
    )
    args = parser.parse_args()
    args.classifiers = normalize_classifiers(args.classifiers)
    if args.n_csp_components < 1:
        parser.error("--n-csp-components deve essere >= 1.")
    if args.k_features < 1:
        parser.error("--k-features deve essere >= 1.")
    if args.cross_session_cv_splits < 2:
        parser.error("--cross-session-cv-splits deve essere >= 2.")
    if args.bootstrap_iterations < 100:
        parser.error("--bootstrap-iterations deve essere >= 100.")
    return args


def normalize_classifiers(values: list[str]) -> list[str]:
    """Accetta sia argomenti separati sia la sintassi storica con virgole."""

    tokens = [
        token.strip().lower()
        for value in values
        for token in value.split(",")
        if token.strip()
    ]
    if "all" in tokens:
        tokens = CLASSIFIER_CHOICES.copy()
    unknown = sorted(set(tokens).difference(CLASSIFIER_CHOICES))
    if unknown:
        raise ValueError(f"Classificatori non validi: {unknown}.")
    if not tokens:
        raise ValueError("Selezionare almeno un classificatore.")
    return list(dict.fromkeys(tokens))


def requested_protocols(value: str) -> list[str]:
    """Converte il valore CLI nei nomi canonici delle directory."""

    if value == "all":
        return ["cross_session", "subjectwise_cross_session", "loso"]
    if value == "both":
        return ["cross_session", "loso"]
    return [value.replace("-", "_")]


# ----------------------------------------------------------------------
# UTILITÀ E PROVENANCE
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
    png = directory / f"{stem}.png"
    pdf = directory / f"{stem}.pdf"
    figure.savefig(png, dpi=dpi, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return [png, pdf]


def preflight_directory(path: Path, overwrite: bool) -> None:
    """Previene la mescolanza silenziosa tra run differenti."""

    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"La directory non è vuota: {path}. Usare un nuovo output "
                "oppure --overwrite."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------
# INPUT CANONICO E CONTROLLI
# ----------------------------------------------------------------------

def decode_strings(array: np.ndarray) -> list[str]:
    return [
        item.decode("utf-8") if isinstance(item, bytes) else str(item)
        for item in np.ravel(array)
    ]


def load_canonical_dataset(path: Path) -> dict[str, Any]:
    """Carica il singolo artefatto non standardizzato prodotto dal codice 4."""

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
            raise KeyError(f"Chiavi mancanti nell'artefatto canonico: {missing}.")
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
    """Verifica struttura, metadati e partizione cross-session."""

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

    add("shape", EXPECTED_SHAPE, X.shape, tuple(X.shape) == EXPECTED_SHAPE)
    add("finite", True, bool(np.isfinite(X).all()), bool(np.isfinite(X).all()))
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
    add("cross_session_no_overlap", 0, len(np.intersect1d(train, test)),
        len(np.intersect1d(train, test)) == 0)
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
# UNITÀ DI VALUTAZIONE E SPLIT INTERNI
# ----------------------------------------------------------------------

def grouped_inner_splits(
    indices: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_splits: int,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Crea split stratificati group-disjoint con indici globali."""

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
    """Crea nove modelli subject-specific con CV interna raggruppata per run."""

    y = data["y"]
    subjects = data["subject_ids"]
    sessions = data["session_ids"]
    run_ids = data["run_ids"]
    units: list[dict[str, Any]] = []
    for fold, subject in enumerate(np.unique(subjects), start=1):
        train = np.flatnonzero((subjects == subject) & (sessions == "0train"))
        test = np.flatnonzero((subjects == subject) & (sessions == "1test"))
        unique_runs = np.unique(run_ids[train])
        if strict and (len(train) != 288 or len(test) != 288):
            raise ValueError(
                f"Soggetto {subject}: attesi 288 train e 288 test, "
                f"trovati {len(train)} e {len(test)}."
            )
        if len(unique_runs) < 2:
            raise ValueError(
                f"Soggetto {subject}: servono almeno due run per il tuning."
            )
        inner = grouped_inner_splits(
            train, y, run_ids, len(unique_runs), seed + int(subject)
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
    """Legge e verifica i nove outer/inner split prodotti dal codice 4b."""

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
        outer_path = fold_dir / "outer_split_indices.npz"
        inner_path = fold_dir / "inner_split_indices.npz"
        with np.load(outer_path, allow_pickle=False) as outer:
            train = np.asarray(outer["train_indices"], dtype=np.int64)
            test = np.asarray(outer["test_indices"], dtype=np.int64)
        with np.load(inner_path, allow_pickle=False) as inner:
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


def validate_unit(
    unit: dict[str, Any], data: dict[str, Any], strict: bool
) -> None:
    """Controlla disgiunzione outer e assenza dell'outer test negli inner fold."""

    train = unit["train_indices"]
    test = unit["test_indices"]
    failures: list[str] = []
    if len(np.intersect1d(train, test)):
        failures.append("outer_train_test_overlap")
    train_set = set(train.tolist())
    test_set = set(test.tolist())
    for fold, (inner_train, inner_validation) in enumerate(
        unit["inner_splits"], start=1
    ):
        if set(inner_train.tolist()).intersection(inner_validation.tolist()):
            failures.append(f"inner_{fold}_train_validation_overlap")
        if not set(inner_train.tolist()).issubset(train_set):
            failures.append(f"inner_{fold}_train_outside_outer_train")
        if not set(inner_validation.tolist()).issubset(train_set):
            failures.append(f"inner_{fold}_validation_outside_outer_train")
        if test_set.intersection(inner_train.tolist()) or test_set.intersection(
            inner_validation.tolist()
        ):
            failures.append(f"inner_{fold}_contains_outer_test")
    if strict and failures:
        raise ValueError(f"{unit['unit_id']}: controlli split falliti: {failures}")


# ----------------------------------------------------------------------
# FILTER BANK E RAPPRESENTAZIONE FBCSP
# ----------------------------------------------------------------------

def precompute_filter_bank(
    X: np.ndarray, config: FBCSPConfig
) -> list[np.ndarray]:
    """
    Filtra ogni trial indipendentemente e conserva le sei bande in float32.

    I coefficienti sono fissi e non dipendono dai dati; il calcolo globale
    evita di ripetere lo stesso filtro centinaia di volte senza introdurre
    contaminazione tra trial.
    """

    filtered: list[np.ndarray] = []
    nyquist = config.sfreq_hz / 2.0
    for band_index, (low, high) in enumerate(config.bands, start=1):
        if not 0 < low < high < nyquist:
            raise ValueError(f"Banda non valida: {(low, high)}.")
        print(
            f"  Filter bank {band_index}/{len(config.bands)}: "
            f"{low:g}-{high:g} Hz"
        )
        sos = butter(
            config.filter_order,
            [low / nyquist, high / nyquist],
            btype="bandpass",
            output="sos",
        )
        band = sosfiltfilt(sos, X, axis=-1).astype(np.float32, copy=False)
        if not np.isfinite(band).all():
            raise FloatingPointError(f"Valori non finiti nella banda {low}-{high}.")
        filtered.append(band)
    return filtered


@dataclass
class FittedRepresentation:
    """Oggetti train-fitted di una singola inner/outer fold."""

    csps: list[CSP]
    selector: SelectKBest
    feature_names: list[str]


def fit_representation(
    filtered: list[np.ndarray],
    indices: np.ndarray,
    y: np.ndarray,
    config: FBCSPConfig,
) -> tuple[FittedRepresentation, np.ndarray]:
    """Fit CSP e MI esclusivamente sugli indici di training ricevuti."""

    csps: list[CSP] = []
    feature_blocks: list[np.ndarray] = []
    feature_names: list[str] = []
    for band_data, (low, high) in zip(filtered, config.bands):
        csp = CSP(
            n_components=config.n_csp_components,
            reg=config.csp_reg,
            log=True,
            norm_trace=False,
            transform_into="average_power",
            cov_est="concat",
        )
        block = csp.fit_transform(band_data[indices], y[indices])
        csps.append(csp)
        feature_blocks.append(np.asarray(block, dtype=np.float64))
        feature_names.extend([
            f"band_{low:g}_{high:g}_csp_{component + 1}"
            for component in range(config.n_csp_components)
        ])
    all_features = np.concatenate(feature_blocks, axis=1)
    k = min(config.k_features, all_features.shape[1])
    selector = SelectKBest(
        score_func=partial(
            mutual_info_classif,
            discrete_features=False,
            random_state=config.seed,
        ),
        k=k,
    )
    selected = selector.fit_transform(all_features, y[indices])
    return FittedRepresentation(csps, selector, feature_names), selected


def transform_representation(
    fitted: FittedRepresentation,
    filtered: list[np.ndarray],
    indices: np.ndarray,
) -> np.ndarray:
    """Applica CSP e selettore già fitted senza rifittare sul test."""

    blocks = [
        csp.transform(band_data[indices])
        for csp, band_data in zip(fitted.csps, filtered)
    ]
    return fitted.selector.transform(np.concatenate(blocks, axis=1))


def representation_feature_rows(
    fitted: FittedRepresentation,
    protocol: str,
    unit: dict[str, Any],
    config: FBCSPConfig,
) -> list[dict[str, Any]]:
    """Tabella interpretabile di score MI e selezione per outer unit."""

    scores = np.asarray(fitted.selector.scores_, dtype=float)
    selected = fitted.selector.get_support()
    rows: list[dict[str, Any]] = []
    for index, (name, score, chosen) in enumerate(
        zip(fitted.feature_names, scores, selected)
    ):
        band_index = index // config.n_csp_components
        component = index % config.n_csp_components + 1
        low, high = config.bands[band_index]
        rows.append({
            "protocol": protocol,
            "unit_id": unit["unit_id"],
            "outer_fold": unit["outer_fold"],
            "held_out_subject": unit["held_out_subject"],
            "feature": name,
            "band_low_hz": low,
            "band_high_hz": high,
            "component": component,
            "mutual_information_score": score,
            "selected": bool(chosen),
        })
    return rows


def save_csp_patterns(
    fitted: FittedRepresentation,
    directory: Path,
    unit: dict[str, Any],
    config: FBCSPConfig,
) -> Path:
    """Salva filtri e pattern CSP outer-train-fitted, non mappe causali."""

    directory.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for csp, (low, high) in zip(fitted.csps, config.bands):
        key = f"band_{low:g}_{high:g}".replace(".", "p")
        arrays[f"{key}_patterns"] = np.asarray(csp.patterns_)
        arrays[f"{key}_filters"] = np.asarray(csp.filters_)
    path = directory / f"{unit['unit_id']}_csp_patterns.npz"
    np.savez_compressed(path, **arrays)
    return path


# ----------------------------------------------------------------------
# CLASSIFICATORI E SELEZIONE DEGLI IPERPARAMETRI
# ----------------------------------------------------------------------

def candidate_configurations(classifier: str) -> list[dict[str, Any]]:
    """Griglie piccole e dichiarate prima dell'accesso agli outer test."""

    if classifier == "lda":
        return [
            {"shrinkage": "auto"},
            {"shrinkage": 0.1},
            {"shrinkage": 0.5},
        ]
    if classifier == "logistic_regression":
        return [{"C": value} for value in [0.1, 1.0, 10.0]]
    if classifier == "xgboost":
        return [
            {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.05},
            {"n_estimators": 300, "max_depth": 3, "learning_rate": 0.03},
            {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.03},
        ]
    raise ValueError(f"Classificatore non supportato: {classifier}.")


def build_classifier(
    name: str,
    parameters: dict[str, Any],
    n_classes: int,
    args: argparse.Namespace,
):
    """Costruisce il decision model; gli scaler rimangono train-fitted."""

    if name == "lda":
        estimator = LinearDiscriminantAnalysis(
            solver="lsqr", shrinkage=parameters["shrinkage"]
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ])
    if name == "logistic_regression":
        estimator = LogisticRegression(
            penalty="l2",
            C=float(parameters["C"]),
            solver="lbfgs",
            max_iter=3000,
            random_state=args.seed,
        )
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ])
    if name == "xgboost":
        if not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost richiesto ma non installato.")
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
    raise ValueError(f"Classificatore non supportato: {name}.")


def aligned_probabilities(model: Any, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Allinea predict_proba all'ordine canonico 0..3."""

    raw = np.asarray(model.predict_proba(X), dtype=float)
    classes = np.asarray(model.classes_, dtype=int)
    aligned = np.zeros((len(X), n_classes), dtype=float)
    aligned[:, classes] = raw
    row_sum = aligned.sum(axis=1, keepdims=True)
    if np.any(row_sum <= 0) or not np.isfinite(aligned).all():
        raise FloatingPointError("Probabilità non valide prodotte dal modello.")
    return aligned / row_sum


def xgboost_device(model: Any) -> str | None:
    """Legge il device dichiarato dal booster senza usare euristiche testuali."""

    if not hasattr(model, "get_booster"):
        return None
    try:
        config = json.loads(model.get_booster().save_config())
        return str(config["learner"]["generic_param"]["device"])
    except (KeyError, TypeError, ValueError):
        return None


def fit_decision_model(
    name: str,
    parameters: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    n_classes: int,
    args: argparse.Namespace,
):
    """Fit del classificatore e verifica opzionale del backend XGBoost."""

    model = build_classifier(name, parameters, n_classes, args)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X_train, y_train)
    convergence = [
        warning for warning in caught
        if issubclass(warning.category, ConvergenceWarning)
    ]
    if args.strict and convergence:
        raise RuntimeError(f"{name} non converge: {convergence[0].message}")
    device = xgboost_device(model) if name == "xgboost" else "cpu"
    if name == "xgboost" and args.device == "cuda":
        if device is None or not device.startswith("cuda"):
            raise RuntimeError(
                f"XGBoost richiesto su CUDA ma il booster dichiara device={device}."
            )
    return model, device


def select_candidates(
    filtered: list[np.ndarray],
    data: dict[str, Any],
    unit: dict[str, Any],
    classifiers: list[str],
    config: FBCSPConfig,
    args: argparse.Namespace,
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame, pd.DataFrame]:
    """Nested validation: rappresentazione e modelli rifittati a ogni fold."""

    y = data["y"]
    n_classes = len(data["class_names"])
    candidates = {
        name: candidate_configurations(name) for name in classifiers
    }
    validation_rows: list[dict[str, Any]] = []
    for inner_fold, (train, validation) in enumerate(
        unit["inner_splits"], start=1
    ):
        fitted, X_train = fit_representation(filtered, train, y, config)
        X_validation = transform_representation(fitted, filtered, validation)
        for name in classifiers:
            for order, parameters in enumerate(candidates[name], start=1):
                model, device = fit_decision_model(
                    name, parameters, X_train, y[train], n_classes, args
                )
                prediction = model.predict(X_validation).astype(int)
                validation_rows.append({
                    "unit_id": unit["unit_id"],
                    "outer_fold": unit["outer_fold"],
                    "held_out_subject": unit["held_out_subject"],
                    "inner_fold": inner_fold,
                    "inner_grouping": unit["inner_grouping"],
                    "classifier": name,
                    "candidate_id": f"candidate_{order:02d}",
                    "candidate_order": order,
                    "candidate_parameters": json.dumps(
                        parameters, sort_keys=True
                    ),
                    "n_train": len(train),
                    "n_validation": len(validation),
                    "macro_f1": f1_score(
                        y[validation], prediction, average="macro"
                    ),
                    "accuracy": accuracy_score(y[validation], prediction),
                    "device": device,
                })
        del fitted, X_train, X_validation

    validation_df = pd.DataFrame(validation_rows)
    validation_df["selected_for_outer_refit"] = False
    selected: dict[str, dict[str, Any]] = {}
    selection_rows: list[dict[str, Any]] = []
    for name in classifiers:
        subset = validation_df.loc[validation_df["classifier"] == name]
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
        chosen = json.loads(best["candidate_parameters"])
        selected[name] = chosen
        selection_rows.append({
            "unit_id": unit["unit_id"],
            "outer_fold": unit["outer_fold"],
            "held_out_subject": unit["held_out_subject"],
            "classifier": name,
            "selection_metric": SELECTION_METRIC,
            "selected_candidate_id": best["candidate_id"],
            "selected_parameters": json.dumps(chosen, sort_keys=True),
            "validation_mean": float(best["mean"]),
            "validation_std": float(best["std"]),
            "n_inner_folds": len(unit["inner_splits"]),
        })
        mask = (
            (validation_df["classifier"] == name)
            & (validation_df["candidate_id"] == best["candidate_id"])
        )
        validation_df.loc[mask, "selected_for_outer_refit"] = True
    return selected, validation_df, pd.DataFrame(selection_rows)


# ----------------------------------------------------------------------
# METRICHE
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
    classifier: str,
    unit: dict[str, Any],
) -> pd.DataFrame:
    y_true = data["y"][indices]
    frame = pd.DataFrame({
        "protocol": protocol,
        "classifier": classifier,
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
        "correct": y_true == prediction,
    })
    for class_index, class_name in enumerate(data["class_names"]):
        frame[f"prob_{class_name}"] = probability[:, class_index]
    return frame


def metrics_by_subject(
    predictions: pd.DataFrame,
    n_classes: int,
    calibration_bins: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    probability_columns = [
        column for column in predictions.columns if column.startswith("prob_")
    ]
    for subject, subset in predictions.groupby("subject", sort=True):
        metrics, _ = compute_metrics(
            subset["y_true"].to_numpy(dtype=int),
            subset["y_pred"].to_numpy(dtype=int),
            subset[probability_columns].to_numpy(dtype=float),
            n_classes,
            calibration_bins,
        )
        rows.append({"subject": int(subject), **metrics})
    return pd.DataFrame(rows)


def bootstrap_subject_summary(
    subject_metrics: pd.DataFrame, iterations: int, seed: int
) -> pd.DataFrame:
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
            "subject_mean": values.mean(),
            "subject_std": values.std(ddof=1) if len(values) > 1 else 0.0,
            "ci95_low": np.quantile(samples, 0.025),
            "ci95_high": np.quantile(samples, 0.975),
        })
    return pd.DataFrame(rows)


def classification_report_frame(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list[str]
) -> pd.DataFrame:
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
        "support": support,
    })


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
        for row in range(len(class_names)):
            for column in range(len(class_names)):
                axis.text(
                    column,
                    row,
                    format(matrix[row, column], value_format),
                    ha="center",
                    va="center",
                    color=("white" if matrix[row, column] > matrix.max() / 2 else "black"),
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
        axis.plot(false_positive, true_positive, label=f"{class_name} ({class_auc:.3f})")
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
    axis.bar(positions - width / 2, subject_metrics["accuracy"], width, label="Accuracy")
    axis.bar(positions + width / 2, subject_metrics["macro_f1"], width, label="Macro-F1")
    axis.axhline(CHANCE_LEVEL, linestyle="--", color="#D62728", label="Chance accuracy")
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
    axis.set_xticks(positions, class_report["class_name"], rotation=25, ha="right")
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

    if not validation.empty:
        summary = (
            validation.groupby(["classifier", "candidate_id"], as_index=False)["macro_f1"]
            .mean()
        )
        pivot = summary.pivot(index="classifier", columns="candidate_id", values="macro_f1")
        figure, axis = plt.subplots(figsize=(8, 4.5))
        image = axis.imshow(pivot.to_numpy(), cmap="viridis", vmin=0, vmax=1)
        for row in range(len(pivot.index)):
            for column in range(len(pivot.columns)):
                value = pivot.iloc[row, column]
                axis.text(column, row, f"{value:.3f}", ha="center", va="center", color="white")
        axis.set_xticks(range(len(pivot.columns)), pivot.columns)
        axis.set_yticks(range(len(pivot.index)), pivot.index)
        axis.set_xlabel("Candidate")
        axis.set_ylabel("Classifier")
        axis.set_title("Mean inner-validation macro-F1")
        figure.colorbar(image, ax=axis, label="Macro-F1")
        paths.extend(save_figure_pair(figure, directory, "inner_validation_scores", args.figure_dpi))
    return paths, calibration


def create_feature_figures(
    features: pd.DataFrame, directory: Path, dpi: int
) -> list[Path]:
    paths: list[Path] = []
    summary = (
        features.groupby(["band_low_hz", "band_high_hz"], as_index=False)
        .agg(
            selection_rate=("selected", "mean"),
            mean_mi=("mutual_information_score", "mean"),
        )
    )
    labels = [
        f"{low:g}-{high:g}"
        for low, high in zip(summary["band_low_hz"], summary["band_high_hz"])
    ]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].bar(labels, summary["selection_rate"], color="#4C78A8")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("Selected-feature proportion")
    axes[0].set_xlabel("Band (Hz)")
    axes[0].set_title("MI selection frequency by band")
    axes[1].bar(labels, summary["mean_mi"], color="#F58518")
    axes[1].set_ylabel("Mean mutual information")
    axes[1].set_xlabel("Band (Hz)")
    axes[1].set_title("Mean MI score by band")
    for axis in axes:
        axis.tick_params(axis="x", rotation=30)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    paths.extend(save_figure_pair(figure, directory, "fbcsp_band_importance", dpi))
    summary.to_csv(directory.parent / "band_importance_summary.csv", index=False)
    return paths


def create_protocol_comparison(
    metrics: list[dict[str, Any]], directory: Path, dpi: int
) -> None:
    frame = pd.DataFrame(metrics)
    frame.to_csv(directory / "classifier_comparison.csv", index=False)
    selected = ["accuracy", "balanced_accuracy", "macro_f1", "kappa", "macro_ovr_roc_auc"]
    positions = np.arange(len(selected))
    width = 0.8 / len(frame)
    figure, axis = plt.subplots(figsize=(11, 6))
    for index, row in frame.iterrows():
        offset = (index - (len(frame) - 1) / 2) * width
        axis.bar(
            positions + offset,
            [row[column] for column in selected],
            width,
            label=row["classifier"],
        )
    axis.axhline(CHANCE_LEVEL, linestyle="--", color="#D62728", label="Chance accuracy")
    axis.set_xticks(
        positions,
        ["Accuracy", "Balanced accuracy", "Macro-F1", "Kappa", "Macro OvR AUC"],
        rotation=25,
        ha="right",
    )
    axis.set_ylim(-0.05, 1)
    axis.set_ylabel("Score")
    axis.set_title("FBCSP classifier ablation")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    save_figure_pair(figure, directory / "figures", "classifier_comparison", dpi)


# ----------------------------------------------------------------------
# ESECUZIONE DI UN PROTOCOLLO
# ----------------------------------------------------------------------

def run_protocol(
    protocol: str,
    units: list[dict[str, Any]],
    filtered: list[np.ndarray],
    data: dict[str, Any],
    config: FBCSPConfig,
    data_path: Path,
    loso_dir: Path,
    input_checks: pd.DataFrame,
    output_dir: Path,
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    """Esegue tuning, outer refit e test per tutte le unità del protocollo."""

    protocol_dir = output_dir / protocol
    preflight_directory(protocol_dir, args.overwrite)
    representation_dir = protocol_dir / "fbcsp_representation"
    patterns_dir = representation_dir / "csp_patterns"
    representation_dir.mkdir(parents=True, exist_ok=True)

    prediction_frames: dict[str, list[pd.DataFrame]] = {
        name: [] for name in args.classifiers
    }
    metric_rows: dict[str, list[dict[str, Any]]] = {
        name: [] for name in args.classifiers
    }
    validation_frames: dict[str, list[pd.DataFrame]] = {
        name: [] for name in args.classifiers
    }
    selection_frames: dict[str, list[pd.DataFrame]] = {
        name: [] for name in args.classifiers
    }
    feature_rows: list[dict[str, Any]] = []

    print_header(f"{protocol.upper()} | FBCSP CLASSIFIER ABLATION")
    print(f"Evaluation units: {len(units)}")
    print(f"Classifiers:      {args.classifiers}")
    print(f"Selected features:{min(config.k_features, len(config.bands) * config.n_csp_components)}")

    for unit_number, unit in enumerate(units, start=1):
        validate_unit(unit, data, args.strict)
        print(
            f"Unit {unit_number}/{len(units)}: {unit['unit_id']} | "
            f"train={len(unit['train_indices'])} "
            f"test={len(unit['test_indices'])} "
            f"inner={len(unit['inner_splits'])}"
        )
        selected, validation, selection = select_candidates(
            filtered, data, unit, args.classifiers, config, args
        )
        outer_representation, X_train = fit_representation(
            filtered, unit["train_indices"], data["y"], config
        )
        X_test = transform_representation(
            outer_representation, filtered, unit["test_indices"]
        )
        feature_rows.extend(
            representation_feature_rows(
                outer_representation, protocol, unit, config
            )
        )
        save_csp_patterns(
            outer_representation, patterns_dir, unit, config
        )

        for name in args.classifiers:
            model, device = fit_decision_model(
                name,
                selected[name],
                X_train,
                data["y"][unit["train_indices"]],
                len(data["class_names"]),
                args,
            )
            prediction = model.predict(X_test).astype(int)
            probability = aligned_probabilities(
                model, X_test, len(data["class_names"])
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
                "classifier": name,
                "unit_id": unit["unit_id"],
                "outer_fold": unit["outer_fold"],
                "held_out_subject": unit["held_out_subject"],
                "n_train": len(unit["train_indices"]),
                "n_test": len(unit["test_indices"]),
                "device": device,
            })
            prediction_frames[name].append(predictions_frame(
                data,
                unit["test_indices"],
                prediction,
                probability,
                protocol,
                name,
                unit,
            ))
            metric_rows[name].append(metrics)
            validation_frames[name].append(
                validation.loc[validation["classifier"] == name].copy()
            )
            selection_frames[name].append(
                selection.loc[selection["classifier"] == name].copy()
            )
            if args.save_models:
                model_dir = protocol_dir / name / "models"
                model_dir.mkdir(parents=True, exist_ok=True)
                joblib.dump(
                    {
                        "representation": {
                            "csps": outer_representation.csps,
                            "selector": outer_representation.selector,
                            "feature_names": outer_representation.feature_names,
                        },
                        "classifier": model,
                        "selected_parameters": selected[name],
                        "class_names": data["class_names"],
                    },
                    model_dir / f"{unit['unit_id']}.joblib",
                )
            print(
                f"  {name}: selected={selected[name]} | "
                f"accuracy={metrics['accuracy']:.4f} | "
                f"macro-F1={metrics['macro_f1']:.4f}"
            )
        del outer_representation, X_train, X_test

    feature_frame = pd.DataFrame(feature_rows)
    feature_frame.to_csv(
        representation_dir / "outer_feature_scores.csv", index=False
    )
    feature_paths = create_feature_figures(
        feature_frame, representation_dir / "figures", args.figure_dpi
    )
    input_checks.to_csv(protocol_dir / "input_validation_checks.csv", index=False)

    expected_predictions = 5184 if protocol == "loso" else 2592
    protocol_metrics: list[dict[str, Any]] = []
    for name in args.classifiers:
        model_dir = protocol_dir / name
        model_dir.mkdir(parents=True, exist_ok=True)
        predictions = pd.concat(prediction_frames[name], ignore_index=True)
        units_table = pd.DataFrame(metric_rows[name])
        validation = pd.concat(validation_frames[name], ignore_index=True)
        selection = pd.concat(selection_frames[name], ignore_index=True)
        if args.strict and len(predictions) != expected_predictions:
            raise ValueError(
                f"{protocol}/{name}: attese {expected_predictions} predizioni, "
                f"trovate {len(predictions)}."
            )
        if args.strict and protocol == "loso":
            counts = predictions["canonical_trial_index"].value_counts()
            if len(counts) != 5184 or not (counts == 1).all():
                raise ValueError(
                    "Nel LOSO ogni trial deve apparire una sola volta negli outer test."
                )

        probability = predictions[
            [f"prob_{class_name}" for class_name in data["class_names"]]
        ].to_numpy(dtype=float)
        overall, _ = compute_metrics(
            predictions["y_true"].to_numpy(dtype=int),
            predictions["y_pred"].to_numpy(dtype=int),
            probability,
            len(data["class_names"]),
            args.calibration_bins,
        )
        overall.update({"protocol": protocol, "classifier": name})
        subject_metrics = metrics_by_subject(
            predictions, len(data["class_names"]), args.calibration_bins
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
        cm_normalized = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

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
            cm_normalized,
            index=data["class_names"],
            columns=data["class_names"],
        ).to_csv(model_dir / "confusion_matrix_normalized.csv")
        write_json(overall, model_dir / "overall_metrics.json")
        pd.DataFrame([overall]).to_csv(model_dir / "overall_metrics.csv", index=False)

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

        script_path = Path(__file__).resolve()
        manifest = {
            "schema_version": "1.0",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "purpose": "leakage_safe_fbcsp_classifier_ablation",
            "protocol": {
                "name": protocol,
                "test_used_for_model_or_feature_selection": False,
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
                "pipeline": (
                    "fixed per-trial Butterworth filter bank -> train-fitted "
                    "multiclass CSP -> train-fitted mutual information SelectKBest"
                ),
                "global_filtering_is_safe_because": (
                    "fixed coefficients are applied independently to each trial; "
                    "no statistic is estimated across trials"
                ),
                "csp_patterns_interpretation": (
                    "descriptive model patterns, not causal connectivity"
                ),
            },
            "classifier": {
                "name": name,
                "candidate_configurations": candidate_configurations(name),
                "selection_metric": SELECTION_METRIC,
                "requested_xgboost_device": args.device,
                "observed_outer_devices": sorted(
                    str(value) for value in units_table["device"].dropna().unique()
                ),
            },
            "source": {
                "canonical_dataset": str(data_path),
                "canonical_dataset_sha256": args.data_sha256,
                "loso_directory": str(loso_dir) if protocol == "loso" else None,
                "shape": list(data["X"].shape),
                "class_names": data["class_names"],
                "command_names": data["command_names"],
            },
            "results": {
                "overall_metrics": overall,
                "bootstrap_unit": "subject",
                "figure_files": [
                    str(path.relative_to(model_dir)) for path in figure_paths
                ],
                "shared_feature_figures": [
                    str(path.relative_to(protocol_dir)) for path in feature_paths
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
                        "numpy", "pandas", "scipy", "matplotlib", "mne",
                        "scikit-learn", "xgboost", "joblib",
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
            + [
                path for path in representation_dir.rglob("*")
                if path.is_file()
            ]
        )
        manifest["artifact_sha256"] = {
            str(path.relative_to(protocol_dir)): sha256_file(path)
            for path in artifact_files
        }
        write_json(manifest, model_dir / "run_manifest.json")
        protocol_metrics.append(overall)
        print(
            f"Completed {protocol}/{name}: "
            f"accuracy={overall['accuracy']:.4f}, "
            f"macro-F1={overall['macro_f1']:.4f}, "
            f"kappa={overall['kappa']:.4f}, "
            f"macro-AUC={overall['macro_ovr_roc_auc']:.4f}"
        )

    create_protocol_comparison(protocol_metrics, protocol_dir, args.figure_dpi)
    return protocol_metrics


# ----------------------------------------------------------------------
# DEVICE E FUNZIONE PRINCIPALE
# ----------------------------------------------------------------------

def validate_device(args: argparse.Namespace) -> dict[str, Any]:
    """Verifica che CUDA sia richiesta soltanto per una build XGBoost CUDA."""

    info: dict[str, Any] = {
        "requested_xgboost_device": args.device,
        "fbcsp_device": "cpu",
        "lda_device": "cpu",
        "logistic_regression_device": "cpu",
        "xgboost_available": XGBOOST_AVAILABLE,
        "xgboost_version": package_version("xgboost"),
    }
    if "xgboost" in args.classifiers and not XGBOOST_AVAILABLE:
        raise ImportError("XGBoost selezionato ma non installato nell'ambiente.")
    if args.device == "cuda" and "xgboost" in args.classifiers:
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
                "Eseguire dentro un'allocazione Slurm GPU."
            ) from error
        info.update({"xgboost_build_info": build_info, "gpu_name": gpu_name})
    return info


def main() -> None:
    """Esegue i protocolli richiesti senza usare gli outer test nel tuning."""

    args = parse_args()
    started = time.time()
    set_log_level("WARNING")
    np.random.seed(args.seed)

    data_path = args.data_path.resolve()
    loso_dir = args.loso_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print_header("MI FBCSP — LEAKAGE-SAFE CLASSIFIER ABLATION")
    print(f"Canonical input: {data_path}")
    print(f"LOSO splits:     {loso_dir}")
    print(f"Output:          {output_dir}")
    print(f"Protocol:        {args.protocol}")
    print(f"Classifiers:     {args.classifiers}")
    print(f"Seed:            {args.seed}")
    print(f"Strict mode:     {args.strict}")

    compute = validate_device(args)
    print("FBCSP compute:   CPU")
    print(f"XGBoost device:  {args.device}")
    if compute.get("gpu_name"):
        print(f"GPU:             {compute['gpu_name']}")

    data = load_canonical_dataset(data_path)
    input_checks = validate_canonical_dataset(data, args.strict)
    args.data_sha256 = sha256_file(data_path)
    config = FBCSPConfig(
        sfreq_hz=data["sfreq_hz"],
        n_csp_components=args.n_csp_components,
        k_features=args.k_features,
        filter_order=args.filter_order,
        seed=args.seed,
    )
    print(f"Input shape:      {data['X'].shape}")
    print(f"Bands:            {config.bands}")
    print(f"CSP components:   {config.n_csp_components} per band")
    print(f"Selected features:{min(config.k_features, len(config.bands) * config.n_csp_components)}")

    print_header("PRECOMPUTE FIXED PER-TRIAL FILTER BANK")
    filtered = precompute_filter_bank(data["X"], config)

    all_summary: list[dict[str, Any]] = []
    for protocol in requested_protocols(args.protocol):
        if protocol == "cross_session":
            units = cross_session_units(
                data, args.cross_session_cv_splits, args.seed
            )
        elif protocol == "subjectwise_cross_session":
            units = subjectwise_cross_session_units(data, args.seed, args.strict)
        elif protocol == "loso":
            units = loso_units(data, loso_dir, args.strict)
        else:
            raise ValueError(f"Protocollo non supportato: {protocol}.")
        all_summary.extend(run_protocol(
            protocol,
            units,
            filtered,
            data,
            config,
            data_path,
            loso_dir,
            input_checks,
            output_dir,
            args,
        ))

    summary = pd.DataFrame(all_summary)
    summary.to_csv(output_dir / "global_protocol_classifier_summary.csv", index=False)
    write_json(
        {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "compute": compute,
            "results": all_summary,
        },
        output_dir / "global_summary.json",
    )
    print_header("FBCSP PIPELINE COMPLETATA")
    print(f"Results: {output_dir}")
    print(f"Runtime: {time.time() - started:.1f} s")
    print(
        "Interpretation reminder: pooled cross-session, subject-wise "
        "cross-session e unseen-subject LOSO rispondono a domande diverse; "
        "i point estimate non devono essere trattati come lo stesso protocollo."
    )


if __name__ == "__main__":
    main()
