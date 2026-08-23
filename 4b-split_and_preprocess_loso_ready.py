#!/usr/bin/env python3

# ======================================================================
# 4b - PIPELINE DATI COMPLETA LEAVE-ONE-SUBJECT-OUT / BNCI2014_001
# ======================================================================
# Questo script esegue realmente la preparazione LOSO dei dati Motor Imagery.
# Non si limita a salvare un generico file "LOSO-ready".
#
# Nel complesso, il codice:
# 1. carica l'artefatto canonico prodotto da 4-split_and_preprocess.py;
# 2. verifica shape, label, soggetti, sessioni e assenza di valori non finiti;
# 3. usa subject_ids come variabile di raggruppamento;
# 4. applica LeaveOneGroupOut per generare nove outer fold;
# 5. lascia un soggetto completamente fuori in ciascuna outer fold;
# 6. usa gli altri otto soggetti come outer-training set;
# 7. costruisce otto inner fold subject-wise dentro ogni outer-training set;
# 8. impedisce che il soggetto outer-test entri nella validation interna;
# 9. calcola scaler channel-wise usando solo l'outer-training set;
# 10. calcola scaler feature-wise usando solo l'outer-training set;
# 11. trasforma e controlla train/test senza usare statistiche del test;
# 12. salva indici, scaler, tabelle, manifest e controlli per ogni fold;
# 13. genera grafici diagnostici che rendono visibile lo split per soggetto,
#     classe, sessione e numerosità di train/test;
# 14. può materializzare opzionalmente gli array standardizzati per fold;
# 15. non esegue classificazione e non usa il test per model selection.
#
# STRUTTURA DELLE NOVE OUTER FOLD
# --------------------------------
# Per ogni soggetto s in {1, ..., 9}:
#
#   OUTER TRAIN = tutti i trial degli altri 8 soggetti
#               = 8 x 576 = 4608 trial
#
#   OUTER TEST  = tutti i trial del soggetto s
#               = 1 x 576 = 576 trial
#
# Ogni outer test contiene entrambe le sessioni del soggetto escluso e tutte
# le quattro classi, con 144 trial per classe.
#
# VALIDATION INTERNA
# ------------------
# All'interno degli otto soggetti di outer-training vengono create altre otto
# fold LeaveOneGroupOut:
#
#   INNER TRAIN      = 7 soggetti = 4032 trial
#   INNER VALIDATION = 1 soggetto = 576 trial
#
# Questi indici servono per hyperparameter tuning, feature selection, early
# stopping e model selection senza osservare il soggetto outer-test.
#
# STANDARDIZZAZIONE
# -----------------
# Lo script calcola due ricette, entrambe fitted esclusivamente su OUTER TRAIN:
#
# 1. channel-wise:
#    media e deviazione standard per canale, aggregando trial e tempo;
#    shape dei parametri = (1, n_channels, 1).
#    È una rappresentazione adatta a modelli deep come EEGNet.
#
# 2. feature-wise:
#    media e deviazione standard per ogni coppia canale-campione sui trial;
#    shape dei parametri = (1, n_channels, n_samples).
#    È coerente con una successiva rappresentazione flattened.
#
# Gli scaler outer salvati sono destinati al refit finale sugli otto soggetti,
# dopo aver fissato gli iperparametri. Durante la validation interna, ogni
# script di modello deve rifittare le proprie trasformazioni sulla specifica
# INNER TRAIN della fold corrente.
#
# CSP/FBCSP, feature selection, Tangent Space, calibration e modelli NON sono
# applicati qui: sono trasformazioni model-specific e devono essere fitted
# dentro le pipeline dei rispettivi script.
#
# OUTPUT PREDEFINITO
# ------------------
# results_new/preprocessing/bnci2014_001/loso/
#
# ESECUZIONE CONSIGLIATA
# ----------------------
# python 4b-split_and_preprocess_loso_ready.py --strict
#
# Per salvare anche gli array standardizzati di ogni outer fold:
#
# python 4b-split_and_preprocess_loso_ready.py \
#   --strict \
#   --materialize channel
#
# ATTENZIONE: la materializzazione duplica i dati tra fold e occupa molto
# spazio. Gli indici e gli scaler sono sufficienti per gli script successivi.
# ======================================================================

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import matplotlib

# Backend non interattivo: necessario sul cluster, dove non è disponibile
# un display grafico. Deve essere configurato prima di importare pyplot.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.model_selection import LeaveOneGroupOut


# ----------------------------------------------------------------------
# PARAMETRI GLOBALI
# ----------------------------------------------------------------------

EXPECTED_SHAPE = (5184, 22, 1001)
EXPECTED_SUBJECTS = list(range(1, 10))
EXPECTED_SESSIONS = ["0train", "1test"]
EXPECTED_CLASSES = [0, 1, 2, 3]

DEFAULT_DATA_PATH = (
    Path("results_new")
    / "preprocessing"
    / "bnci2014_001"
    / "bciciv2a_canonical_epochs_8_30.npz"
)
DEFAULT_OUTPUT_DIR = (
    Path("results_new")
    / "preprocessing"
    / "bnci2014_001"
    / "loso"
)

OUTER_SUMMARY_FILENAME = "outer_folds.csv"
INNER_SUMMARY_FILENAME = "inner_folds.csv"
SCALING_SUMMARY_FILENAME = "scaling_checks.csv"
VALIDATION_FILENAME = "validation_checks.csv"
MANIFEST_FILENAME = "loso_preprocessing_manifest.json"
DIAGNOSTICS_DIRNAME = "diagnostics"
FIGURES_DIRNAME = "figures"

SUBJECT_COUNTS_FILENAME = "loso_subject_counts.csv"
CLASS_COUNTS_FILENAME = "loso_class_counts.csv"
SESSION_COUNTS_FILENAME = "loso_session_counts.csv"

FIGURE_BASENAMES = [
    "loso_subject_trial_histograms",
    "loso_subject_role_heatmap",
    "loso_train_test_sizes",
    "loso_class_distribution",
    "loso_session_distribution",
]


# ----------------------------------------------------------------------
# FUNZIONE: PARSING DEGLI ARGOMENTI
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Legge gli argomenti della pipeline LOSO."""

    parser = argparse.ArgumentParser(
        description=(
            "Esegue split LOSO, validation nested subject-wise e "
            "standardizzazione train-only per BNCI2014_001."
        )
    )
    parser.add_argument(
        "--data-path",
        type=Path,
        default=DEFAULT_DATA_PATH,
        help=f"Artefatto canonico prodotto dallo script 4 (default: {DEFAULT_DATA_PATH}).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Cartella degli output LOSO (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=1e-8,
        help="Soglia minima per proteggere la divisione per deviazione standard.",
    )
    parser.add_argument(
        "--materialize",
        choices=["none", "channel", "feature"],
        default="none",
        help=(
            "Salva gli array standardizzati di ogni outer fold. "
            "Default: none, per evitare duplicazione dei dati."
        ),
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Interrompe l'esecuzione se fallisce un controllo.",
    )
    parser.add_argument(
        "--figure-dpi",
        type=int,
        default=180,
        help="Risoluzione delle figure PNG (default: 180 dpi).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Sostituisce gli output LOSO già presenti nella cartella indicata.",
    )
    args = parser.parse_args()

    if args.epsilon <= 0:
        parser.error("--epsilon deve essere maggiore di zero.")
    if args.figure_dpi <= 0:
        parser.error("--figure-dpi deve essere maggiore di zero.")
    return args


# ----------------------------------------------------------------------
# FUNZIONE: CALCOLO HASH SHA-256
# ----------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    """Calcola l'hash SHA-256 di un file."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ----------------------------------------------------------------------
# FUNZIONE: VERSIONE DEI PACCHETTI
# ----------------------------------------------------------------------

def package_version(package_name: str) -> str | None:
    """Restituisce la versione installata di un pacchetto."""

    try:
        return version(package_name)
    except PackageNotFoundError:
        return None


# ----------------------------------------------------------------------
# FUNZIONE: PROVENANCE DEL REPOSITORY GIT
# ----------------------------------------------------------------------

def git_provenance(repository_dir: Path) -> dict[str, Any]:
    """Recupera commit e stato clean/dirty del repository."""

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


# ----------------------------------------------------------------------
# FUNZIONE: SCRITTURA JSON
# ----------------------------------------------------------------------

def save_json(data: dict[str, Any], path: Path) -> None:
    """Salva un dizionario in formato JSON leggibile."""

    path.write_text(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


# ----------------------------------------------------------------------
# FUNZIONE: CONTROLLO DELLA CARTELLA DI OUTPUT
# ----------------------------------------------------------------------

def preflight_output_directory(output_dir: Path, overwrite: bool) -> None:
    """Evita sovrascritture LOSO accidentali."""

    output_dir.mkdir(parents=True, exist_ok=True)
    expected = [
        output_dir / OUTER_SUMMARY_FILENAME,
        output_dir / INNER_SUMMARY_FILENAME,
        output_dir / SCALING_SUMMARY_FILENAME,
        output_dir / VALIDATION_FILENAME,
        output_dir / MANIFEST_FILENAME,
        output_dir / DIAGNOSTICS_DIRNAME,
        output_dir / FIGURES_DIRNAME,
        output_dir / "fold_01_subject_1",
    ]
    existing = [path for path in expected if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"Output LOSO già esistenti: {names}. "
            "Usare --overwrite soltanto per una sostituzione intenzionale."
        )


# ----------------------------------------------------------------------
# FUNZIONE: DECODIFICA DI ARRAY TESTUALI
# ----------------------------------------------------------------------

def decode_strings(values: np.ndarray) -> list[str]:
    """Converte un array NumPy di byte/stringhe in una lista Python."""

    output: list[str] = []
    for value in np.ravel(values):
        if isinstance(value, bytes):
            output.append(value.decode("utf-8"))
        else:
            output.append(str(value))
    return output


# ----------------------------------------------------------------------
# FUNZIONE: CARICAMENTO DELL'ARTEFATTO CANONICO
# ----------------------------------------------------------------------

def load_canonical_dataset(path: Path) -> dict[str, Any]:
    """Carica il file prodotto da 4-split_and_preprocess.py."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Artefatto canonico non trovato: {path}. "
            "Eseguire prima 4-split_and_preprocess.py."
        )

    with np.load(path, allow_pickle=False) as loaded:
        required = [
            "X",
            "y",
            "subject_ids",
            "session_ids",
            "label_names",
            "command_labels",
            "channel_names",
            "class_names",
            "sfreq_hz",
            "is_standardized",
        ]
        missing = [key for key in required if key not in loaded.files]
        if missing:
            raise KeyError(
                f"Chiavi mancanti nell'artefatto canonico: {missing}. "
                f"Chiavi disponibili: {loaded.files}"
            )

        return {
            "X": np.asarray(loaded["X"], dtype=np.float32),
            "y": np.asarray(loaded["y"], dtype=np.int64).ravel(),
            "subject_ids": np.asarray(
                loaded["subject_ids"],
                dtype=np.int64,
            ).ravel(),
            "session_ids": np.asarray(loaded["session_ids"]).astype(str).ravel(),
            "label_names": np.asarray(loaded["label_names"]).astype(str).ravel(),
            "command_labels": np.asarray(
                loaded["command_labels"]
            ).astype(str).ravel(),
            "channel_names": decode_strings(loaded["channel_names"]),
            "class_names": decode_strings(loaded["class_names"]),
            "sfreq_hz": float(np.ravel(loaded["sfreq_hz"])[0]),
            "is_standardized": bool(
                np.ravel(loaded["is_standardized"])[0]
            ),
        }


# ----------------------------------------------------------------------
# FUNZIONE DI SUPPORTO: AGGIUNTA DI UN CONTROLLO
# ----------------------------------------------------------------------

def add_check(
    checks: list[dict[str, Any]],
    name: str,
    expected: Any,
    observed: Any,
    passed: bool,
) -> None:
    """Aggiunge una riga serializzabile alla tabella dei controlli."""

    checks.append({
        "check": name,
        "expected": json.dumps(expected, sort_keys=True, default=str),
        "observed": json.dumps(observed, sort_keys=True, default=str),
        "passed": bool(passed),
    })


# ----------------------------------------------------------------------
# FUNZIONE: VALIDAZIONE GLOBALE DELL'INPUT
# ----------------------------------------------------------------------

def validate_input(data: dict[str, Any], strict: bool) -> pd.DataFrame:
    """Verifica che l'input sia completo, bilanciato e non standardizzato."""

    X = data["X"]
    y = data["y"]
    subjects = data["subject_ids"]
    sessions = data["session_ids"]
    checks: list[dict[str, Any]] = []

    add_check(checks, "array_shape", list(EXPECTED_SHAPE), list(X.shape),
              tuple(X.shape) == EXPECTED_SHAPE)
    add_check(checks, "array_dtype", "float32", str(X.dtype),
              X.dtype == np.float32)
    finite = bool(np.isfinite(X).all())
    add_check(checks, "finite_signal", True, finite, finite)
    lengths = [len(y), len(subjects), len(sessions)]
    add_check(checks, "metadata_lengths", [len(X)] * 3, lengths,
              all(length == len(X) for length in lengths))

    found_subjects = sorted(int(value) for value in np.unique(subjects))
    add_check(checks, "subjects", EXPECTED_SUBJECTS, found_subjects,
              found_subjects == EXPECTED_SUBJECTS)
    found_sessions = sorted(np.unique(sessions).tolist())
    add_check(checks, "sessions", EXPECTED_SESSIONS, found_sessions,
              found_sessions == EXPECTED_SESSIONS)
    found_classes = sorted(int(value) for value in np.unique(y))
    add_check(checks, "classes", EXPECTED_CLASSES, found_classes,
              found_classes == EXPECTED_CLASSES)
    add_check(checks, "input_not_standardized", False,
              data["is_standardized"], not data["is_standardized"])

    subject_counts = {
        int(subject): int(np.sum(subjects == subject))
        for subject in found_subjects
    }
    expected_subject_counts = {subject: 576 for subject in EXPECTED_SUBJECTS}
    add_check(checks, "trials_per_subject", expected_subject_counts,
              subject_counts, subject_counts == expected_subject_counts)

    class_counts = {
        int(label): int(np.sum(y == label))
        for label in found_classes
    }
    expected_class_counts = {label: 1296 for label in EXPECTED_CLASSES}
    add_check(checks, "trials_per_class", expected_class_counts,
              class_counts, class_counts == expected_class_counts)

    check_df = pd.DataFrame(checks)
    failed = check_df.loc[~check_df["passed"]]
    if strict and not failed.empty:
        raise ValueError(
            "Validazione globale LOSO fallita:\n"
            + failed[["check", "expected", "observed"]].to_string(index=False)
        )
    return check_df


# ----------------------------------------------------------------------
# FUNZIONE: FIT DEGLI SCALER SUL SOLO OUTER TRAIN
# ----------------------------------------------------------------------

def fit_outer_scalers(
    X_train: np.ndarray,
    epsilon: float,
) -> dict[str, np.ndarray]:
    """
    Calcola le due ricette di standardizzazione usando solo outer train.

    Le statistiche vengono accumulate in float64 e salvate in float32.
    Deviazioni standard inferiori a epsilon vengono sostituite con 1.
    """

    channel_mean = X_train.mean(
        axis=(0, 2),
        keepdims=True,
        dtype=np.float64,
    )
    channel_std_raw = X_train.std(
        axis=(0, 2),
        keepdims=True,
        dtype=np.float64,
    )
    feature_mean = X_train.mean(
        axis=0,
        keepdims=True,
        dtype=np.float64,
    )
    feature_std_raw = X_train.std(
        axis=0,
        keepdims=True,
        dtype=np.float64,
    )

    channel_std = np.where(channel_std_raw < epsilon, 1.0, channel_std_raw)
    feature_std = np.where(feature_std_raw < epsilon, 1.0, feature_std_raw)

    return {
        "channel_mean": channel_mean.astype(np.float32),
        "channel_std": channel_std.astype(np.float32),
        "channel_near_constant_count": np.asarray(
            np.sum(channel_std_raw < epsilon),
            dtype=np.int64,
        ),
        "feature_mean": feature_mean.astype(np.float32),
        "feature_std": feature_std.astype(np.float32),
        "feature_near_constant_count": np.asarray(
            np.sum(feature_std_raw < epsilon),
            dtype=np.int64,
        ),
    }


# ----------------------------------------------------------------------
# FUNZIONE: APPLICAZIONE DI UNA RICETTA DI STANDARDIZZAZIONE
# ----------------------------------------------------------------------

def apply_scaler(
    X: np.ndarray,
    scalers: dict[str, np.ndarray],
    strategy: str,
) -> np.ndarray:
    """Trasforma un array usando parametri già stimati sul training."""

    if strategy == "channel":
        mean = scalers["channel_mean"]
        std = scalers["channel_std"]
    elif strategy == "feature":
        mean = scalers["feature_mean"]
        std = scalers["feature_std"]
    else:
        raise ValueError(f"Strategia di scaling sconosciuta: {strategy}")

    return ((X - mean) / std).astype(np.float32)


# ----------------------------------------------------------------------
# FUNZIONE: RIASSUNTO NUMERICO DEI DATI STANDARDIZZATI
# ----------------------------------------------------------------------

def summarize_scaled(
    X_scaled: np.ndarray,
    split: str,
    strategy: str,
    fold_number: int,
    held_out_subject: int,
) -> dict[str, Any]:
    """Costruisce i controlli descrittivi di uno split trasformato."""

    global_mean = float(X_scaled.mean(dtype=np.float64))
    global_std = float(X_scaled.std(dtype=np.float64))
    is_training = split == "outer_train"
    return {
        "outer_fold": fold_number,
        "held_out_subject": held_out_subject,
        "split": split,
        "strategy": strategy,
        "n_trials": int(len(X_scaled)),
        "finite": bool(np.isfinite(X_scaled).all()),
        "global_mean": global_mean,
        "global_std": global_std,
        "train_centering_passed": (
            bool(abs(global_mean) < 1e-5) if is_training else None
        ),
        "train_unit_scale_passed": (
            bool(abs(global_std - 1.0) < 1e-4) if is_training else None
        ),
        "minimum": float(X_scaled.min()),
        "maximum": float(X_scaled.max()),
    }


# ----------------------------------------------------------------------
# FUNZIONE: COSTRUZIONE DELLE INNER FOLD SUBJECT-WISE
# ----------------------------------------------------------------------

def build_inner_folds(
    outer_train_indices: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    outer_fold: int,
    outer_held_subject: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """
    Costruisce otto inner fold usando soltanto gli otto soggetti outer-train.

    Gli indici restituiti sono globali rispetto al tensore X canonico.
    """

    inner_logo = LeaveOneGroupOut()
    outer_y = y[outer_train_indices]
    outer_groups = subjects[outer_train_indices]

    train_rows: list[np.ndarray] = []
    validation_rows: list[np.ndarray] = []
    held_subjects: list[int] = []
    records: list[dict[str, Any]] = []

    for inner_fold, (train_local, validation_local) in enumerate(
        inner_logo.split(
            np.zeros(len(outer_train_indices)),
            outer_y,
            groups=outer_groups,
        ),
        start=1,
    ):
        train_global = outer_train_indices[train_local]
        validation_global = outer_train_indices[validation_local]
        inner_subject = int(np.unique(subjects[validation_global]).item())

        if inner_subject == outer_held_subject:
            raise RuntimeError(
                "Leakage: il soggetto outer-test compare nella validation interna."
            )

        train_rows.append(train_global.astype(np.int64))
        validation_rows.append(validation_global.astype(np.int64))
        held_subjects.append(inner_subject)
        records.append({
            "outer_fold": outer_fold,
            "outer_held_subject": outer_held_subject,
            "inner_fold": inner_fold,
            "inner_validation_subject": inner_subject,
            "inner_train_subjects": ",".join(
                str(value)
                for value in sorted(np.unique(subjects[train_global]).tolist())
            ),
            "n_inner_train": int(len(train_global)),
            "n_inner_validation": int(len(validation_global)),
            "inner_train_indices_file": "inner_split_indices.npz",
            "preprocessing_policy": (
                "fit_all_train_dependent_steps_on_inner_train_only"
            ),
        })

    return (
        np.stack(train_rows),
        np.stack(validation_rows),
        np.asarray(held_subjects, dtype=np.int64),
        records,
    )


# ----------------------------------------------------------------------
# FUNZIONE: VALIDAZIONE DI UNA OUTER FOLD
# ----------------------------------------------------------------------

def validate_outer_fold(
    train_indices: np.ndarray,
    test_indices: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    sessions: np.ndarray,
) -> dict[str, Any]:
    """Verifica conteggi, gruppi, classi e assenza di overlap."""

    train_subjects = sorted(np.unique(subjects[train_indices]).tolist())
    test_subjects = sorted(np.unique(subjects[test_indices]).tolist())
    overlap_indices = np.intersect1d(train_indices, test_indices)
    overlap_subjects = sorted(set(train_subjects).intersection(test_subjects))
    train_class_counts = {
        int(label): int(np.sum(y[train_indices] == label))
        for label in EXPECTED_CLASSES
    }
    test_class_counts = {
        int(label): int(np.sum(y[test_indices] == label))
        for label in EXPECTED_CLASSES
    }

    checks = {
        "n_train_is_4608": len(train_indices) == 4608,
        "n_test_is_576": len(test_indices) == 576,
        "eight_training_subjects": len(train_subjects) == 8,
        "one_test_subject": len(test_subjects) == 1,
        "no_index_overlap": len(overlap_indices) == 0,
        "no_subject_overlap": len(overlap_subjects) == 0,
        "train_class_balance": train_class_counts
        == {label: 1152 for label in EXPECTED_CLASSES},
        "test_class_balance": test_class_counts
        == {label: 144 for label in EXPECTED_CLASSES},
        "train_contains_both_sessions": sorted(
            np.unique(sessions[train_indices]).tolist()
        ) == EXPECTED_SESSIONS,
        "test_contains_both_sessions": sorted(
            np.unique(sessions[test_indices]).tolist()
        ) == EXPECTED_SESSIONS,
    }
    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "train_subjects": [int(value) for value in train_subjects],
        "test_subjects": [int(value) for value in test_subjects],
        "train_class_counts": train_class_counts,
        "test_class_counts": test_class_counts,
    }


# ----------------------------------------------------------------------
# FUNZIONE: SALVATAGGIO ATOMICO DI UN NPZ
# ----------------------------------------------------------------------

def save_npz_atomically(
    path: Path,
    overwrite: bool,
    **arrays: np.ndarray,
) -> None:
    """Salva un NPZ completo prima di sostituire il target."""

    if path.exists() and not overwrite:
        raise FileExistsError(f"File già esistente: {path}")
    temporary = path.with_name(f".{path.stem}.tmp-{os.getpid()}.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


# ----------------------------------------------------------------------
# FUNZIONE: ESECUZIONE DELLE NOVE OUTER FOLD
# ----------------------------------------------------------------------

def run_loso_pipeline(
    data: dict[str, Any],
    output_dir: Path,
    epsilon: float,
    materialize: str,
    strict: bool,
    overwrite: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Esegue split, nested validation, scaling e salvataggio fold-wise."""

    X = data["X"]
    y = data["y"]
    subjects = data["subject_ids"]
    sessions = data["session_ids"]
    logo = LeaveOneGroupOut()

    outer_records: list[dict[str, Any]] = []
    inner_records: list[dict[str, Any]] = []
    scaling_records: list[dict[str, Any]] = []
    n_outer_folds = int(len(np.unique(subjects)))

    for outer_fold, (train_indices, test_indices) in enumerate(
        logo.split(np.zeros(len(y)), y, groups=subjects),
        start=1,
    ):
        held_out_subject = int(np.unique(subjects[test_indices]).item())
        fold_dir = output_dir / (
            f"fold_{outer_fold:02d}_subject_{held_out_subject}"
        )
        fold_dir.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for stale_strategy in ["channel", "feature"]:
                stale_path = fold_dir / f"materialized_{stale_strategy}.npz"
                if stale_path.exists() and stale_strategy != materialize:
                    stale_path.unlink()

        fold_validation = validate_outer_fold(
            train_indices,
            test_indices,
            y,
            subjects,
            sessions,
        )
        if strict and not fold_validation["all_passed"]:
            failed = [
                name
                for name, passed in fold_validation["checks"].items()
                if not passed
            ]
            raise ValueError(
                f"Outer fold {outer_fold} non valida: {failed}"
            )

        X_train = X[train_indices]
        X_test = X[test_indices]
        scalers = fit_outer_scalers(X_train, epsilon)

        materialized: dict[str, np.ndarray] | None = None
        for strategy in ["channel", "feature"]:
            X_train_scaled = apply_scaler(X_train, scalers, strategy)
            X_test_scaled = apply_scaler(X_test, scalers, strategy)
            scaling_records.append(
                summarize_scaled(
                    X_train_scaled,
                    "outer_train",
                    strategy,
                    outer_fold,
                    held_out_subject,
                )
            )
            scaling_records.append(
                summarize_scaled(
                    X_test_scaled,
                    "outer_test",
                    strategy,
                    outer_fold,
                    held_out_subject,
                )
            )
            if materialize == strategy:
                materialized = {
                    "X_train": X_train_scaled,
                    "X_test": X_test_scaled,
                }
            else:
                del X_train_scaled, X_test_scaled

        save_npz_atomically(
            fold_dir / "outer_split_indices.npz",
            overwrite=overwrite,
            train_indices=train_indices.astype(np.int64),
            test_indices=test_indices.astype(np.int64),
            train_subject_ids=subjects[train_indices].astype(np.int64),
            test_subject_ids=subjects[test_indices].astype(np.int64),
            y_train=y[train_indices].astype(np.int64),
            y_test=y[test_indices].astype(np.int64),
            held_out_subject=np.asarray(held_out_subject, dtype=np.int64),
        )
        save_npz_atomically(
            fold_dir / "outer_train_scalers.npz",
            overwrite=overwrite,
            epsilon=np.asarray(epsilon, dtype=np.float32),
            **scalers,
        )

        inner_train, inner_validation, inner_subjects, fold_inner_records = (
            build_inner_folds(
                train_indices,
                y,
                subjects,
                outer_fold,
                held_out_subject,
            )
        )
        save_npz_atomically(
            fold_dir / "inner_split_indices.npz",
            overwrite=overwrite,
            inner_train_indices=inner_train,
            inner_validation_indices=inner_validation,
            inner_validation_subjects=inner_subjects,
        )
        inner_records.extend(fold_inner_records)

        materialized_filename = None
        if materialized is not None:
            materialized_filename = f"materialized_{materialize}.npz"
            save_npz_atomically(
                fold_dir / materialized_filename,
                overwrite=overwrite,
                X_train=materialized["X_train"],
                y_train=y[train_indices].astype(np.int64),
                X_test=materialized["X_test"],
                y_test=y[test_indices].astype(np.int64),
                train_subject_ids=subjects[train_indices].astype(np.int64),
                test_subject_ids=subjects[test_indices].astype(np.int64),
                held_out_subject=np.asarray(
                    held_out_subject,
                    dtype=np.int64,
                ),
                scaling_strategy=np.asarray(materialize),
            )
            del materialized

        outer_record = {
            "outer_fold": outer_fold,
            "held_out_subject": held_out_subject,
            "training_subjects": ",".join(
                str(value) for value in fold_validation["train_subjects"]
            ),
            "n_train": int(len(train_indices)),
            "n_test": int(len(test_indices)),
            "n_inner_folds": int(len(inner_subjects)),
            "outer_validation_passed": bool(
                fold_validation["all_passed"]
            ),
            "scaler_fit_scope": "outer_train_only",
            "materialized_strategy": materialize,
            "materialized_file": materialized_filename,
        }
        outer_records.append(outer_record)

        fold_manifest = {
            **outer_record,
            "outer_validation": fold_validation,
            "files": {
                "outer_indices": "outer_split_indices.npz",
                "inner_indices": "inner_split_indices.npz",
                "outer_scalers": "outer_train_scalers.npz",
                "materialized": materialized_filename,
            },
            "methodological_note": (
                "Outer scalers are valid only for final refit after model "
                "selection. Inner validation requires transformations fitted "
                "again on each inner_train_indices array."
            ),
        }
        save_json(fold_manifest, fold_dir / "fold_manifest.json")

        print(
            f"Fold {outer_fold}/{n_outer_folds}: "
            f"subject {held_out_subject} held out | "
            f"train={len(train_indices)} test={len(test_indices)} | "
            f"inner folds={len(inner_subjects)}"
        )
        del X_train, X_test

    return (
        pd.DataFrame(outer_records),
        pd.DataFrame(inner_records),
        pd.DataFrame(scaling_records),
    )


# ----------------------------------------------------------------------
# FUNZIONE: TABELLE DIAGNOSTICHE DELLO SPLIT SALVATO
# ----------------------------------------------------------------------

def build_loso_diagnostic_tables(
    data: dict[str, Any],
    outer_df: pd.DataFrame,
    output_dir: Path,
    strict: bool,
) -> dict[str, pd.DataFrame]:
    """
    Costruisce le distribuzioni leggendo gli indici realmente salvati.

    Le tabelle sono la sorgente dati delle figure e permettono di verificare
    numericamente, oltre che visivamente, soggetti, classi e sessioni di ogni
    outer fold.
    """

    y = data["y"]
    subjects = data["subject_ids"]
    sessions = data["session_ids"]
    subject_values = sorted(int(value) for value in np.unique(subjects))
    class_values = sorted(int(value) for value in np.unique(y))
    session_values = sorted(str(value) for value in np.unique(sessions))
    class_names = data["class_names"]
    class_name_by_id = {
        class_id: (
            class_names[position]
            if position < len(class_names)
            else str(class_id)
        )
        for position, class_id in enumerate(class_values)
    }

    subject_records: list[dict[str, Any]] = []
    class_records: list[dict[str, Any]] = []
    session_records: list[dict[str, Any]] = []

    for row in outer_df.sort_values("outer_fold").itertuples(index=False):
        outer_fold = int(row.outer_fold)
        held_out_subject = int(row.held_out_subject)
        fold_dir = output_dir / (
            f"fold_{outer_fold:02d}_subject_{held_out_subject}"
        )
        split_path = fold_dir / "outer_split_indices.npz"
        with np.load(split_path, allow_pickle=False) as split_file:
            split_indices = {
                "train": np.asarray(
                    split_file["train_indices"],
                    dtype=np.int64,
                ),
                "test": np.asarray(
                    split_file["test_indices"],
                    dtype=np.int64,
                ),
            }

        for split_name, indices in split_indices.items():
            for subject in subject_values:
                subject_records.append({
                    "outer_fold": outer_fold,
                    "held_out_subject": held_out_subject,
                    "split": split_name,
                    "subject": subject,
                    "n_trials": int(np.sum(subjects[indices] == subject)),
                })

            for class_id in class_values:
                class_records.append({
                    "outer_fold": outer_fold,
                    "held_out_subject": held_out_subject,
                    "split": split_name,
                    "class_id": class_id,
                    "class_name": class_name_by_id[class_id],
                    "n_trials": int(np.sum(y[indices] == class_id)),
                })

            for session in session_values:
                session_records.append({
                    "outer_fold": outer_fold,
                    "held_out_subject": held_out_subject,
                    "split": split_name,
                    "session": session,
                    "n_trials": int(np.sum(sessions[indices] == session)),
                })

    tables = {
        "subject_counts": pd.DataFrame(subject_records),
        "class_counts": pd.DataFrame(class_records),
        "session_counts": pd.DataFrame(session_records),
    }

    if strict:
        subject_df = tables["subject_counts"]
        expected_subject_counts = subject_df.apply(
            lambda row: (
                0
                if (
                    row["split"] == "train"
                    and row["subject"] == row["held_out_subject"]
                )
                else 576
                if (
                    row["split"] == "test"
                    and row["subject"] == row["held_out_subject"]
                )
                else 576
                if row["split"] == "train"
                else 0
            ),
            axis=1,
        )
        if not np.array_equal(
            subject_df["n_trials"].to_numpy(),
            expected_subject_counts.to_numpy(),
        ):
            raise ValueError(
                "Le distribuzioni per soggetto non corrispondono al LOSO atteso."
            )

        class_df = tables["class_counts"]
        expected_class_counts = np.where(
            class_df["split"].to_numpy() == "train",
            1152,
            144,
        )
        if not np.array_equal(
            class_df["n_trials"].to_numpy(),
            expected_class_counts,
        ):
            raise ValueError(
                "Le distribuzioni di classe dei fold LOSO non sono bilanciate."
            )

        session_df = tables["session_counts"]
        expected_session_counts = np.where(
            session_df["split"].to_numpy() == "train",
            2304,
            288,
        )
        if not np.array_equal(
            session_df["n_trials"].to_numpy(),
            expected_session_counts,
        ):
            raise ValueError(
                "Le distribuzioni di sessione dei fold LOSO non sono bilanciate."
            )

    diagnostics_dir = output_dir / DIAGNOSTICS_DIRNAME
    diagnostics_dir.mkdir(parents=True, exist_ok=True)
    tables["subject_counts"].to_csv(
        diagnostics_dir / SUBJECT_COUNTS_FILENAME,
        index=False,
    )
    tables["class_counts"].to_csv(
        diagnostics_dir / CLASS_COUNTS_FILENAME,
        index=False,
    )
    tables["session_counts"].to_csv(
        diagnostics_dir / SESSION_COUNTS_FILENAME,
        index=False,
    )
    return tables


# ----------------------------------------------------------------------
# FUNZIONI: FIGURE DIAGNOSTICHE LOSO
# ----------------------------------------------------------------------

def save_figure_pair(
    figure: plt.Figure,
    figures_dir: Path,
    basename: str,
    dpi: int,
) -> list[Path]:
    """Salva una figura in PNG per ispezione e PDF per il report."""

    figures_dir.mkdir(parents=True, exist_ok=True)
    paths = [
        figures_dir / f"{basename}.png",
        figures_dir / f"{basename}.pdf",
    ]
    figure.savefig(
        paths[0],
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )
    figure.savefig(
        paths[1],
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)
    return paths


def annotate_matrix(
    axis: plt.Axes,
    matrix: np.ndarray,
    integer_format: bool = True,
) -> None:
    """Scrive il valore di ogni cella sopra una matrice visualizzata."""

    midpoint = float(matrix.min() + matrix.max()) / 2.0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            label = f"{int(value)}" if integer_format else str(value)
            color = "white" if float(value) > midpoint else "black"
            axis.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color=color,
            )


def create_loso_diagnostic_figures(
    tables: dict[str, pd.DataFrame],
    outer_df: pd.DataFrame,
    output_dir: Path,
    dpi: int,
) -> list[Path]:
    """Genera figure report-ready che documentano gli outer split LOSO."""

    figures_dir = output_dir / FIGURES_DIRNAME
    figure_paths: list[Path] = []
    ordered_outer = outer_df.sort_values("outer_fold")
    fold_values = ordered_outer["outer_fold"].astype(int).tolist()
    held_subjects = ordered_outer["held_out_subject"].astype(int).tolist()
    fold_labels = [f"Fold {fold}" for fold in fold_values]

    # 1. Istogrammi per soggetto: in ogni pannello il soggetto escluso deve
    # avere 576 trial nel test e zero trial nel training.
    subject_df = tables["subject_counts"]
    subject_values = sorted(subject_df["subject"].astype(int).unique())
    n_columns = 3
    n_rows = int(np.ceil(len(fold_values) / n_columns))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(15, 3.7 * n_rows),
        sharex=False,
        sharey=True,
    )
    axes_array = np.atleast_1d(axes).ravel()
    x_positions = np.arange(len(subject_values))
    bar_width = 0.38
    for axis, outer_fold, held_out_subject in zip(
        axes_array,
        fold_values,
        held_subjects,
    ):
        fold_data = subject_df.loc[
            subject_df["outer_fold"] == outer_fold
        ]
        train_counts = (
            fold_data.loc[fold_data["split"] == "train"]
            .set_index("subject")
            .reindex(subject_values)["n_trials"]
            .to_numpy()
        )
        test_counts = (
            fold_data.loc[fold_data["split"] == "test"]
            .set_index("subject")
            .reindex(subject_values)["n_trials"]
            .to_numpy()
        )
        axis.bar(
            x_positions - bar_width / 2,
            train_counts,
            bar_width,
            color="#4C78A8",
            label="Outer train",
        )
        axis.bar(
            x_positions + bar_width / 2,
            test_counts,
            bar_width,
            color="#E45756",
            label="Outer test",
        )
        axis.set_title(
            f"Fold {outer_fold}: subject {held_out_subject} held out",
            fontsize=10,
        )
        axis.set_xticks(x_positions, [str(value) for value in subject_values])
        axis.set_xlabel("Subject")
        axis.set_ylabel("Trials")
        axis.grid(axis="y", alpha=0.25)
    for axis in axes_array[len(fold_values):]:
        axis.set_visible(False)
    handles, labels = axes_array[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=2,
        frameon=False,
    )
    figure.suptitle(
        "LOSO subject-wise trial allocation",
        fontsize=15,
        y=0.995,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure_paths.extend(save_figure_pair(
        figure,
        figures_dir,
        "loso_subject_trial_histograms",
        dpi,
    ))

    # 2. Heatmap compatta dei ruoli: una e una sola cella test per fold.
    role_matrix = np.zeros((len(fold_values), len(subject_values)), dtype=int)
    for row, held_out_subject in enumerate(held_subjects):
        role_matrix[row, subject_values.index(held_out_subject)] = 1
    figure, axis = plt.subplots(figsize=(10, 7))
    image = axis.imshow(
        role_matrix,
        aspect="auto",
        cmap=ListedColormap(["#4C78A8", "#E45756"]),
        vmin=0,
        vmax=1,
    )
    axis.set_xticks(np.arange(len(subject_values)))
    axis.set_xticklabels([f"S{value}" for value in subject_values])
    axis.set_yticks(np.arange(len(fold_values)))
    axis.set_yticklabels(fold_labels)
    axis.set_xlabel("Subject")
    axis.set_ylabel("Outer fold")
    axis.set_title("LOSO subject roles: train versus held-out test")
    for row in range(role_matrix.shape[0]):
        for column in range(role_matrix.shape[1]):
            axis.text(
                column,
                row,
                "TEST" if role_matrix[row, column] else "TRAIN",
                ha="center",
                va="center",
                fontsize=7,
                color="white",
            )
    colorbar = figure.colorbar(image, ax=axis, ticks=[0, 1], pad=0.02)
    colorbar.ax.set_yticklabels(["Train", "Held-out test"])
    figure.tight_layout()
    figure_paths.extend(save_figure_pair(
        figure,
        figures_dir,
        "loso_subject_role_heatmap",
        dpi,
    ))

    # 3. Numerosità complessive di outer train e outer test.
    figure, axis = plt.subplots(figsize=(11, 5.5))
    fold_positions = np.arange(len(fold_values))
    axis.bar(
        fold_positions - bar_width / 2,
        ordered_outer["n_train"].to_numpy(),
        bar_width,
        color="#4C78A8",
        label="Outer train",
    )
    axis.bar(
        fold_positions + bar_width / 2,
        ordered_outer["n_test"].to_numpy(),
        bar_width,
        color="#E45756",
        label="Outer test",
    )
    axis.set_xticks(fold_positions, fold_labels)
    axis.set_xlabel("Outer fold")
    axis.set_ylabel("Trials")
    axis.set_title("Number of trials in each LOSO outer split")
    axis.legend(frameon=False)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure_paths.extend(save_figure_pair(
        figure,
        figures_dir,
        "loso_train_test_sizes",
        dpi,
    ))

    # 4. Distribuzione delle quattro classi in training e test.
    class_df = tables["class_counts"]
    class_names = (
        class_df[["class_id", "class_name"]]
        .drop_duplicates()
        .sort_values("class_id")["class_name"]
        .tolist()
    )
    figure, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for axis, split_name, title in zip(
        axes,
        ["train", "test"],
        ["Outer train", "Held-out outer test"],
    ):
        matrix = (
            class_df.loc[class_df["split"] == split_name]
            .pivot(index="outer_fold", columns="class_name", values="n_trials")
            .reindex(index=fold_values, columns=class_names)
            .to_numpy()
        )
        image = axis.imshow(matrix, aspect="auto", cmap="Blues")
        annotate_matrix(axis, matrix)
        axis.set_xticks(np.arange(len(class_names)))
        axis.set_xticklabels(class_names, rotation=30, ha="right")
        axis.set_yticks(np.arange(len(fold_values)))
        axis.set_yticklabels(fold_labels)
        axis.set_xlabel("Motor-imagery class")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, pad=0.02, label="Trials")
    axes[0].set_ylabel("Outer fold")
    figure.suptitle("Class distribution in the LOSO outer splits", fontsize=14)
    figure.tight_layout()
    figure_paths.extend(save_figure_pair(
        figure,
        figures_dir,
        "loso_class_distribution",
        dpi,
    ))

    # 5. Distribuzione delle sessioni: ogni test comprende entrambe le
    # sessioni del soggetto escluso.
    session_df = tables["session_counts"]
    session_values = sorted(session_df["session"].unique().tolist())
    figure, axes = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    for axis, split_name, title in zip(
        axes,
        ["train", "test"],
        ["Outer train", "Held-out outer test"],
    ):
        matrix = (
            session_df.loc[session_df["split"] == split_name]
            .pivot(index="outer_fold", columns="session", values="n_trials")
            .reindex(index=fold_values, columns=session_values)
            .to_numpy()
        )
        image = axis.imshow(matrix, aspect="auto", cmap="Greens")
        annotate_matrix(axis, matrix)
        axis.set_xticks(np.arange(len(session_values)))
        axis.set_xticklabels(session_values)
        axis.set_yticks(np.arange(len(fold_values)))
        axis.set_yticklabels(fold_labels)
        axis.set_xlabel("Session")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, pad=0.02, label="Trials")
    axes[0].set_ylabel("Outer fold")
    figure.suptitle("Session distribution in the LOSO outer splits", fontsize=14)
    figure.tight_layout()
    figure_paths.extend(save_figure_pair(
        figure,
        figures_dir,
        "loso_session_distribution",
        dpi,
    ))

    return figure_paths


# ----------------------------------------------------------------------
# FUNZIONE: SALVATAGGIO DELLA MANIFEST GLOBALE
# ----------------------------------------------------------------------

def save_global_manifest(
    output_dir: Path,
    data_path: Path,
    data: dict[str, Any],
    checks: pd.DataFrame,
    outer_df: pd.DataFrame,
    inner_df: pd.DataFrame,
    scaling_df: pd.DataFrame,
    diagnostic_tables: dict[str, pd.DataFrame],
    figure_paths: list[Path],
    args: argparse.Namespace,
) -> Path:
    """Salva la provenance e il contratto metodologico della pipeline LOSO."""

    script_path = Path(__file__).resolve()
    artifacts = sorted(
        path
        for path in output_dir.rglob("*")
        if path.is_file()
        and path.name != MANIFEST_FILENAME
        and ".tmp-" not in path.name
    )
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "complete_nested_loso_data_preprocessing",
        "source": {
            "canonical_dataset": str(data_path),
            "canonical_dataset_sha256": sha256_file(data_path),
            "array_shape": list(data["X"].shape),
            "subjects": sorted(
                int(value) for value in np.unique(data["subject_ids"])
            ),
            "sessions": sorted(np.unique(data["session_ids"]).tolist()),
        },
        "outer_loso": {
            "splitter": "LeaveOneGroupOut",
            "grouping_variable": "subject_ids",
            "n_folds": int(len(outer_df)),
            "n_train_per_fold": 4608,
            "n_test_per_fold": 576,
            "test_subject_policy": (
                "all trials and both sessions of one unseen subject"
            ),
        },
        "inner_validation": {
            "splitter": "LeaveOneGroupOut",
            "grouping_variable": "subject_ids_within_outer_train",
            "n_folds_per_outer_fold": 8,
            "total_inner_folds": int(len(inner_df)),
            "n_train_per_inner_fold": 4032,
            "n_validation_per_inner_fold": 576,
            "policy": (
                "fit every train-dependent transformation on inner train only"
            ),
        },
        "scaling": {
            "strategies_computed": ["channel", "feature"],
            "fit_scope": "outer_train_only",
            "epsilon": args.epsilon,
            "materialized_strategy": args.materialize,
            "outer_scalers_usage": (
                "final outer refit after hyperparameters are fixed"
            ),
            "inner_scaler_policy": (
                "refit inside downstream model pipeline for every inner fold"
            ),
        },
        "split_diagnostics": {
            "tables": {
                "subject_counts": (
                    f"{DIAGNOSTICS_DIRNAME}/{SUBJECT_COUNTS_FILENAME}"
                ),
                "class_counts": (
                    f"{DIAGNOSTICS_DIRNAME}/{CLASS_COUNTS_FILENAME}"
                ),
                "session_counts": (
                    f"{DIAGNOSTICS_DIRNAME}/{SESSION_COUNTS_FILENAME}"
                ),
            },
            "table_rows": {
                name: int(len(table))
                for name, table in diagnostic_tables.items()
            },
            "figures": [
                str(path.relative_to(output_dir)) for path in figure_paths
            ],
            "figure_dpi": int(args.figure_dpi),
            "figure_policy": (
                "figures are computed from saved outer_split_indices.npz files"
            ),
        },
        "model_specific_steps_not_applied": [
            "CSP",
            "FBCSP",
            "mutual_information_feature_selection",
            "dimensionality_reduction",
            "TangentSpace_reference",
            "calibration",
            "reject_threshold",
            "classifier",
        ],
        "validation": {
            "input_checks_passed": bool(checks["passed"].all()),
            "n_input_checks": int(len(checks)),
            "all_outer_folds_passed": bool(
                outer_df["outer_validation_passed"].all()
            ),
            "all_scaled_arrays_finite": bool(scaling_df["finite"].all()),
            "strict_mode": bool(args.strict),
        },
        "execution": {
            "command": sys.argv,
            "python": sys.version,
            "platform": platform.platform(),
            "package_versions": {
                name: package_version(name)
                for name in [
                    "numpy",
                    "pandas",
                    "matplotlib",
                    "scikit-learn",
                ]
            },
            "git": git_provenance(script_path.parent),
            "script": script_path.name,
            "script_sha256": sha256_file(script_path),
        },
        "artifact_sha256": {
            str(path.relative_to(output_dir)): sha256_file(path)
            for path in artifacts
        },
    }
    path = output_dir / MANIFEST_FILENAME
    save_json(manifest, path)
    return path


# ----------------------------------------------------------------------
# FUNZIONE PRINCIPALE
# ----------------------------------------------------------------------

def main() -> None:
    """Esegue validazione, nove outer fold, inner fold e preprocessing."""

    args = parse_args()
    data_path = args.data_path.resolve()
    output_dir = args.output_dir.resolve()
    preflight_output_directory(output_dir, args.overwrite)

    print("\n" + "=" * 72)
    print("PIPELINE DATI LEAVE-ONE-SUBJECT-OUT")
    print("=" * 72)
    print(f"Input:            {data_path}")
    print(f"Output:           {output_dir}")
    print(f"Materialization:  {args.materialize}")
    print(f"Strict mode:      {args.strict}")

    data = load_canonical_dataset(data_path)
    checks = validate_input(data, args.strict)
    checks.to_csv(output_dir / VALIDATION_FILENAME, index=False)

    outer_df, inner_df, scaling_df = run_loso_pipeline(
        data=data,
        output_dir=output_dir,
        epsilon=args.epsilon,
        materialize=args.materialize,
        strict=args.strict,
        overwrite=args.overwrite,
    )
    outer_df.to_csv(output_dir / OUTER_SUMMARY_FILENAME, index=False)
    inner_df.to_csv(output_dir / INNER_SUMMARY_FILENAME, index=False)
    scaling_df.to_csv(output_dir / SCALING_SUMMARY_FILENAME, index=False)

    diagnostic_tables = build_loso_diagnostic_tables(
        data=data,
        outer_df=outer_df,
        output_dir=output_dir,
        strict=args.strict,
    )
    figure_paths = create_loso_diagnostic_figures(
        tables=diagnostic_tables,
        outer_df=outer_df,
        output_dir=output_dir,
        dpi=args.figure_dpi,
    )

    if args.strict:
        if len(outer_df) != 9:
            raise ValueError(f"Attese 9 outer fold, trovate {len(outer_df)}.")
        if len(inner_df) != 72:
            raise ValueError(f"Attese 72 inner fold, trovate {len(inner_df)}.")
        if not outer_df["outer_validation_passed"].all():
            raise ValueError("Almeno una outer fold non ha superato i controlli.")
        if not scaling_df["finite"].all():
            raise ValueError("Lo scaling ha prodotto valori non finiti.")
        train_scaling = scaling_df.loc[
            scaling_df["split"] == "outer_train"
        ]
        if not train_scaling["train_centering_passed"].all():
            raise ValueError("Almeno uno scaler non centra il training.")
        if not train_scaling["train_unit_scale_passed"].all():
            raise ValueError(
                "Almeno uno scaler non produce varianza unitaria sul training."
            )

    manifest_path = save_global_manifest(
        output_dir,
        data_path,
        data,
        checks,
        outer_df,
        inner_df,
        scaling_df,
        diagnostic_tables,
        figure_paths,
        args,
    )

    print("\nPipeline dati LOSO completata")
    print(f"  outer fold: {len(outer_df)}/9")
    print(f"  inner fold: {len(inner_df)}/72")
    print(
        "  input checks: "
        f"{int(checks['passed'].sum())}/{len(checks)}"
    )
    print(
        "  scaled arrays finite: "
        f"{int(scaling_df['finite'].sum())}/{len(scaling_df)}"
    )
    print(f"  diagnostic figures: {len(figure_paths)}")
    print(f"  figures directory: {output_dir / FIGURES_DIRNAME}")
    print(f"  manifest: {manifest_path}")
    print(
        "  model fitting: non eseguito; usare indici e scaler nelle "
        "pipeline model-specific degli script successivi"
    )


# ----------------------------------------------------------------------
# ENTRY POINT DELLO SCRIPT
# ----------------------------------------------------------------------

if __name__ == "__main__":
    main()
