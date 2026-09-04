#!/usr/bin/env python3

# ======================================================================
# 19 - INVENTARIO CANONICO DEI DATASET SSVEP LOCALI
# ======================================================================
# Progetto:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# SCOPO
# -----
# Questo script è il punto di ingresso del ramo SSVEP. Non scarica dati,
# non modifica gli array EEG e non addestra modelli. Legge gli artefatti
# locali già estratti e costruisce un inventario scientificamente
# tracciabile prima di EDA, preprocessing o classificazione.
#
# Dataset registrati:
#
#   MAMEM1
#       ruolo primario: exploratory signal analysis / EDA;
#       mapping LEFT/RIGHT/STOP/CONFIRM/CANCEL solo illustrativo.
#
#   Nakanishi2015
#       alias storico nel progetto: 12JFPM_SSVEP;
#       i due nomi indicano la stessa famiglia di riferimento e non due
#       dataset indipendenti.
#
#   Wang2016
#       alias bibliografico frequente: Wang2017 benchmark;
#       dataset benchmark a 40 target.
#
# DISTINZIONE FONDAMENTALE
# ------------------------
# Il manifest separa sempre:
#
#   1. caratteristiche dichiarate del dataset originale;
#   2. soggetti realmente presenti nell'estrazione locale;
#   3. shape dell'array locale processato;
#   4. profilo locale storico riportato nel progetto.
#
# Il profilo storico serve come controllo di regressione e non come verità
# imposta. Una futura estrazione completa di Nakanishi (10 soggetti) o Wang
# (35 soggetti) è accettabile, ma viene evidenziata rispetto alla precedente
# estrazione locale rispettivamente da 9 e 34 soggetti.
#
# CONTROLLO DEI SOGGETTI ESCLUSI
# ------------------------------
# Se gli identificativi originali sono numerici 1..N, lo script determina
# quali soggetti non compaiono nei metadata locali. Non inventa però la
# causa dell'esclusione. In assenza di un file esplicito fornito con
# --exclusion-reasons, la motivazione viene registrata come:
#
#   not_documented_in_available_artifacts
#
# Questo permette di rispondere in modo rigoroso a "quale soggetto manca?"
# senza trasformare un'assenza nei dati in una spiegazione non dimostrata.
#
# LABEL E COMANDI
# ---------------
# La frequenza/target SSVEP è il label da predire, non una feature fornita al
# modello. Per Nakanishi e Wang non viene imposto un mapping clinico a pochi
# comandi: si preservano tutti i target del benchmark. Il command layer può
# essere applicato successivamente e deve essere descritto come illustrativo.
#
# INPUT CANONICI ATTESI
# ---------------------
#   ssvep_processed/
#   ssvep_processed_nakanishi2015/
#   ssvep_processed_wang2016/
#
# Ogni directory deve contenere:
#   ssvep_dataset_raw_trials.npz
#   ssvep_trial_metadata.csv
#
# OUTPUT PRINCIPALI
# -----------------
#   results_new/dataset_inventory/ssvep/
#       ssvep_dataset_registry.csv
#       ssvep_dataset_family_registry.csv
#       ssvep_inventory_manifest.json
#       figures/dataset_structure_comparison.{png,pdf}
#       <dataset>/dataset_manifest.json
#       <dataset>/validation_checks.csv
#       <dataset>/npz_key_inventory.csv
#       <dataset>/class_distribution.csv
#       <dataset>/subject_distribution.csv
#       <dataset>/subject_class_distribution.csv
#       <dataset>/subject_coverage.csv
#       <dataset>/label_registry.csv
#       <dataset>/figures/*.png|pdf
#
# STRICT MODE
# -----------
# --strict interrompe l'esecuzione se mancano file, se X/y/metadata non sono
# coerenti, se vi sono segnali non finiti o se i target non sono validi.
# Le differenze dal profilo locale storico sono controlli "reference" e non
# bloccano automaticamente una nuova estrazione strutturalmente valida.
#
# ESECUZIONE RACCOMANDATA
# -----------------------
# python 19-ssvep_dataset.py \
#   --datasets all \
#   --output-dir results_new/dataset_inventory/ssvep \
#   --strict \
#   --overwrite
# ======================================================================

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ----------------------------------------------------------------------
# CONFIGURAZIONE DEI DATASET
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetSpec:
    """Contratto documentale e profilo storico di un dataset SSVEP."""

    key: str
    slug: str
    default_root: str
    reference_family: str
    aliases: tuple[str, ...]
    intended_role: str
    original_subject_count: int
    historical_local_subject_count: int
    historical_local_trials: int
    historical_local_channels: int
    historical_local_samples: int
    expected_classes: int
    expected_sfreq_hz: float
    original_subject_ids_assumed: bool = True


DATASET_SPECS = {
    "MAMEM1": DatasetSpec(
        key="MAMEM1", slug="mamem1", default_root="ssvep_processed",
        reference_family="MAMEM1", aliases=("MAMEM1",),
        intended_role="exploratory_data_analysis_and_signal_visualization",
        original_subject_count=11, historical_local_subject_count=11,
        historical_local_trials=1081, historical_local_channels=256,
        historical_local_samples=751, expected_classes=5,
        expected_sfreq_hz=250.0,
    ),
    "Nakanishi2015": DatasetSpec(
        key="Nakanishi2015", slug="nakanishi2015",
        default_root="ssvep_processed_nakanishi2015",
        reference_family="Nakanishi2015_12JFPM",
        aliases=("Nakanishi2015", "12JFPM_SSVEP"),
        intended_role="12_target_ssvep_classification_benchmark",
        original_subject_count=10, historical_local_subject_count=9,
        historical_local_trials=1620, historical_local_channels=8,
        historical_local_samples=1001, expected_classes=12,
        expected_sfreq_hz=250.0,
    ),
    "Wang2016": DatasetSpec(
        key="Wang2016", slug="wang2016",
        default_root="ssvep_processed_wang2016",
        reference_family="Wang_40_target_benchmark",
        aliases=("Wang2016", "Wang2017 benchmark"),
        intended_role="40_target_ssvep_classification_benchmark",
        original_subject_count=35, historical_local_subject_count=34,
        historical_local_trials=8160, historical_local_channels=64,
        historical_local_samples=1251, expected_classes=40,
        expected_sfreq_hz=250.0,
    ),
}

DATASET_ORDER = list(DATASET_SPECS)
DEFAULT_OUTPUT_DIR = Path("results_new/dataset_inventory/ssvep")
CANONICAL_NPZ_NAME = "ssvep_dataset_raw_trials.npz"
CANONICAL_METADATA_NAME = "ssvep_trial_metadata.csv"

MAMEM_COMMAND_MAP = {
    "6.66": "LEFT", "7.50": "RIGHT", "8.57": "STOP",
    "10.00": "CONFIRM", "12.00": "CANCEL",
}


# ----------------------------------------------------------------------
# ARGOMENTI
# ----------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Inventario read-only, validazione e provenance dei dataset "
            "SSVEP locali. Non scarica dati e non addestra modelli."
        )
    )
    parser.add_argument(
        "--datasets", nargs="+", default=["all"],
        help="all oppure uno o più tra MAMEM1 Nakanishi2015 Wang2016.",
    )
    parser.add_argument(
        "--mamem-dir", "--mamem_dir", dest="mamem_dir", type=Path,
        default=Path(DATASET_SPECS["MAMEM1"].default_root),
    )
    parser.add_argument(
        "--nakanishi-dir", "--nakanishi_dir", dest="nakanishi_dir", type=Path,
        default=Path(DATASET_SPECS["Nakanishi2015"].default_root),
    )
    parser.add_argument(
        "--wang-dir", "--wang_dir", dest="wang_dir", type=Path,
        default=Path(DATASET_SPECS["Wang2016"].default_root),
    )
    parser.add_argument(
        "--output-dir", "--output_dir", dest="output_dir", type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    parser.add_argument(
        "--exclusion-reasons", "--exclusion_reasons",
        dest="exclusion_reasons", type=Path, default=None,
        help=(
            "JSON opzionale dataset -> subject_id -> reason. In assenza del "
            "file la ragione dei soggetti mancanti resta non documentata."
        ),
    )
    parser.add_argument(
        "--skip-content-hash", action="store_true",
        help="Salta SHA-256 degli input grandi; dimensioni e mtime restano registrati.",
    )
    parser.add_argument("--figure-dpi", type=int, default=300)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    requested = []
    for value in args.datasets:
        if value.lower() == "all":
            requested.extend(DATASET_ORDER)
        else:
            matches = [key for key in DATASET_ORDER if key.lower() == value.lower()]
            if not matches:
                parser.error(
                    f"Dataset sconosciuto: {value}. Opzioni: all, "
                    + ", ".join(DATASET_ORDER)
                )
            requested.append(matches[0])
    args.datasets = list(dict.fromkeys(requested))
    if args.figure_dpi < 72:
        parser.error("--figure-dpi deve essere >= 72.")
    return args


# ----------------------------------------------------------------------
# SUPPORTO FILE E SERIALIZZAZIONE
# ----------------------------------------------------------------------


def json_sanitize(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_sanitize(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_sanitize(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_sanitize(value.tolist())
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (float, np.floating)):
        scalar = float(value)
        return scalar if np.isfinite(scalar) else None
    return value


def write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            json_sanitize(payload), indent=2, ensure_ascii=False, allow_nan=False
        ),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_record(path: Path, skip_hash: bool) -> dict[str, Any]:
    exists = path.is_file()
    return {
        "path": str(path.resolve()), "exists": exists,
        "size_bytes": int(path.stat().st_size) if exists else None,
        "modified_utc": (
            datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
            if exists else None
        ),
        "sha256": sha256_file(path) if exists and not skip_hash else None,
        "hash_status": (
            "computed" if exists and not skip_hash
            else "skipped_by_user" if exists else "file_missing"
        ),
    }


def preflight_output(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output non vuoto: {path}. Usare --overwrite per rigenerare "
                "solo l'inventario SSVEP."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def load_exclusion_reasons(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None:
        return {}
    if not path.is_file():
        raise FileNotFoundError(f"File exclusion reasons non trovato: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("--exclusion-reasons deve contenere un oggetto JSON.")
    normalized: dict[str, dict[str, str]] = {}
    for dataset, reasons in payload.items():
        if not isinstance(reasons, dict):
            raise ValueError(
                f"Le ragioni per {dataset} devono essere un oggetto subject->reason."
            )
        normalized[str(dataset)] = {
            str(subject): str(reason) for subject, reason in reasons.items()
        }
    return normalized


def root_for_dataset(dataset: str, args: argparse.Namespace) -> Path:
    return {
        "MAMEM1": args.mamem_dir,
        "Nakanishi2015": args.nakanishi_dir,
        "Wang2016": args.wang_dir,
    }[dataset]


# ----------------------------------------------------------------------
# NORMALIZZAZIONE DI LABEL E SOGGETTI
# ----------------------------------------------------------------------


def normalize_label(value: Any) -> str:
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    if abs(number - round(number)) < 1e-10:
        return str(int(round(number)))
    return f"{number:.8f}".rstrip("0").rstrip(".")


def numeric_label(value: Any) -> float:
    try:
        return float(normalize_label(value))
    except ValueError:
        return float("nan")


def mixed_sort_key(value: Any) -> tuple[int, float | str]:
    text = normalize_label(value)
    try:
        return 0, float(text)
    except ValueError:
        return 1, text


def normalize_subject_id(value: Any) -> str:
    text = str(value).strip()
    try:
        number = float(text)
        if np.isfinite(number) and abs(number - round(number)) < 1e-10:
            return str(int(round(number)))
    except ValueError:
        pass
    return text


def resolve_label_column(metadata: pd.DataFrame) -> str | None:
    for column in ["label", "frequency_hz", "target", "class_name"]:
        if column in metadata.columns:
            return column
    return None


# ----------------------------------------------------------------------
# CONTROLLI
# ----------------------------------------------------------------------


def check_row(
    dataset: str, check: str, category: str, severity: str,
    expected: Any, observed: Any, passed: bool, detail: str,
) -> dict[str, Any]:
    return {
        "dataset": dataset, "check": check, "category": category,
        "severity": severity, "expected": expected, "observed": observed,
        "passed": bool(passed), "detail": detail,
    }


def array_is_finite_in_batches(array: np.ndarray, batch_size: int = 128) -> bool:
    """Evita un grande array booleano temporaneo sui benchmark più estesi."""
    for start in range(0, len(array), batch_size):
        if not np.isfinite(array[start:start + batch_size]).all():
            return False
    return True


def historical_reference_checks(
    spec: DatasetSpec, shape: tuple[int, int, int], n_subjects: int,
    n_classes: int, sfreq: float,
) -> list[dict[str, Any]]:
    observed = {
        "historical_local_trials": shape[0],
        "historical_local_channels": shape[1],
        "historical_local_samples": shape[2],
        "historical_local_subject_count": n_subjects,
        "expected_classes": n_classes, "expected_sfreq_hz": sfreq,
    }
    expected = {
        "historical_local_trials": spec.historical_local_trials,
        "historical_local_channels": spec.historical_local_channels,
        "historical_local_samples": spec.historical_local_samples,
        "historical_local_subject_count": spec.historical_local_subject_count,
        "expected_classes": spec.expected_classes,
        "expected_sfreq_hz": spec.expected_sfreq_hz,
    }
    rows = []
    for name, expected_value in expected.items():
        observed_value = observed[name]
        passed = bool(np.isclose(observed_value, expected_value))
        rows.append(check_row(
            spec.key, name, "historical_local_profile", "reference",
            expected_value, observed_value, passed,
            "Controllo di regressione rispetto all'estrazione locale storica; "
            "una differenza richiede documentazione ma non implica invalidità.",
        ))
    return rows


def subject_coverage_table(
    spec: DatasetSpec, local_subjects: list[str],
    exclusion_reasons: dict[str, dict[str, str]],
) -> pd.DataFrame:
    local_set = set(local_subjects)
    reasons = exclusion_reasons.get(spec.key, {})
    rows = []
    for subject_number in range(1, spec.original_subject_count + 1):
        subject = str(subject_number)
        included = subject in local_set
        documented_reason = reasons.get(subject)
        rows.append({
            "dataset": spec.key, "subject": subject,
            "coverage_status": "included" if included else "missing_from_local_extraction",
            "exclusion_reason": (
                None if included else documented_reason
                or "not_documented_in_available_artifacts"
            ),
            "reason_status": (
                "not_applicable" if included else
                "documented" if documented_reason else "not_documented"
            ),
            "identity_assumption": (
                f"Original subjects assumed to use numeric identifiers 1.."
                f"{spec.original_subject_count}."
            ),
        })
    original_set = {str(i) for i in range(1, spec.original_subject_count + 1)}
    for subject in sorted(local_set.difference(original_set), key=mixed_sort_key):
        rows.append({
            "dataset": spec.key, "subject": subject,
            "coverage_status": "local_identifier_outside_assumed_original_range",
            "exclusion_reason": None,
            "reason_status": "requires_identity_review",
            "identity_assumption": (
                f"Original subjects assumed to use numeric identifiers 1.."
                f"{spec.original_subject_count}."
            ),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# FIGURE DIAGNOSTICHE
# ----------------------------------------------------------------------


def save_figure_pair(
    figure: plt.Figure, directory: Path, stem: str, dpi: int
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    png, pdf = directory / f"{stem}.png", directory / f"{stem}.pdf"
    figure.savefig(png, dpi=dpi, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return [png, pdf]


def plot_class_distribution(
    frame: pd.DataFrame, dataset: str, directory: Path, dpi: int
) -> list[Path]:
    width = max(9, min(20, 6 + 0.35 * len(frame)))
    figure, axis = plt.subplots(figsize=(width, 5.2))
    axis.bar(frame["label"].astype(str), frame["n_trials"], color="#2878B5")
    axis.set_title(f"{dataset}: local class distribution")
    axis.set_xlabel("SSVEP target label")
    axis.set_ylabel("Trials")
    axis.tick_params(axis="x", rotation=70 if len(frame) > 15 else 35)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return save_figure_pair(figure, directory, "class_distribution", dpi)


def plot_subject_distribution(
    frame: pd.DataFrame, dataset: str, directory: Path, dpi: int
) -> list[Path]:
    width = max(9, min(20, 6 + 0.32 * len(frame)))
    figure, axis = plt.subplots(figsize=(width, 5.2))
    axis.bar(frame["subject"].astype(str), frame["n_trials"], color="#3C9D5A")
    axis.set_title(f"{dataset}: local trials per subject")
    axis.set_xlabel("Subject")
    axis.set_ylabel("Trials")
    axis.tick_params(axis="x", rotation=60 if len(frame) > 20 else 0)
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return save_figure_pair(figure, directory, "subject_distribution", dpi)


def plot_subject_class_heatmap(
    frame: pd.DataFrame, dataset: str, directory: Path, dpi: int
) -> list[Path] | None:
    if frame.empty:
        return None
    matrix = frame.pivot(index="subject", columns="label_id", values="n_trials").fillna(0)
    matrix = matrix.reindex(sorted(matrix.index, key=mixed_sort_key))
    figure, axis = plt.subplots(
        figsize=(max(9, 0.35 * len(matrix.columns) + 5),
                 max(5, 0.28 * len(matrix.index) + 3))
    )
    image = axis.imshow(matrix.to_numpy(float), aspect="auto", cmap="Blues")
    axis.set_title(f"{dataset}: trials by subject and target")
    axis.set_xlabel("Target label ID")
    axis.set_ylabel("Subject")
    axis.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=70)
    axis.set_yticks(range(len(matrix.index)), matrix.index)
    figure.colorbar(image, ax=axis, label="Trials")
    figure.tight_layout()
    return save_figure_pair(figure, directory, "subject_class_heatmap", dpi)


def plot_global_structure(
    registry: pd.DataFrame, directory: Path, dpi: int
) -> list[Path] | None:
    valid = registry[registry["status"].isin([
        "complete_and_validated", "complete_with_reference_deviations"
    ])].copy()
    if valid.empty:
        return None
    metrics = [
        ("local_trials", "Trials", True),
        ("local_subjects", "Subjects", False),
        ("local_channels", "EEG channels", True),
        ("local_samples", "Samples per trial", True),
        ("local_classes", "Targets", False),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes_flat = axes.ravel()
    colors = ["#2878B5", "#3C9D5A", "#E07A35"][:len(valid)]
    for axis, (column, title, log_scale) in zip(axes_flat, metrics):
        axis.bar(valid["dataset"], valid[column], color=colors)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=20)
        if log_scale and (valid[column] > 0).all():
            axis.set_yscale("log")
        axis.grid(axis="y", alpha=0.25)
    axes_flat[-1].axis("off")
    figure.suptitle("Local SSVEP dataset structures — descriptive, not performance")
    figure.tight_layout()
    return save_figure_pair(figure, directory, "dataset_structure_comparison", dpi)


# ----------------------------------------------------------------------
# INVENTARIO DI UN SINGOLO DATASET
# ----------------------------------------------------------------------


def incomplete_result(
    spec: DatasetSpec, root: Path, status: str,
    npz_file: dict[str, Any], metadata_file: dict[str, Any],
) -> dict[str, Any]:
    return {
        "dataset": spec.key, "reference_family": spec.reference_family,
        "aliases": " | ".join(spec.aliases), "intended_role": spec.intended_role,
        "original_subjects": spec.original_subject_count, "local_subjects": np.nan,
        "local_trials": np.nan, "local_channels": np.nan, "local_samples": np.nan,
        "local_classes": np.nan, "sfreq_hz": np.nan,
        "duration_seconds_samples_over_sfreq": np.nan,
        "missing_subjects": None, "missing_subject_reasons": None,
        "status": status, "local_root": str(root),
        "npz_sha256": npz_file["sha256"],
        "metadata_sha256": metadata_file["sha256"],
    }


def inventory_dataset(
    spec: DatasetSpec, root: Path, output_root: Path,
    exclusion_reasons: dict[str, dict[str, str]], args: argparse.Namespace,
) -> dict[str, Any]:
    root = root.resolve()
    dataset_output = output_root / spec.slug
    dataset_output.mkdir(parents=True, exist_ok=True)
    figures_dir = dataset_output / "figures"
    npz_path = root / CANONICAL_NPZ_NAME
    metadata_path = root / CANONICAL_METADATA_NAME
    npz_file = file_record(npz_path, args.skip_content_hash)
    metadata_file = file_record(metadata_path, args.skip_content_hash)
    checks: list[dict[str, Any]] = [
        check_row(spec.key, "npz_exists", "input", "critical", True,
                  npz_path.is_file(), npz_path.is_file(), str(npz_path)),
        check_row(spec.key, "metadata_exists", "input", "critical", True,
                  metadata_path.is_file(), metadata_path.is_file(), str(metadata_path)),
    ]
    if not npz_path.is_file() or not metadata_path.is_file():
        pd.DataFrame(checks).to_csv(dataset_output / "validation_checks.csv", index=False)
        manifest = {
            "schema_version": "1.0", "dataset": asdict(spec),
            "status": "missing_required_input", "local_root": str(root),
            "input_files": {"npz": npz_file, "metadata": metadata_file},
        }
        write_json(manifest, dataset_output / "dataset_manifest.json")
        return {"registry": incomplete_result(
            spec, root, "missing_required_input", npz_file, metadata_file
        ), "checks": checks, "manifest": manifest}

    try:
        metadata = pd.read_csv(metadata_path)
        npz_rows, arrays = [], {}
        skipped_object_keys = []

        # Carica in sicurezza gli array numerici. Le vecchie chiavi object
        # vengono registrate ma non deserializzate tramite pickle.
        with np.load(npz_path, allow_pickle=False) as archive:
            for key in archive.files:
                try:
                    array = np.asarray(archive[key])
                except ValueError as error:
                    if "Object arrays cannot be loaded" not in str(error):
                        raise
                    skipped_object_keys.append(key)
                    npz_rows.append({
                        "key": key,
                        "shape": "not_loaded",
                        "dtype": "legacy_object_array",
                        "nbytes_uncompressed": np.nan,
                    })
                    continue

                npz_rows.append({
                    "key": key,
                    "shape": str(tuple(array.shape)),
                    "dtype": str(array.dtype),
                    "nbytes_uncompressed": int(array.nbytes),
                })
                if key in {"X", "y", "labels", "commands", "sfreq", "dataset"}:
                    arrays[key] = array

        checks.append(check_row(
            spec.key,
            "legacy_object_arrays_not_deserialized",
            "input",
            "information",
            "no pickle deserialization",
            skipped_object_keys or "none_present",
            True,
            "Le chiavi object legacy sono ignorate; X, y e metadata CSV "
            "restano le fonti canoniche.",
        ))

        pd.DataFrame(npz_rows).to_csv(
            dataset_output / "npz_key_inventory.csv", index=False
        )

        required_keys = {"X", "y"}
        missing_keys = sorted(required_keys.difference(arrays))
        checks.append(check_row(
            spec.key, "required_npz_keys", "structure", "critical",
            sorted(required_keys), missing_keys or "all_present", not missing_keys,
            "X e y sono necessari per tutte le pipeline successive.",
        ))
        if missing_keys:
            raise ValueError(f"Missing required NPZ keys: {missing_keys}")

        X = arrays["X"]
        y_raw = np.asarray(arrays["y"]).reshape(-1)
        checks.append(check_row(
            spec.key, "X_is_three_dimensional", "structure", "critical",
            "(trials, channels, samples)", tuple(X.shape), X.ndim == 3,
            "La convenzione canonica è trials x channels x samples.",
        ))
        if X.ndim != 3:
            raise ValueError(f"X must be 3-D, observed {X.shape}")

        n_trials, n_channels, n_samples = map(int, X.shape)
        checks.extend([
            check_row(spec.key, "X_y_trial_count", "structure", "critical",
                      n_trials, len(y_raw), len(y_raw) == n_trials,
                      "Ogni epoca EEG deve avere esattamente un target."),
            check_row(spec.key, "X_metadata_row_count", "structure", "critical",
                      n_trials, len(metadata), len(metadata) == n_trials,
                      "I metadata devono essere allineati trial-wise con X."),
        ])

        y_numeric = pd.to_numeric(pd.Series(y_raw), errors="coerce")
        y_finite = bool(y_numeric.notna().all())
        y_integer = bool(
            y_finite and np.allclose(y_numeric.to_numpy(float),
                                     np.round(y_numeric.to_numpy(float)))
        )
        y = y_numeric.to_numpy(int) if y_integer else np.array([], dtype=int)
        class_ids = sorted(np.unique(y).tolist()) if y_integer else []
        contiguous = class_ids == list(range(len(class_ids)))
        checks.extend([
            check_row(spec.key, "finite_integer_targets", "target", "critical",
                      True, y_finite and y_integer, y_finite and y_integer,
                      "I target canonici devono essere ID interi finiti."),
            check_row(spec.key, "contiguous_target_ids", "target", "critical",
                      list(range(len(class_ids))), class_ids, contiguous,
                      "Gli ID devono essere contigui da 0 a K-1."),
        ])

        signal_finite = bool(array_is_finite_in_batches(X))
        checks.append(check_row(
            spec.key, "finite_eeg_samples", "signal", "critical",
            True, signal_finite, signal_finite,
            "NaN o inf negli array invalidano feature e training.",
        ))

        if "sfreq" in arrays:
            sfreq = float(np.asarray(arrays["sfreq"]).reshape(-1)[0])
            sfreq_source = "npz:sfreq"
        else:
            sfreq, sfreq_source = float("nan"), "missing"
        checks.append(check_row(
            spec.key, "valid_sampling_frequency", "signal", "critical",
            "> 0 Hz", sfreq, bool(np.isfinite(sfreq) and sfreq > 0),
            f"Sampling frequency source: {sfreq_source}.",
        ))

        if "subject" not in metadata.columns:
            local_subjects: list[str] = []
            checks.append(check_row(
                spec.key, "metadata_subject_column", "metadata", "critical",
                "subject", list(metadata.columns), False,
                "La generalizzazione subject-independent richiede subject IDs.",
            ))
        else:
            local_subjects = sorted(
                metadata["subject"].map(normalize_subject_id).dropna().unique().tolist(),
                key=mixed_sort_key,
            )
            valid_subjects = bool(local_subjects and all(
                subject.lower() not in {"", "nan", "none", "unknown"}
                for subject in local_subjects
            ))
            checks.append(check_row(
                spec.key, "valid_subject_identifiers", "metadata", "critical",
                True, local_subjects, valid_subjects,
                "Gli split LOSO dipendono da identificativi soggetto affidabili.",
            ))

        if "trial_index" in metadata.columns:
            trial_index = pd.to_numeric(metadata["trial_index"], errors="coerce")
            valid_trial_index = bool(
                trial_index.notna().all() and not trial_index.duplicated().any()
                and set(trial_index.astype(int)) == set(range(n_trials))
            )
        else:
            valid_trial_index = False
        checks.append(check_row(
            spec.key, "canonical_trial_index", "metadata", "critical",
            f"unique integers 0..{n_trials - 1}",
            "valid" if valid_trial_index else "missing_or_invalid",
            valid_trial_index,
            "trial_index collega predizioni, metadata e audit futuri.",
        ))

        if "label_id" in metadata.columns and y_integer and len(metadata) == n_trials:
            metadata_y = pd.to_numeric(metadata["label_id"], errors="coerce")
            label_id_match = bool(
                metadata_y.notna().all()
                and np.array_equal(metadata_y.to_numpy(int), y)
            )
        else:
            label_id_match = False
        checks.append(check_row(
            spec.key, "metadata_label_id_matches_npz_y", "metadata", "critical",
            True, label_id_match, label_id_match,
            "Impedisce disallineamento silenzioso tra target e trial EEG.",
        ))

        label_column = resolve_label_column(metadata)
        labels_from_npz = arrays.get("labels")
        metadata_labels = (
            metadata[label_column].map(normalize_label).to_numpy(str)
            if label_column is not None
            else np.array([str(value) for value in y_raw])
        )
        if labels_from_npz is not None and len(labels_from_npz) == len(metadata):
            npz_labels = np.array([normalize_label(v) for v in labels_from_npz])
            label_sequence_match = bool(np.array_equal(npz_labels, metadata_labels))
        else:
            label_sequence_match = labels_from_npz is None
        checks.append(check_row(
            spec.key, "npz_metadata_label_sequence", "metadata", "critical",
            True, label_sequence_match, label_sequence_match,
            "Se labels è presente nel NPZ deve coincidere trial-wise con i metadata.",
        ))

        class_frame = metadata.copy()
        class_frame["label_id"] = y if len(y) == len(class_frame) else np.nan
        class_frame["label"] = metadata_labels
        class_frame["frequency_hz"] = class_frame["label"].map(numeric_label)
        class_distribution = (
            class_frame.groupby(["label_id", "label", "frequency_hz"], dropna=False)
            .size().reset_index(name="n_trials").sort_values("label_id")
        )
        class_distribution["fraction"] = class_distribution["n_trials"] / n_trials
        class_distribution.to_csv(
            dataset_output / "class_distribution.csv", index=False
        )

        if "subject" in metadata.columns:
            metadata_subject = metadata.copy()
            metadata_subject["subject"] = metadata_subject["subject"].map(
                normalize_subject_id
            )
            metadata_subject["label_id"] = (
                y if len(y) == len(metadata_subject) else np.nan
            )
            metadata_subject["label"] = metadata_labels
            subject_distribution = (
                metadata_subject.groupby("subject", dropna=False)
                .size().reset_index(name="n_trials")
            )
            subject_distribution["fraction"] = subject_distribution["n_trials"] / n_trials
            subject_order = {
                subject: index for index, subject in enumerate(sorted(
                    subject_distribution["subject"].tolist(), key=mixed_sort_key
                ))
            }
            subject_distribution["_sort"] = subject_distribution["subject"].map(
                subject_order
            )
            subject_distribution = subject_distribution.sort_values("_sort").drop(
                columns="_sort"
            )
            subject_class = (
                metadata_subject.groupby(
                    ["subject", "label_id", "label"], dropna=False
                ).size().reset_index(name="n_trials")
            )
            subject_class["_subject_order"] = subject_class["subject"].map(
                subject_order
            )
            subject_class = subject_class.sort_values(
                ["_subject_order", "label_id"]
            ).drop(columns="_subject_order")
        else:
            subject_distribution = pd.DataFrame(
                columns=["subject", "n_trials", "fraction"]
            )
            subject_class = pd.DataFrame(
                columns=["subject", "label_id", "label", "n_trials"]
            )
        subject_distribution.to_csv(
            dataset_output / "subject_distribution.csv", index=False
        )
        subject_class.to_csv(
            dataset_output / "subject_class_distribution.csv", index=False
        )

        coverage = subject_coverage_table(spec, local_subjects, exclusion_reasons)
        coverage.to_csv(dataset_output / "subject_coverage.csv", index=False)
        missing_subjects = coverage.loc[
            coverage["coverage_status"] == "missing_from_local_extraction", "subject"
        ].astype(str).tolist()
        missing_reasons = coverage.loc[
            coverage["coverage_status"] == "missing_from_local_extraction",
            ["subject", "exclusion_reason", "reason_status"],
        ].to_dict(orient="records")

        label_registry = class_distribution[[
            "label_id", "label", "frequency_hz", "n_trials"
        ]].copy()
        if spec.key == "MAMEM1":
            def mamem_command(label: str) -> str | None:
                value = numeric_label(label)
                if not np.isfinite(value):
                    return None
                closest = min(
                    MAMEM_COMMAND_MAP,
                    key=lambda candidate: abs(float(candidate) - value),
                )
                return MAMEM_COMMAND_MAP[closest] if abs(float(closest) - value) < 0.02 else None

            label_registry["illustrative_command"] = label_registry["label"].map(
                mamem_command
            )
            label_registry["mapping_status"] = "illustrative_not_clinically_validated"
        else:
            label_registry["illustrative_command"] = None
            label_registry["mapping_status"] = (
                "benchmark_target_preserved_no_assistive_mapping_applied"
            )
        label_registry["input_semantics"] = (
            "target label only; stimulation frequency is not supplied as a model feature"
        )
        label_registry.to_csv(dataset_output / "label_registry.csv", index=False)

        n_classes = int(len(class_ids))
        checks.extend(historical_reference_checks(
            spec, (n_trials, n_channels, n_samples), len(local_subjects),
            n_classes, sfreq,
        ))
        critical_failed = [
            row for row in checks
            if row["severity"] == "critical" and not row["passed"]
        ]
        reference_failed = [
            row for row in checks
            if row["severity"] == "reference" and not row["passed"]
        ]
        status = (
            "invalid_structure" if critical_failed
            else "complete_with_reference_deviations" if reference_failed
            else "complete_and_validated"
        )

        figure_paths: list[str] = []
        figure_groups = [
            plot_class_distribution(
                class_distribution, spec.key, figures_dir, args.figure_dpi
            ),
            plot_subject_distribution(
                subject_distribution, spec.key, figures_dir, args.figure_dpi
            ) if not subject_distribution.empty else [],
            plot_subject_class_heatmap(
                subject_class, spec.key, figures_dir, args.figure_dpi
            ) or [],
        ]
        for paths in figure_groups:
            figure_paths.extend(str(path.resolve()) for path in paths)

        duration_seconds = (
            float(n_samples / sfreq) if np.isfinite(sfreq) and sfreq > 0 else None
        )
        registry = {
            "dataset": spec.key, "reference_family": spec.reference_family,
            "aliases": " | ".join(spec.aliases), "intended_role": spec.intended_role,
            "original_subjects": spec.original_subject_count,
            "local_subjects": len(local_subjects), "local_trials": n_trials,
            "local_channels": n_channels, "local_samples": n_samples,
            "local_classes": n_classes, "sfreq_hz": sfreq,
            "duration_seconds_samples_over_sfreq": duration_seconds,
            "missing_subjects": " | ".join(missing_subjects),
            "missing_subject_reasons": json.dumps(missing_reasons, ensure_ascii=False),
            "status": status, "local_root": str(root),
            "npz_sha256": npz_file["sha256"],
            "metadata_sha256": metadata_file["sha256"],
        }
        manifest = {
            "schema_version": "1.0",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": asdict(spec), "status": status, "local_root": str(root),
            "input_files": {"npz": npz_file, "metadata": metadata_file},
            "local_observation": {
                "shape_trials_channels_samples": [n_trials, n_channels, n_samples],
                "dtype": str(X.dtype),
                "uncompressed_signal_bytes": int(X.nbytes),
                "sampling_frequency_hz": sfreq,
                "sampling_frequency_source": sfreq_source,
                "duration_seconds_samples_over_sfreq": duration_seconds,
                "target_ids": class_ids, "n_classes": n_classes,
                "subjects": local_subjects, "n_subjects": len(local_subjects),
                "sessions": (
                    sorted(metadata["session"].astype(str).unique().tolist())
                    if "session" in metadata.columns else []
                ),
                "runs": (
                    sorted(metadata["run"].astype(str).unique().tolist())
                    if "run" in metadata.columns else []
                ),
            },
            "original_vs_local": {
                "original_subject_count": spec.original_subject_count,
                "local_subject_count": len(local_subjects),
                "missing_subjects_under_numeric_id_assumption": missing_subjects,
                "missing_subject_reason_records": missing_reasons,
                "historical_local_profile": {
                    "trials": spec.historical_local_trials,
                    "channels": spec.historical_local_channels,
                    "samples": spec.historical_local_samples,
                    "subjects": spec.historical_local_subject_count,
                },
            },
            "semantics": {
                "frequency_is_target_not_input_feature": True,
                "assistive_mapping_status": (
                    "illustrative_not_clinically_validated"
                    if spec.key == "MAMEM1"
                    else "not_applied_to_full_benchmark_target_set"
                ),
                "classification_result": False, "eda_result": False,
            },
            "validation_summary": {
                "critical_checks": sum(
                    row["severity"] == "critical" for row in checks
                ),
                "critical_failed": len(critical_failed),
                "reference_checks": sum(
                    row["severity"] == "reference" for row in checks
                ),
                "reference_deviations": len(reference_failed),
            },
            "generated_figures": figure_paths,
        }
        pd.DataFrame(checks).to_csv(
            dataset_output / "validation_checks.csv", index=False
        )
        write_json(manifest, dataset_output / "dataset_manifest.json")
        del X
        return {"registry": registry, "checks": checks, "manifest": manifest}
    except Exception as error:
        checks.append(check_row(
            spec.key, "inventory_exception", "runtime", "critical",
            "no exception", f"{type(error).__name__}: {error}", False,
            "Errore catturato per preservare lo stato nel registry.",
        ))
        pd.DataFrame(checks).to_csv(
            dataset_output / "validation_checks.csv", index=False
        )
        manifest = {
            "schema_version": "1.0",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": asdict(spec), "status": "invalid_or_unreadable",
            "local_root": str(root),
            "input_files": {"npz": npz_file, "metadata": metadata_file},
            "error": f"{type(error).__name__}: {error}",
        }
        write_json(manifest, dataset_output / "dataset_manifest.json")
        return {"registry": incomplete_result(
            spec, root, "invalid_or_unreadable", npz_file, metadata_file
        ), "checks": checks, "manifest": manifest}


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    preflight_output(output_dir, args.overwrite)
    exclusion_reasons = load_exclusion_reasons(args.exclusion_reasons)

    print("\n" + "=" * 88)
    print("SSVEP DATASET INVENTORY — ORIGINAL VS LOCAL EXTRACTION")
    print("=" * 88)
    print(f"Datasets:       {args.datasets}")
    print(f"Output:         {output_dir}")
    print(f"Content hashes: {'skipped' if args.skip_content_hash else 'SHA-256'}")
    print(f"Strict mode:    {args.strict}")

    results: list[dict[str, Any]] = []
    for dataset in args.datasets:
        spec = DATASET_SPECS[dataset]
        root = root_for_dataset(dataset, args)
        print(f"\n[{dataset}] reading {root.resolve()}", flush=True)
        result = inventory_dataset(
            spec, root, output_dir, exclusion_reasons, args
        )
        results.append(result)
        row = result["registry"]
        print(f"  status: {row['status']}", flush=True)
        if pd.notna(row["local_trials"]):
            print(
                "  local: "
                f"trials={int(row['local_trials'])}, "
                f"channels={int(row['local_channels'])}, "
                f"samples={int(row['local_samples'])}, "
                f"subjects={int(row['local_subjects'])}, "
                f"targets={int(row['local_classes'])}", flush=True,
            )
            print(
                f"  missing subjects: {row['missing_subjects'] or 'none detected'}",
                flush=True,
            )

    registry = pd.DataFrame([result["registry"] for result in results])
    registry["_order"] = registry["dataset"].map(
        {dataset: index for index, dataset in enumerate(DATASET_ORDER)}
    )
    registry = registry.sort_values("_order").drop(columns="_order")
    registry.to_csv(output_dir / "ssvep_dataset_registry.csv", index=False)

    all_checks = pd.DataFrame([
        row for result in results for row in result["checks"]
    ])
    all_checks.to_csv(output_dir / "all_validation_checks.csv", index=False)

    family_registry = pd.DataFrame([
        {
            "reference_family": spec.reference_family,
            "canonical_dataset_key": spec.key,
            "aliases": " | ".join(spec.aliases),
            "count_as_independent_datasets": 1,
            "interpretation": (
                "Aliases are names for the same reference family and must not "
                "be counted as independent datasets."
            ),
        }
        for spec in DATASET_SPECS.values() if spec.key in args.datasets
    ])
    family_registry.to_csv(
        output_dir / "ssvep_dataset_family_registry.csv", index=False
    )

    global_figure_paths = plot_global_structure(
        registry, output_dir / "figures", args.figure_dpi
    ) or []
    critical_failures = all_checks[
        (all_checks["severity"] == "critical")
        & (~all_checks["passed"].astype(bool))
    ] if not all_checks.empty else all_checks
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "read_only_ssvep_dataset_inventory_and_provenance",
        "command": sys.argv, "datasets": args.datasets,
        "status_by_dataset": {
            row["dataset"]: row["status"] for row in registry.to_dict(orient="records")
        },
        "critical_failure_count": int(len(critical_failures)),
        "interpretation_contract": {
            "original_and_local_dataset_characteristics_are_separate": True,
            "nakanishi_and_12jfpm_are_same_reference_family": True,
            "wang2016_and_wang2017_benchmark_aliases_are_not_independent": True,
            "frequency_is_target_not_input_feature": True,
            "eda_is_not_classification_performance": True,
            "assistive_command_mapping_is_illustrative": True,
            "missing_subject_reason_must_have_documentary_evidence": True,
        },
        "global_figures": [str(path.resolve()) for path in global_figure_paths],
        "python": sys.version, "platform": platform.platform(),
    }
    write_json(manifest, output_dir / "ssvep_inventory_manifest.json")

    print("\n" + "=" * 88)
    print("SSVEP INVENTORY COMPLETATO")
    print("=" * 88)
    print(registry[[
        "dataset", "original_subjects", "local_subjects", "local_trials",
        "local_channels", "local_samples", "local_classes", "status",
    ]].to_string(index=False))
    print(f"\nResults: {output_dir}")
    print(
        "Interpretation reminder: dataset structure and PSD/EDA do not "
        "constitute classification results."
    )
    if args.strict and not critical_failures.empty:
        raise RuntimeError(
            "Controlli strutturali SSVEP falliti:\n"
            + critical_failures[[
                "dataset", "check", "expected", "observed", "detail"
            ]].to_string(index=False)
        )


if __name__ == "__main__":
    main()
