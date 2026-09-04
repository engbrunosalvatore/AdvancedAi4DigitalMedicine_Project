#!/usr/bin/env python3

# ======================================================================
# 9 - MI RESULTS REGISTRY E CONFRONTO REPORT-READY
# ======================================================================
# Progetto:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# SCOPO
# -----
# Questo script NON addestra modelli e NON seleziona iperparametri. Legge gli
# artefatti prodotti dai codici sperimentali, ne controlla completezza e
# confrontabilità e costruisce un'unica base dati tracciabile per il report.
#
# Sorgenti previste:
#
#   codice 5  -> EEG flattenato + Logistic Regression / XGBoost
#   codice 6  -> FBCSP + LDA / Logistic Regression / XGBoost
#   codice 8  -> MDM / Tangent Space (opzionale finché incompleto)
#   codice 13 -> EEGNet repeated runs + seed ensemble
#
# PRINCIPIO FONDAMENTALE
# ----------------------
# Un numero entra nelle tabelle soltanto se è collegabile a:
#
#   modello -> protocollo -> file metriche -> predizioni -> manifest
#
# Ogni predizione viene ricondotta a canonical_trial_index. Modelli dello
# stesso protocollo sono considerati trial-comparable soltanto se condividono
# lo stesso hash di:
#
#   (canonical_trial_index, y_true, subject, session)
#
# CROSS-SESSION E LOSO
# --------------------
# Le tabelle e le figure sono sempre separate per protocollo:
#
# - cross_session: train=0train, test=1test, stessi soggetti;
# - loso: un soggetto completamente escluso in ogni outer fold.
#
# Lo script non produce classifiche tra protocolli e non interpreta la
# differenza tra le loro accuracy come confronto diretto tra metodi.
#
# EEGNET
# ------
# EEGNet genera due risultati distinti:
#
# 1. eegnet_repeated:
#    risultato PRIMARIO. Ogni metrica pooled è media tra i run e la sua SD
#    descrive la dispersione tra run. Per i test subject-level viene usata la
#    media, per soggetto, delle metriche dei run.
#
# 2. eegnet_ensemble:
#    risultato SECONDARIO. Le probabilità dei modelli vengono mediate. Non è
#    inserito automaticamente nei test primari perché usa cinque modelli in
#    inferenza e non è equivalente a un singolo estimatore classico.
#
# Nella pipeline corrente cambiano sia seed sia inner-validation fold. La
# dispersione EEGNet deve quindi essere descritta come robustezza congiunta a
# seed e validation split, non come pura varianza stocastica del seed.
#
# OUTPUT PRINCIPALI
# -----------------
# results_new/report_assets/mi_model_comparison/
#
#   experiment_inventory.csv
#       Stato di ogni esperimento: complete, missing, cancelled/partial,
#       invalid. Un esperimento incompleto non entra nei confronti.
#
#   source_artifact_registry.csv
#       Percorso, ruolo, dimensione, timestamp e SHA-256 dei file utilizzati.
#
#   comparability_checks.csv
#       Conteggi, unicità dei trial, soggetti, sessioni, probabilità finite e
#       identità dei trial tra modelli.
#
#   overall_metrics_long.csv
#       Point estimate armonizzati per modello/protocollo.
#
#   subject_metrics_long.csv
#       Una riga per soggetto e modello; è l'input naturale dei test appaiati.
#
#   statistical_input_primary_long.csv
#       Formato tidy protocol/model/subject/metric/value per il codice 10.
#
#   subject_bootstrap_ci.csv
#       Media, SD e percentile bootstrap CI 95%, usando il soggetto come unità.
#
#   claim_to_evidence.csv
#       Mappa claim -> script -> output -> stato -> limitazione interpretativa.
#
#   report_numbers.json
#       Dizionario stabile dei numeri da usare durante la riscrittura.
#
#   report_ready_summary.md
#       Tabelle Markdown e caveat già pronti per il report.
#
#   tables/ e figures/
#       Tabelle primary/extended e figure PNG+PDF separate per protocollo.
#
# STATO RIEMANNIAN
# ----------------
# Il codice 8 è opzionale. Se la directory è assente, parziale oppure termina
# con _CANCELLED, viene registrata ma nessun numero parziale viene importato.
# Quando l'esperimento sarà completato, il codice 9 potrà essere rieseguito
# senza cambiare lo schema del report.
#
# ESECUZIONE RACCOMANDATA
# -----------------------
# python 9-compare_classical_models.py \
#   --baseline-dir results_new/mi/baseline_simple_gpu_full \
#   --fbcsp-dir results_new/mi/fbcsp_complete_seed42 \
#   --riemannian-dir results_new/mi/riemannian_complete_seed42 \
#   --eegnet-dir results_new/mi/eegnet_complete_seed42_46 \
#   --output-dir results_new/report_assets/mi_model_comparison \
#   --protocols cross_session loso \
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
# COSTANTI
# ----------------------------------------------------------------------

PROTOCOLS = ["cross_session", "loso", "subjectwise_cross_session"]
EXPECTED_TRIALS = {
    "cross_session": 2592,
    "loso": 5184,
    "subjectwise_cross_session": 2592,
}
EXPECTED_SUBJECTS = list(range(1, 10))
CHANCE_LEVEL = 0.25

METRICS = [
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
HIGHER_IS_BETTER = {
    "accuracy": True,
    "balanced_accuracy": True,
    "macro_f1": True,
    "weighted_f1": True,
    "kappa": True,
    "macro_ovr_roc_auc": True,
    "log_loss": False,
    "multiclass_brier": False,
    "ece": False,
}

DEFAULT_BASELINE_DIR = Path("results_new/mi/baseline_simple_gpu_full")
DEFAULT_FBCSP_DIR = Path("results_new/mi/fbcsp_complete_seed42")
DEFAULT_RIEMANNIAN_DIR = Path("results_new/mi/riemannian_complete_seed42")
DEFAULT_EEGNET_DIR = Path("results_new/mi/eegnet_complete_seed42_46")
DEFAULT_OUTPUT_DIR = Path("results_new/report_assets/mi_model_comparison")


@dataclass(frozen=True)
class ModelSpec:
    """Descrizione stabile di un risultato atteso nel registry."""

    model_id: str
    display_name: str
    family: str
    representation: str
    classifier: str
    role: str
    source_script: str
    source_key: str
    primary_for_report: bool
    required_by_default: bool = False
    result_type: str = "single_model"


MODEL_SPECS = [
    ModelSpec(
        "raw_lr", "Flattened LR", "flattened", "8-30 Hz epoch flattened",
        "Logistic Regression", "generic baseline", "5-baseline_simple.py",
        "logistic_regression", True, True,
    ),
    ModelSpec(
        "raw_xgboost", "Flattened XGBoost", "flattened",
        "8-30 Hz epoch flattened", "XGBoost", "generic classifier ablation",
        "5-baseline_simple.py", "xgboost", False,
    ),
    ModelSpec(
        "fbcsp_lda", "FBCSP + LDA", "fbcsp",
        "Filter-bank CSP + mutual information", "LDA",
        "primary EEG-specific classical baseline", "6-baseline_fbcsp.py",
        "lda", True, True,
    ),
    ModelSpec(
        "fbcsp_lr", "FBCSP + LR", "fbcsp",
        "Filter-bank CSP + mutual information", "Logistic Regression",
        "classifier ablation", "6-baseline_fbcsp.py",
        "logistic_regression", False,
    ),
    ModelSpec(
        "fbcsp_xgboost", "FBCSP + XGBoost", "fbcsp",
        "Filter-bank CSP + mutual information", "XGBoost",
        "classifier ablation", "6-baseline_fbcsp.py", "xgboost", False,
    ),
    ModelSpec(
        "riemann_mdm", "Riemannian MDM", "riemannian",
        "Centered OAS covariance", "Minimum Distance to Mean",
        "primary Riemannian baseline", "8-baseline_riemannian.py",
        "mdm", True,
    ),
    ModelSpec(
        "riemann_ts_lda", "Tangent Space + LDA", "riemannian",
        "Centered OAS covariance + Tangent Space", "LDA",
        "classifier ablation", "8-baseline_riemannian.py", "ts_lda", False,
    ),
    ModelSpec(
        "riemann_ts_lr", "Tangent Space + LR", "riemannian",
        "Centered OAS covariance + Tangent Space", "Logistic Regression",
        "primary Riemannian tangent baseline", "8-baseline_riemannian.py",
        "ts_lr", True,
    ),
    ModelSpec(
        "riemann_ts_xgboost", "Tangent Space + XGBoost", "riemannian",
        "Centered OAS covariance + Tangent Space", "XGBoost",
        "classifier ablation", "8-baseline_riemannian.py",
        "ts_xgboost", False,
    ),
    ModelSpec(
        "eegnet_repeated", "EEGNet repeated runs", "deep_learning",
        "EEGNet temporal-spatial-separable convolutions", "EEGNet",
        "primary deep model", "13-eegnet_baseline.py", "repeated",
        True, True, "repeated_run_mean",
    ),
    ModelSpec(
        "eegnet_ensemble", "EEGNet seed ensemble", "deep_learning",
        "EEGNet soft-voting across repeated runs", "EEGNet ensemble",
        "secondary ensemble analysis", "13-eegnet_baseline.py", "ensemble",
        False, False, "soft_voting_ensemble",
    ),
]
SPEC_BY_ID = {spec.model_id: spec for spec in MODEL_SPECS}
MODEL_ORDER = [spec.model_id for spec in MODEL_SPECS]


# ----------------------------------------------------------------------
# ARGOMENTI
# ----------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Registry tracciabile e confronto report-ready dei modelli MI "
            "senza addestramento o selezione sul test."
        )
    )
    parser.add_argument("--baseline-dir", "--baseline_dir", dest="baseline_dir",
                        type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--fbcsp-dir", "--fbcsp_dir", dest="fbcsp_dir",
                        type=Path, default=DEFAULT_FBCSP_DIR)
    parser.add_argument("--riemannian-dir", "--riemannian_dir",
                        dest="riemannian_dir", type=Path,
                        default=DEFAULT_RIEMANNIAN_DIR)
    parser.add_argument("--eegnet-dir", "--eegnet_dir", dest="eegnet_dir",
                        type=Path, default=DEFAULT_EEGNET_DIR)
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir",
                        type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--protocols", nargs="+", choices=PROTOCOLS,
        default=["cross_session", "loso"],
    )
    parser.add_argument(
        "--required-models", nargs="+",
        default=[
            spec.model_id for spec in MODEL_SPECS if spec.required_by_default
        ],
        help=(
            "Modelli che devono essere completi in --strict. Riemannian non è "
            "richiesto finché l'esperimento è esplicitamente incompleto."
        ),
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--figure-dpi", type=int, default=300)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    unknown = sorted(set(args.required_models).difference(SPEC_BY_ID))
    if unknown:
        parser.error(f"Modelli richiesti sconosciuti: {unknown}")
    if args.bootstrap_iterations < 100:
        parser.error("--bootstrap-iterations deve essere >= 100.")
    args.protocols = list(dict.fromkeys(args.protocols))
    return args


# ----------------------------------------------------------------------
# SUPPORTO FILE, JSON E HASH
# ----------------------------------------------------------------------

def json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    raise TypeError(f"Tipo non serializzabile: {type(value).__name__}")


def json_sanitize(value: Any) -> Any:
    """Converte ricorsivamente NaN/inf in ``None`` per JSON standard."""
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
            json_sanitize(payload),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
            default=json_default,
        ),
        encoding="utf-8",
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def preflight_output(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output non vuoto: {path}. Usare --overwrite per rigenerare "
                "soltanto gli asset del codice 9."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def save_figure_pair(
    figure: plt.Figure, directory: Path, stem: str, dpi: int
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    png = directory / f"{stem}.png"
    pdf = directory / f"{stem}.pdf"
    figure.savefig(png, dpi=dpi, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return [png, pdf]


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No complete results available._"
    display = frame.copy().fillna("")
    headers = [str(value) for value in display.columns]
    rows = [headers, ["---"] * len(headers)]
    for values in display.astype(str).itertuples(index=False, name=None):
        rows.append([value.replace("|", "\\|") for value in values])
    return "\n".join(
        "| " + " | ".join(row) + " |" for row in rows
    )


def prepare_artifact_row(
    path: Path,
    protocol: str,
    model_id: str,
    role: str,
) -> dict[str, Any]:
    exists = path.is_file()
    return {
        "protocol": protocol,
        "model_id": model_id,
        "artifact_role": role,
        "path": str(path),
        "exists": exists,
        "size_bytes": int(path.stat().st_size) if exists else np.nan,
        "modified_utc": (
            datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
            if exists else None
        ),
        "sha256": sha256_file(path) if exists else None,
    }


# ----------------------------------------------------------------------
# ARMONIZZAZIONE DELLE METRICHE
# ----------------------------------------------------------------------

METRIC_ALIASES = {
    "cohen_kappa": "kappa",
    "roc_auc_ovr_macro": "macro_ovr_roc_auc",
    "roc_auc_macro_ovr": "macro_ovr_roc_auc",
}


def canonicalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.rename(columns={
        key: value for key, value in METRIC_ALIASES.items()
        if key in frame.columns and value not in frame.columns
    }).copy()
    for metric in METRICS:
        if metric not in output.columns:
            output[metric] = np.nan
    return output


def boolean_series(series: pd.Series) -> pd.Series:
    """Interpreta esplicitamente bool, 0/1 e stringhe True/False."""
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False).astype(bool)
    normalized = series.astype(str).str.strip().str.lower()
    return normalized.isin({"true", "1", "yes", "y", "passed"})


def finite_metric_checks(frame: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    for metric in ["accuracy", "balanced_accuracy", "macro_f1", "kappa"]:
        if metric not in frame.columns or not np.isfinite(
            pd.to_numeric(frame[metric], errors="coerce")
        ).all():
            issues.append(f"non_finite_{metric}")
    return issues


def dataset_hash_from_manifest(manifest: dict[str, Any]) -> str | None:
    candidates = [
        manifest.get("canonical_dataset_sha256"),
        manifest.get("source", {}).get("canonical_dataset_sha256"),
        manifest.get("source", {}).get("canonical_dataset_hash"),
    ]
    for value in candidates:
        if value:
            return str(value)
    return None


def trial_key_hash(predictions: pd.DataFrame) -> str:
    keys = predictions[
        ["canonical_trial_index", "y_true", "subject", "session"]
    ].drop_duplicates().sort_values("canonical_trial_index")
    payload = keys.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ----------------------------------------------------------------------
# PERCORSI DELLE DIVERSE FAMIGLIE
# ----------------------------------------------------------------------

def root_for_family(spec: ModelSpec, args: argparse.Namespace) -> Path:
    return {
        "flattened": args.baseline_dir,
        "fbcsp": args.fbcsp_dir,
        "riemannian": args.riemannian_dir,
        "deep_learning": args.eegnet_dir,
    }[spec.family]


def global_completion_marker(spec: ModelSpec, root: Path) -> Path | None:
    if spec.family == "fbcsp":
        return root / "global_protocol_classifier_summary.csv"
    if spec.family == "riemannian":
        return root / "global_protocol_model_summary.csv"
    if spec.family == "deep_learning":
        return root / "global_protocol_summary.csv"
    return None


def classical_paths(
    spec: ModelSpec, protocol: str, root: Path
) -> dict[str, Path]:
    directory = root / protocol / spec.source_key
    if spec.family == "flattened":
        metrics_name = "metrics_overall.csv"
        units_name = "outer_unit_metrics.csv"
    else:
        metrics_name = "overall_metrics.csv"
        units_name = "unit_metrics.csv"
    return {
        "directory": directory,
        "metrics": directory / metrics_name,
        "subject_metrics": directory / "subject_metrics.csv",
        "predictions": directory / "predictions.csv",
        "unit_metrics": directory / units_name,
        "manifest": directory / "run_manifest.json",
    }


def cancelled_or_partial_root(root: Path) -> Path | None:
    candidates = [
        Path(str(root) + "_CANCELLED"),
        Path(str(root) + "_cancelled"),
        Path(str(root) + "_PARTIAL"),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


# ----------------------------------------------------------------------
# VALIDAZIONE DELLE PREDIZIONI
# ----------------------------------------------------------------------

def validate_predictions(
    predictions: pd.DataFrame,
    protocol: str,
    model_id: str,
    repeated_seeds: int | None = None,
) -> tuple[list[dict[str, Any]], list[str], str | None]:
    checks: list[dict[str, Any]] = []
    issues: list[str] = []
    required = [
        "canonical_trial_index", "subject", "session", "y_true", "y_pred"
    ]
    missing = [column for column in required if column not in predictions.columns]
    checks.append({
        "protocol": protocol,
        "model_id": model_id,
        "check": "prediction_required_columns",
        "expected": ",".join(required),
        "observed": ",".join(missing) if missing else "all_present",
        "passed": not missing,
    })
    if missing:
        return checks, [f"missing_prediction_columns:{missing}"], None

    expected_unique = EXPECTED_TRIALS[protocol]
    unique_trials = predictions["canonical_trial_index"].nunique()
    checks.append({
        "protocol": protocol,
        "model_id": model_id,
        "check": "unique_outer_test_trials",
        "expected": expected_unique,
        "observed": unique_trials,
        "passed": unique_trials == expected_unique,
    })
    if unique_trials != expected_unique:
        issues.append("unexpected_unique_trial_count")

    if repeated_seeds is None:
        expected_rows = expected_unique
        duplicates = int(predictions["canonical_trial_index"].duplicated().sum())
        passed_rows = len(predictions) == expected_rows and duplicates == 0
        observed_repetitions = 1
    else:
        expected_rows = expected_unique * repeated_seeds
        if "seed" not in predictions.columns:
            issues.append("missing_seed_column")
            observed_repetitions = 0
            passed_rows = False
        else:
            repetitions = predictions.groupby("canonical_trial_index")["seed"].nunique()
            observed_repetitions = int(repetitions.min()) if len(repetitions) else 0
            passed_rows = (
                len(predictions) == expected_rows
                and (repetitions == repeated_seeds).all()
                and not predictions.duplicated(
                    ["seed", "canonical_trial_index"]
                ).any()
            )
    checks.append({
        "protocol": protocol,
        "model_id": model_id,
        "check": "prediction_rows_and_repetitions",
        "expected": f"rows={expected_rows}; repetitions={repeated_seeds or 1}",
        "observed": f"rows={len(predictions)}; repetitions={observed_repetitions}",
        "passed": passed_rows,
    })
    if not passed_rows:
        issues.append("prediction_repetition_or_duplicate_error")

    truth_consistency = bool(
        predictions.groupby("canonical_trial_index")["y_true"].nunique().max() == 1
    )
    checks.append({
        "protocol": protocol,
        "model_id": model_id,
        "check": "truth_consistent_across_repetitions",
        "expected": True,
        "observed": truth_consistency,
        "passed": truth_consistency,
    })
    if not truth_consistency:
        issues.append("inconsistent_y_true_across_repetitions")

    subjects = sorted(pd.to_numeric(predictions["subject"]).astype(int).unique().tolist())
    checks.append({
        "protocol": protocol,
        "model_id": model_id,
        "check": "subject_set",
        "expected": str(EXPECTED_SUBJECTS),
        "observed": str(subjects),
        "passed": subjects == EXPECTED_SUBJECTS,
    })
    if subjects != EXPECTED_SUBJECTS:
        issues.append("unexpected_subject_set")

    if protocol in ["cross_session", "subjectwise_cross_session"]:
        sessions = sorted(predictions["session"].astype(str).unique().tolist())
        session_passed = sessions == ["1test"]
        checks.append({
            "protocol": protocol,
            "model_id": model_id,
            "check": "cross_session_outer_test_session",
            "expected": "['1test']",
            "observed": str(sessions),
            "passed": session_passed,
        })
        if not session_passed:
            issues.append("unexpected_cross_session_test_session")

    probability_columns = [
        column for column in predictions.columns if column.startswith("prob_")
    ]
    finite_probability = bool(
        probability_columns
        and np.isfinite(predictions[probability_columns].to_numpy(float)).all()
    )
    probability_sum_passed = False
    if finite_probability:
        sums = predictions[probability_columns].sum(axis=1).to_numpy(float)
        probability_sum_passed = bool(np.allclose(sums, 1.0, atol=1e-5))
    checks.extend([
        {
            "protocol": protocol,
            "model_id": model_id,
            "check": "finite_probability_matrix",
            "expected": True,
            "observed": finite_probability,
            "passed": finite_probability,
        },
        {
            "protocol": protocol,
            "model_id": model_id,
            "check": "probabilities_sum_to_one",
            "expected": True,
            "observed": probability_sum_passed,
            "passed": probability_sum_passed,
        },
    ])
    if not finite_probability:
        issues.append("missing_or_nonfinite_probabilities")
    if not probability_sum_passed:
        issues.append("probabilities_do_not_sum_to_one")

    return checks, issues, trial_key_hash(predictions)


# ----------------------------------------------------------------------
# CARICAMENTO MODELLI CLASSICI
# ----------------------------------------------------------------------

def base_inventory_row(
    spec: ModelSpec, protocol: str, root: Path
) -> dict[str, Any]:
    return {
        **asdict(spec),
        "protocol": protocol,
        "source_root": str(root),
        "status": "not_checked",
        "status_detail": None,
        "included_in_comparison": False,
        "trial_key_sha256": None,
        "dataset_sha256": None,
        "metrics_file": None,
        "subject_metrics_file": None,
        "predictions_file": None,
        "manifest_file": None,
    }


def load_classical_result(
    spec: ModelSpec,
    protocol: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    root = root_for_family(spec, args).resolve()
    inventory = base_inventory_row(spec, protocol, root)
    marker = global_completion_marker(spec, root)
    cancelled = cancelled_or_partial_root(root)
    if not root.exists():
        if cancelled is not None:
            inventory.update({
                "status": "cancelled_or_partial",
                "status_detail": f"partial root preserved at {cancelled}",
            })
        else:
            inventory.update({"status": "missing", "status_detail": "source root absent"})
        return {"inventory": inventory, "checks": [], "artifacts": []}
    if marker is not None and not marker.is_file():
        inventory.update({
            "status": "cancelled_or_partial",
            "status_detail": f"global completion marker missing: {marker.name}",
        })
        return {"inventory": inventory, "checks": [], "artifacts": []}

    paths = classical_paths(spec, protocol, root)
    inventory.update({
        "metrics_file": str(paths["metrics"]),
        "subject_metrics_file": str(paths["subject_metrics"]),
        "predictions_file": str(paths["predictions"]),
        "manifest_file": str(paths["manifest"]),
    })
    required_paths = [
        paths["metrics"], paths["subject_metrics"],
        paths["predictions"], paths["manifest"],
    ]
    missing = [path.name for path in required_paths if not path.is_file()]
    artifacts = [
        prepare_artifact_row(paths["metrics"], protocol, spec.model_id, "overall_metrics"),
        prepare_artifact_row(paths["subject_metrics"], protocol, spec.model_id, "subject_metrics"),
        prepare_artifact_row(paths["predictions"], protocol, spec.model_id, "predictions"),
        prepare_artifact_row(paths["manifest"], protocol, spec.model_id, "run_manifest"),
        prepare_artifact_row(paths["unit_metrics"], protocol, spec.model_id, "unit_metrics"),
    ]
    if marker is not None:
        artifacts.append(
            prepare_artifact_row(
                marker, protocol, spec.model_id, "global_completion_marker"
            )
        )
    if missing:
        inventory.update({
            "status": "partial_incomplete",
            "status_detail": f"missing required files: {missing}",
        })
        return {"inventory": inventory, "checks": [], "artifacts": artifacts}

    try:
        overall = canonicalize_columns(pd.read_csv(paths["metrics"]))
        subjects = canonicalize_columns(pd.read_csv(paths["subject_metrics"]))
        predictions = pd.read_csv(paths["predictions"])
        manifest = safe_read_json(paths["manifest"])
        issues = finite_metric_checks(overall)
        if len(overall) != 1:
            issues.append("overall_metrics_must_have_one_row")
        if "subject" not in subjects.columns or sorted(
            pd.to_numeric(subjects.get("subject", pd.Series(dtype=float)), errors="coerce")
            .dropna().astype(int).unique().tolist()
        ) != EXPECTED_SUBJECTS:
            issues.append("subject_metrics_missing_or_incomplete")
        checks, prediction_issues, key_hash = validate_predictions(
            predictions, protocol, spec.model_id
        )
        issues.extend(prediction_issues)
        dataset_hash = dataset_hash_from_manifest(manifest)
        inventory.update({
            "trial_key_sha256": key_hash,
            "dataset_sha256": dataset_hash,
        })
        if issues:
            inventory.update({
                "status": "invalid",
                "status_detail": "; ".join(sorted(set(issues))),
            })
            return {
                "inventory": inventory, "checks": checks,
                "artifacts": artifacts,
            }

        row = overall.iloc[0]
        overall_record = {
            "protocol": protocol,
            "model_id": spec.model_id,
            "display_name": spec.display_name,
            "family": spec.family,
            "representation": spec.representation,
            "classifier": spec.classifier,
            "role": spec.role,
            "result_type": spec.result_type,
            "primary_for_report": spec.primary_for_report,
            "eligible_for_primary_statistics": spec.primary_for_report,
            "n_trials": int(row.get("n_trials", len(predictions))),
            "n_subjects": int(subjects["subject"].nunique()),
            "n_seeds": 1,
            "source_script": spec.source_script,
            "source_metrics_file": str(paths["metrics"]),
            "source_predictions_file": str(paths["predictions"]),
            **{metric: float(row[metric]) if pd.notna(row[metric]) else np.nan
               for metric in METRICS},
            **{f"{metric}_run_sd": np.nan for metric in METRICS},
        }
        subject_records = subjects[["subject", *METRICS]].copy()
        subject_records.insert(0, "model_id", spec.model_id)
        subject_records.insert(0, "protocol", protocol)
        subject_records["display_name"] = spec.display_name
        subject_records["family"] = spec.family
        subject_records["role"] = spec.role
        subject_records["result_type"] = spec.result_type
        subject_records["primary_for_report"] = spec.primary_for_report
        subject_records["n_seeds"] = 1
        subject_records["source_file"] = str(paths["subject_metrics"])
        inventory.update({
            "status": "complete_and_validated",
            "status_detail": "all required artifacts and trial checks passed",
            "included_in_comparison": True,
        })
        return {
            "inventory": inventory,
            "checks": checks,
            "artifacts": artifacts,
            "overall": overall_record,
            "subjects": subject_records,
        }
    except Exception as error:  # registry must preserve the failure reason
        inventory.update({
            "status": "invalid",
            "status_detail": f"{type(error).__name__}: {error}",
        })
        return {"inventory": inventory, "checks": [], "artifacts": artifacts}


# ----------------------------------------------------------------------
# CARICAMENTO EEGNET REPEATED ED ENSEMBLE
# ----------------------------------------------------------------------

def eegnet_common_paths(root: Path, protocol: str) -> dict[str, Path]:
    directory = root / protocol
    return {
        "directory": directory,
        "seed_metrics": directory / "seed_aggregate_metrics.csv",
        "subject_seed_metrics": directory / "subject_seed_metrics.csv",
        "predictions_all_seeds": directory / "predictions_all_seeds.csv",
        "ensemble_metrics": directory / "ensemble_metrics.csv",
        "ensemble_subject_metrics": directory / "ensemble_subject_metrics.csv",
        "ensemble_predictions": directory / "ensemble_predictions.csv",
        "validation_checks": directory / "validation_checks.csv",
        "protocol_manifest": directory / "protocol_manifest.json",
        "run_manifest": root / "eegnet_run_manifest.json",
        "global_marker": root / "global_protocol_summary.csv",
    }


def load_eegnet_repeated(
    spec: ModelSpec, protocol: str, args: argparse.Namespace
) -> dict[str, Any]:
    root = args.eegnet_dir.resolve()
    inventory = base_inventory_row(spec, protocol, root)
    paths = eegnet_common_paths(root, protocol)
    required = [
        paths["global_marker"], paths["seed_metrics"],
        paths["subject_seed_metrics"], paths["predictions_all_seeds"],
        paths["validation_checks"], paths["protocol_manifest"],
        paths["run_manifest"],
    ]
    inventory.update({
        "metrics_file": str(paths["seed_metrics"]),
        "subject_metrics_file": str(paths["subject_seed_metrics"]),
        "predictions_file": str(paths["predictions_all_seeds"]),
        "manifest_file": str(paths["run_manifest"]),
    })
    artifacts = [
        prepare_artifact_row(path, protocol, spec.model_id, role)
        for role, path in [
            ("global_completion_marker", paths["global_marker"]),
            ("seed_aggregate_metrics", paths["seed_metrics"]),
            ("subject_seed_metrics", paths["subject_seed_metrics"]),
            ("predictions_all_seeds", paths["predictions_all_seeds"]),
            ("validation_checks", paths["validation_checks"]),
            ("protocol_manifest", paths["protocol_manifest"]),
            ("run_manifest", paths["run_manifest"]),
        ]
    ]
    if not root.exists():
        inventory.update({"status": "missing", "status_detail": "source root absent"})
        return {"inventory": inventory, "checks": [], "artifacts": artifacts}
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        inventory.update({
            "status": "partial_incomplete",
            "status_detail": f"missing required files: {missing}",
        })
        return {"inventory": inventory, "checks": [], "artifacts": artifacts}
    try:
        seed_metrics = canonicalize_columns(pd.read_csv(paths["seed_metrics"]))
        subject_seed = canonicalize_columns(pd.read_csv(paths["subject_seed_metrics"]))
        predictions = pd.read_csv(paths["predictions_all_seeds"])
        validation = pd.read_csv(paths["validation_checks"])
        manifest = safe_read_json(paths["run_manifest"])
        issues = finite_metric_checks(seed_metrics)
        n_seeds = int(seed_metrics["seed"].nunique())
        if n_seeds < 2:
            issues.append("eegnet_requires_multiple_seeds")
        validation_passed = (
            "passed" in validation.columns
            and len(validation) > 0
            and boolean_series(validation["passed"]).all()
        )
        if not validation_passed:
            issues.append("upstream_eegnet_validation_checks_failed")
        if sorted(subject_seed["subject"].astype(int).unique().tolist()) != EXPECTED_SUBJECTS:
            issues.append("subject_seed_metrics_incomplete_subject_set")
        expected_subject_rows = len(EXPECTED_SUBJECTS) * n_seeds
        if len(subject_seed) != expected_subject_rows:
            issues.append("subject_seed_metrics_unexpected_row_count")
        checks, prediction_issues, key_hash = validate_predictions(
            predictions, protocol, spec.model_id, repeated_seeds=n_seeds
        )
        issues.extend(prediction_issues)
        inventory.update({
            "trial_key_sha256": key_hash,
            "dataset_sha256": dataset_hash_from_manifest(manifest),
        })
        if issues:
            inventory.update({
                "status": "invalid",
                "status_detail": "; ".join(sorted(set(issues))),
            })
            return {"inventory": inventory, "checks": checks, "artifacts": artifacts}

        means = seed_metrics[METRICS].mean(axis=0)
        standard_deviations = seed_metrics[METRICS].std(axis=0, ddof=1)
        overall_record = {
            "protocol": protocol,
            "model_id": spec.model_id,
            "display_name": spec.display_name,
            "family": spec.family,
            "representation": spec.representation,
            "classifier": spec.classifier,
            "role": spec.role,
            "result_type": spec.result_type,
            "primary_for_report": True,
            "eligible_for_primary_statistics": True,
            "n_trials": int(seed_metrics["n_trials"].iloc[0]),
            "n_subjects": len(EXPECTED_SUBJECTS),
            "n_seeds": n_seeds,
            "source_script": spec.source_script,
            "source_metrics_file": str(paths["seed_metrics"]),
            "source_predictions_file": str(paths["predictions_all_seeds"]),
            **{metric: float(means[metric]) for metric in METRICS},
            **{
                f"{metric}_run_sd": float(standard_deviations[metric])
                for metric in METRICS
            },
        }
        grouped_mean = subject_seed.groupby("subject", as_index=False)[METRICS].mean()
        grouped_sd = subject_seed.groupby("subject", as_index=False)[METRICS].std(ddof=1)
        grouped_sd = grouped_sd.rename(
            columns={metric: f"{metric}_run_sd" for metric in METRICS}
        )
        subject_records = grouped_mean.merge(grouped_sd, on="subject", how="left")
        subject_records.insert(0, "model_id", spec.model_id)
        subject_records.insert(0, "protocol", protocol)
        subject_records["display_name"] = spec.display_name
        subject_records["family"] = spec.family
        subject_records["role"] = spec.role
        subject_records["result_type"] = spec.result_type
        subject_records["primary_for_report"] = True
        subject_records["n_seeds"] = n_seeds
        subject_records["source_file"] = str(paths["subject_seed_metrics"])
        inventory.update({
            "status": "complete_and_validated",
            "status_detail": (
                "repeated runs validated; dispersion combines seed and rotating "
                "group-disjoint validation fold"
            ),
            "included_in_comparison": True,
        })
        return {
            "inventory": inventory, "checks": checks, "artifacts": artifacts,
            "overall": overall_record, "subjects": subject_records,
        }
    except Exception as error:
        inventory.update({
            "status": "invalid",
            "status_detail": f"{type(error).__name__}: {error}",
        })
        return {"inventory": inventory, "checks": [], "artifacts": artifacts}


def load_eegnet_ensemble(
    spec: ModelSpec, protocol: str, args: argparse.Namespace
) -> dict[str, Any]:
    root = args.eegnet_dir.resolve()
    inventory = base_inventory_row(spec, protocol, root)
    paths = eegnet_common_paths(root, protocol)
    required = [
        paths["global_marker"], paths["ensemble_metrics"],
        paths["ensemble_subject_metrics"], paths["ensemble_predictions"],
        paths["run_manifest"],
    ]
    inventory.update({
        "metrics_file": str(paths["ensemble_metrics"]),
        "subject_metrics_file": str(paths["ensemble_subject_metrics"]),
        "predictions_file": str(paths["ensemble_predictions"]),
        "manifest_file": str(paths["run_manifest"]),
    })
    artifacts = [
        prepare_artifact_row(path, protocol, spec.model_id, role)
        for role, path in [
            ("global_completion_marker", paths["global_marker"]),
            ("ensemble_metrics", paths["ensemble_metrics"]),
            ("ensemble_subject_metrics", paths["ensemble_subject_metrics"]),
            ("ensemble_predictions", paths["ensemble_predictions"]),
            ("run_manifest", paths["run_manifest"]),
        ]
    ]
    if not root.exists():
        inventory.update({"status": "missing", "status_detail": "source root absent"})
        return {"inventory": inventory, "checks": [], "artifacts": artifacts}
    missing = [path.name for path in required if not path.is_file()]
    if missing:
        inventory.update({
            "status": "partial_incomplete",
            "status_detail": f"missing required files: {missing}",
        })
        return {"inventory": inventory, "checks": [], "artifacts": artifacts}
    try:
        overall = canonicalize_columns(pd.read_csv(paths["ensemble_metrics"]))
        subjects = canonicalize_columns(pd.read_csv(paths["ensemble_subject_metrics"]))
        predictions = pd.read_csv(paths["ensemble_predictions"])
        manifest = safe_read_json(paths["run_manifest"])
        issues = finite_metric_checks(overall)
        if len(overall) != 1:
            issues.append("ensemble_metrics_must_have_one_row")
        if sorted(subjects["subject"].astype(int).unique().tolist()) != EXPECTED_SUBJECTS:
            issues.append("ensemble_subject_metrics_incomplete")
        checks, prediction_issues, key_hash = validate_predictions(
            predictions, protocol, spec.model_id
        )
        issues.extend(prediction_issues)
        inventory.update({
            "trial_key_sha256": key_hash,
            "dataset_sha256": dataset_hash_from_manifest(manifest),
        })
        if issues:
            inventory.update({
                "status": "invalid",
                "status_detail": "; ".join(sorted(set(issues))),
            })
            return {"inventory": inventory, "checks": checks, "artifacts": artifacts}
        row = overall.iloc[0]
        n_seeds = int(row.get("n_seeds", 1))
        overall_record = {
            "protocol": protocol,
            "model_id": spec.model_id,
            "display_name": spec.display_name,
            "family": spec.family,
            "representation": spec.representation,
            "classifier": spec.classifier,
            "role": spec.role,
            "result_type": spec.result_type,
            "primary_for_report": False,
            "eligible_for_primary_statistics": False,
            "n_trials": int(row.get("n_trials", len(predictions))),
            "n_subjects": len(EXPECTED_SUBJECTS),
            "n_seeds": n_seeds,
            "source_script": spec.source_script,
            "source_metrics_file": str(paths["ensemble_metrics"]),
            "source_predictions_file": str(paths["ensemble_predictions"]),
            **{metric: float(row[metric]) if pd.notna(row[metric]) else np.nan
               for metric in METRICS},
            **{f"{metric}_run_sd": np.nan for metric in METRICS},
        }
        subject_records = subjects[["subject", *METRICS]].copy()
        subject_records.insert(0, "model_id", spec.model_id)
        subject_records.insert(0, "protocol", protocol)
        subject_records["display_name"] = spec.display_name
        subject_records["family"] = spec.family
        subject_records["role"] = spec.role
        subject_records["result_type"] = spec.result_type
        subject_records["primary_for_report"] = False
        subject_records["n_seeds"] = n_seeds
        subject_records["source_file"] = str(paths["ensemble_subject_metrics"])
        inventory.update({
            "status": "complete_and_validated",
            "status_detail": "soft-voting ensemble validated; secondary result",
            "included_in_comparison": True,
        })
        return {
            "inventory": inventory, "checks": checks, "artifacts": artifacts,
            "overall": overall_record, "subjects": subject_records,
        }
    except Exception as error:
        inventory.update({
            "status": "invalid",
            "status_detail": f"{type(error).__name__}: {error}",
        })
        return {"inventory": inventory, "checks": [], "artifacts": artifacts}


# ----------------------------------------------------------------------
# BOOTSTRAP, RANK DESCRITTIVI E INPUT STATISTICO
# ----------------------------------------------------------------------

def bootstrap_subject_metrics(
    subjects: pd.DataFrame, iterations: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for (protocol, model_id), subset in subjects.groupby(
        ["protocol", "model_id"], sort=False
    ):
        for metric in METRICS:
            values = pd.to_numeric(subset[metric], errors="coerce").to_numpy(float)
            values = values[np.isfinite(values)]
            if not len(values):
                continue
            samples = np.empty(iterations, dtype=float)
            for index in range(iterations):
                samples[index] = rng.choice(
                    values, size=len(values), replace=True
                ).mean()
            rows.append({
                "protocol": protocol,
                "model_id": model_id,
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


def build_statistical_input(
    subjects: pd.DataFrame, primary_only: bool
) -> pd.DataFrame:
    frame = subjects.copy()
    if primary_only:
        frame = frame[frame["primary_for_report"].astype(bool)]
    id_columns = [
        "protocol", "model_id", "display_name", "family", "role",
        "result_type", "primary_for_report", "n_seeds", "subject",
        "source_file",
    ]
    return frame.melt(
        id_vars=id_columns,
        value_vars=METRICS,
        var_name="metric",
        value_name="value",
    ).sort_values(["protocol", "metric", "subject", "model_id"])


def descriptive_rankings(overall: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for protocol, subset in overall.groupby("protocol", sort=False):
        for metric in METRICS:
            values = subset[["model_id", "display_name", metric]].dropna().copy()
            values["protocol"] = protocol
            values["metric"] = metric
            values["higher_is_better"] = HIGHER_IS_BETTER[metric]
            values["descriptive_rank"] = values[metric].rank(
                method="min", ascending=not HIGHER_IS_BETTER[metric]
            )
            values = values.rename(columns={metric: "value"})
            rows.append(values)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def subject_difficulty(subjects: pd.DataFrame) -> pd.DataFrame:
    primary = subjects[subjects["primary_for_report"].astype(bool)].copy()
    if primary.empty:
        return pd.DataFrame()
    result = (
        primary.groupby(["protocol", "subject"], as_index=False)
        .agg(
            mean_accuracy_across_primary_models=("accuracy", "mean"),
            std_accuracy_across_primary_models=("accuracy", "std"),
            mean_macro_f1_across_primary_models=("macro_f1", "mean"),
            n_available_primary_models=("model_id", "nunique"),
        )
    )
    result["difficulty_rank_within_protocol"] = result.groupby("protocol")[
        "mean_accuracy_across_primary_models"
    ].rank(method="min", ascending=True)
    return result.sort_values(["protocol", "difficulty_rank_within_protocol"])


# ----------------------------------------------------------------------
# CONTROLLI DI CONFRONTABILITÀ TRA MODELLI
# ----------------------------------------------------------------------

def cross_model_comparability(
    inventory: pd.DataFrame,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    complete = inventory[inventory["included_in_comparison"].astype(bool)]
    for protocol, subset in complete.groupby("protocol", sort=False):
        hashes = subset["trial_key_sha256"].dropna()
        reference = hashes.iloc[0] if len(hashes) else None
        for record in subset.itertuples(index=False):
            trial_passed = bool(reference and record.trial_key_sha256 == reference)
            rows.append({
                "protocol": protocol,
                "model_id": record.model_id,
                "check": "same_outer_test_trial_key_hash_across_models",
                "expected": reference,
                "observed": record.trial_key_sha256,
                "passed": trial_passed,
            })
        dataset_hashes = sorted(
            set(value for value in subset["dataset_sha256"].dropna().astype(str))
        )
        rows.append({
            "protocol": protocol,
            "model_id": "ALL_COMPLETE_MODELS",
            "check": "single_canonical_dataset_hash",
            "expected": "one unique non-null SHA-256",
            "observed": str(dataset_hashes),
            "passed": len(dataset_hashes) <= 1 and len(dataset_hashes) > 0,
        })
    return rows


# ----------------------------------------------------------------------
# TABELLE REPORT-READY
# ----------------------------------------------------------------------

def metric_with_run_sd(row: pd.Series, metric: str) -> str:
    value = row.get(metric, np.nan)
    standard_deviation = row.get(f"{metric}_run_sd", np.nan)
    if not np.isfinite(value):
        return "NA"
    if np.isfinite(standard_deviation):
        return f"{value:.4f} ± {standard_deviation:.4f}"
    return f"{value:.4f}"


def build_report_table(
    overall: pd.DataFrame,
    bootstrap: pd.DataFrame,
    protocol: str,
    primary_only: bool,
) -> pd.DataFrame:
    subset = overall[overall["protocol"] == protocol].copy()
    if primary_only:
        subset = subset[subset["primary_for_report"].astype(bool)]
    subset["_order"] = subset["model_id"].map(
        {model: index for index, model in enumerate(MODEL_ORDER)}
    )
    subset = subset.sort_values("_order")
    rows: list[dict[str, Any]] = []
    for _, row in subset.iterrows():
        ci_accuracy = bootstrap[
            (bootstrap["protocol"] == protocol)
            & (bootstrap["model_id"] == row["model_id"])
            & (bootstrap["metric"] == "accuracy")
        ]
        ci_f1 = bootstrap[
            (bootstrap["protocol"] == protocol)
            & (bootstrap["model_id"] == row["model_id"])
            & (bootstrap["metric"] == "macro_f1")
        ]
        rows.append({
            "Model": row["display_name"],
            "Role": row["role"],
            "Result type": row["result_type"],
            "Seeds": int(row["n_seeds"]),
            "Pooled accuracy": metric_with_run_sd(row, "accuracy"),
            "Subject accuracy 95% CI": (
                f"[{ci_accuracy.iloc[0]['ci95_low']:.4f}, "
                f"{ci_accuracy.iloc[0]['ci95_high']:.4f}]"
                if len(ci_accuracy) else "NA"
            ),
            "Pooled macro-F1": metric_with_run_sd(row, "macro_f1"),
            "Subject macro-F1 95% CI": (
                f"[{ci_f1.iloc[0]['ci95_low']:.4f}, "
                f"{ci_f1.iloc[0]['ci95_high']:.4f}]"
                if len(ci_f1) else "NA"
            ),
            "Kappa": metric_with_run_sd(row, "kappa"),
            "Macro OvR AUC": metric_with_run_sd(row, "macro_ovr_roc_auc"),
            "ECE": metric_with_run_sd(row, "ece"),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# FIGURE REPORT-READY
# ----------------------------------------------------------------------

def figure_registry_row(
    figure_id: str,
    protocol: str,
    paths: list[Path],
    source_table: Path,
    caption: str,
) -> dict[str, Any]:
    return {
        "figure_id": figure_id,
        "protocol": protocol,
        "png_path": str(paths[0]),
        "pdf_path": str(paths[1]),
        "source_table": str(source_table),
        "suggested_report_section": "Comparative Discussion / MI Results",
        "suggested_caption": caption,
        "status": "generated",
    }


def plot_primary_forest(
    overall: pd.DataFrame,
    bootstrap: pd.DataFrame,
    protocol: str,
    directory: Path,
    dpi: int,
) -> list[Path] | None:
    primary = overall[
        (overall["protocol"] == protocol)
        & overall["primary_for_report"].astype(bool)
    ].copy()
    if primary.empty:
        return None
    primary["_order"] = primary["model_id"].map(
        {model: index for index, model in enumerate(MODEL_ORDER)}
    )
    primary = primary.sort_values("_order", ascending=False)
    figure, axes = plt.subplots(1, 2, figsize=(14, max(5, 0.65 * len(primary) + 2)))
    for axis, metric, title in [
        (axes[0], "accuracy", "Subject-level accuracy"),
        (axes[1], "macro_f1", "Subject-level macro-F1"),
    ]:
        rows = []
        for record in primary.itertuples(index=False):
            match = bootstrap[
                (bootstrap["protocol"] == protocol)
                & (bootstrap["model_id"] == record.model_id)
                & (bootstrap["metric"] == metric)
            ]
            if len(match):
                rows.append((record.display_name, match.iloc[0]))
        y = np.arange(len(rows))
        means = np.asarray([row[1]["subject_mean"] for row in rows])
        lower = means - np.asarray([row[1]["ci95_low"] for row in rows])
        upper = np.asarray([row[1]["ci95_high"] for row in rows]) - means
        axis.errorbar(
            means, y, xerr=np.vstack([lower, upper]), fmt="o",
            color="#1F77B4", ecolor="#7F7F7F", capsize=4,
        )
        axis.axvline(CHANCE_LEVEL, linestyle="--", color="#D62728",
                     label="Four-class chance accuracy")
        axis.set_yticks(y, [row[0] for row in rows])
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("Subject mean and bootstrap 95% CI")
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
        if metric == "accuracy":
            axis.legend(frameon=False, fontsize=8)
    figure.suptitle(f"Primary MI models — {protocol}")
    figure.tight_layout()
    return save_figure_pair(figure, directory, f"primary_forest_{protocol}", dpi)


def plot_metric_heatmap(
    overall: pd.DataFrame, protocol: str, directory: Path, dpi: int
) -> list[Path] | None:
    subset = overall[overall["protocol"] == protocol].copy()
    if subset.empty:
        return None
    subset["_order"] = subset["model_id"].map(
        {model: index for index, model in enumerate(MODEL_ORDER)}
    )
    subset = subset.sort_values("_order")
    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "kappa", "macro_ovr_roc_auc"]
    matrix = subset[metrics].to_numpy(float)
    figure, axis = plt.subplots(figsize=(9, max(5, 0.55 * len(subset) + 2)))
    image = axis.imshow(matrix, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            value = matrix[row, column]
            axis.text(column, row, f"{value:.3f}" if np.isfinite(value) else "NA",
                      ha="center", va="center", color="white", fontsize=8)
    axis.set_xticks(range(len(metrics)),
                    ["Accuracy", "Balanced acc.", "Macro-F1", "Kappa", "Macro AUC"],
                    rotation=25, ha="right")
    axis.set_yticks(range(len(subset)), subset["display_name"])
    axis.set_title(f"Pooled outer-test metrics — {protocol}")
    figure.colorbar(image, ax=axis, label="Score")
    figure.tight_layout()
    return save_figure_pair(figure, directory, f"pooled_metric_heatmap_{protocol}", dpi)


def plot_subject_heatmap(
    subjects: pd.DataFrame, protocol: str, directory: Path, dpi: int
) -> list[Path] | None:
    subset = subjects[
        (subjects["protocol"] == protocol)
        & subjects["primary_for_report"].astype(bool)
    ].copy()
    if subset.empty:
        return None
    matrix = subset.pivot(index="model_id", columns="subject", values="accuracy")
    available_order = [model for model in MODEL_ORDER if model in matrix.index]
    matrix = matrix.reindex(available_order)
    labels = [SPEC_BY_ID[model].display_name for model in matrix.index]
    figure, axis = plt.subplots(figsize=(11, max(4.5, 0.6 * len(matrix) + 2)))
    image = axis.imshow(matrix.to_numpy(float), cmap="magma", vmin=0.0, vmax=1.0,
                        aspect="auto")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, f"{matrix.iloc[row, column]:.2f}",
                      ha="center", va="center", color="white", fontsize=8)
    axis.set_xticks(range(matrix.shape[1]), [f"S{value}" for value in matrix.columns])
    axis.set_yticks(range(matrix.shape[0]), labels)
    axis.set_xlabel("Subject")
    axis.set_title(f"Subject-level accuracy — primary models — {protocol}")
    figure.colorbar(image, ax=axis, label="Accuracy")
    figure.tight_layout()
    return save_figure_pair(figure, directory, f"subject_accuracy_heatmap_{protocol}", dpi)


def plot_calibration_comparison(
    overall: pd.DataFrame, protocol: str, directory: Path, dpi: int
) -> list[Path] | None:
    subset = overall[overall["protocol"] == protocol].copy()
    if subset.empty:
        return None
    subset["_order"] = subset["model_id"].map(
        {model: index for index, model in enumerate(MODEL_ORDER)}
    )
    subset = subset.sort_values("_order")
    positions = np.arange(len(subset))
    figure, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for axis, metric, title in [
        (axes[0], "log_loss", "Log loss ↓"),
        (axes[1], "multiclass_brier", "Multiclass Brier ↓"),
        (axes[2], "ece", "ECE ↓"),
    ]:
        axis.bar(positions, subset[metric], color="#4C78A8")
        axis.set_xticks(positions, subset["display_name"], rotation=70, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle(
        f"Probabilistic performance — {protocol} (descriptive, no calibration fitted)"
    )
    figure.tight_layout()
    return save_figure_pair(figure, directory, f"calibration_comparison_{protocol}", dpi)


def plot_performance_variability(
    bootstrap: pd.DataFrame, overall: pd.DataFrame,
    protocol: str, directory: Path, dpi: int,
) -> list[Path] | None:
    accuracy = bootstrap[
        (bootstrap["protocol"] == protocol)
        & (bootstrap["metric"] == "accuracy")
    ].merge(
        overall[["protocol", "model_id", "display_name", "family"]],
        on=["protocol", "model_id"], how="left",
    )
    if accuracy.empty:
        return None
    figure, axis = plt.subplots(figsize=(8.5, 6))
    families = list(dict.fromkeys(accuracy["family"].tolist()))
    colors = plt.cm.tab10(np.linspace(0, 1, max(1, len(families))))
    color_map = dict(zip(families, colors))
    for row in accuracy.itertuples(index=False):
        axis.scatter(row.subject_mean, row.subject_std, s=65,
                     color=color_map[row.family])
        axis.annotate(row.display_name, (row.subject_mean, row.subject_std),
                      xytext=(5, 4), textcoords="offset points", fontsize=8)
    axis.set_xlim(0.0, 1.0)
    axis.set_xlabel("Mean subject accuracy")
    axis.set_ylabel("Between-subject SD")
    axis.set_title(f"Performance versus inter-subject variability — {protocol}")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    return save_figure_pair(figure, directory, f"performance_variability_{protocol}", dpi)


# ----------------------------------------------------------------------
# CLAIM -> EVIDENCE E SOMMARIO MARKDOWN
# ----------------------------------------------------------------------

def build_claim_registry(
    inventory: pd.DataFrame,
    overall: pd.DataFrame,
    bootstrap: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in inventory.itertuples(index=False):
        if record.status != "complete_and_validated":
            rows.append({
                "claim_id": f"availability__{record.protocol}__{record.model_id}",
                "protocol": record.protocol,
                "model_id": record.model_id,
                "claim_type": "experiment_availability",
                "metric": None,
                "value": None,
                "uncertainty": None,
                "claim_text": (
                    f"{record.display_name} is not included in the {record.protocol} "
                    f"comparison because its status is {record.status}."
                ),
                "source_script": record.source_script,
                "source_output": record.source_root,
                "support_status": record.status,
                "interpretation_limit": record.status_detail,
                "suggested_report_section": "Limitations / Experiment inventory",
            })
    for record in overall.itertuples(index=False):
        for metric in ["accuracy", "macro_f1", "kappa", "macro_ovr_roc_auc"]:
            value = float(getattr(record, metric))
            run_sd = float(getattr(record, f"{metric}_run_sd"))
            ci = bootstrap[
                (bootstrap["protocol"] == record.protocol)
                & (bootstrap["model_id"] == record.model_id)
                & (bootstrap["metric"] == metric)
            ]
            uncertainty_parts = []
            if np.isfinite(run_sd):
                uncertainty_parts.append(f"run SD={run_sd:.6f}")
            if len(ci):
                uncertainty_parts.append(
                    f"subject bootstrap 95% CI=[{ci.iloc[0]['ci95_low']:.6f}, "
                    f"{ci.iloc[0]['ci95_high']:.6f}]"
                )
            qualifier = (
                "mean across repeated runs"
                if record.result_type == "repeated_run_mean"
                else (
                    "secondary soft-voting ensemble"
                    if record.result_type == "soft_voting_ensemble"
                    else "single fitted pipeline"
                )
            )
            rows.append({
                "claim_id": f"performance__{record.protocol}__{record.model_id}__{metric}",
                "protocol": record.protocol,
                "model_id": record.model_id,
                "claim_type": "outer_test_performance",
                "metric": metric,
                "value": value,
                "uncertainty": "; ".join(uncertainty_parts),
                "claim_text": (
                    f"Under {record.protocol}, {record.display_name} achieved "
                    f"{metric}={value:.4f} ({qualifier})."
                ),
                "source_script": record.source_script,
                "source_output": record.source_metrics_file,
                "support_status": "correct_and_supported",
                "interpretation_limit": (
                    "Point estimates support an offline methodological result, "
                    "not clinical effectiveness. Do not compare across protocols."
                ),
                "suggested_report_section": "MI Results and Discussion",
            })
    return pd.DataFrame(rows)


def write_report_summary(
    path: Path,
    inventory: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
) -> None:
    incomplete = inventory[inventory["status"] != "complete_and_validated"]
    lines = [
        "# Motor Imagery model comparison — report-ready registry",
        "",
        "Generated by `9-compare_classical_models.py`.",
        "",
        "## Mandatory interpretation rules",
        "",
        "- Cross-session and LOSO answer different generalization questions and are not ranked against each other.",
        "- Point estimates do not establish statistical superiority; paired inference is delegated to code 10.",
        "- EEGNet repeated runs are the primary deep result. Their dispersion combines random seed and rotating group-disjoint validation fold.",
        "- EEGNet soft-voting ensemble is secondary because it uses multiple trained models at inference.",
        "- Subject-level confidence intervals resample subjects, not trials.",
        "- Command mappings are illustrative and not clinically validated.",
        "",
    ]
    for key, table in tables.items():
        lines.extend([
            f"## {key.replace('_', ' ').title()}", "", markdown_table(table), ""
        ])
    lines.extend(["## Incomplete or unavailable experiments", ""])
    if incomplete.empty:
        lines.append("All registered experiments are complete.")
    else:
        lines.append(markdown_table(incomplete[
            ["protocol", "display_name", "status", "status_detail"]
        ]))
    lines.extend([
        "",
        "## Traceability",
        "",
        "Every number above is linked to its source in `claim_to_evidence.csv` and `source_artifact_registry.csv`.",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    preflight_output(output_dir, args.overwrite)
    tables_dir = output_dir / "tables"
    figures_dir = output_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 88)
    print("MI RESULTS REGISTRY — TRACEABLE MODEL COMPARISON")
    print("=" * 88)
    print(f"Protocols:       {args.protocols}")
    print(f"Baseline root:   {args.baseline_dir.resolve()}")
    print(f"FBCSP root:      {args.fbcsp_dir.resolve()}")
    print(f"Riemannian root: {args.riemannian_dir.resolve()}")
    print(f"EEGNet root:     {args.eegnet_dir.resolve()}")
    print(f"Output:          {output_dir}")
    print(f"Strict:          {args.strict}")

    results: list[dict[str, Any]] = []
    for protocol in args.protocols:
        for spec in MODEL_SPECS:
            if spec.model_id == "eegnet_repeated":
                result = load_eegnet_repeated(spec, protocol, args)
            elif spec.model_id == "eegnet_ensemble":
                result = load_eegnet_ensemble(spec, protocol, args)
            else:
                result = load_classical_result(spec, protocol, args)
            results.append(result)
            status = result["inventory"]["status"]
            print(f"{protocol:26s} | {spec.model_id:24s} | {status}")

    inventory = pd.DataFrame([result["inventory"] for result in results])
    checks = pd.DataFrame([
        row for result in results for row in result.get("checks", [])
    ])
    artifacts = pd.DataFrame([
        row for result in results for row in result.get("artifacts", [])
    ])
    overall_rows = [result["overall"] for result in results if "overall" in result]
    subject_frames = [result["subjects"] for result in results if "subjects" in result]
    overall = pd.DataFrame(overall_rows)
    subjects = (
        pd.concat(subject_frames, ignore_index=True)
        if subject_frames else pd.DataFrame()
    )

    cross_checks = cross_model_comparability(inventory)
    if cross_checks:
        checks = pd.concat([checks, pd.DataFrame(cross_checks)], ignore_index=True)
    inventory.to_csv(output_dir / "experiment_inventory.csv", index=False)
    checks.to_csv(output_dir / "comparability_checks.csv", index=False)
    artifacts.to_csv(output_dir / "source_artifact_registry.csv", index=False)

    required_failures = inventory[
        inventory["model_id"].isin(args.required_models)
        & (inventory["status"] != "complete_and_validated")
    ]
    failed_checks = checks.loc[~checks["passed"].astype(bool)] if len(checks) else checks
    if args.strict and not required_failures.empty:
        raise RuntimeError(
            "Esperimenti richiesti non completi:\n"
            + required_failures[
                ["protocol", "model_id", "status", "status_detail"]
            ].to_string(index=False)
        )
    if args.strict and not failed_checks.empty:
        failed_registered = failed_checks.merge(
            inventory[["protocol", "model_id", "included_in_comparison"]],
            on=["protocol", "model_id"], how="left",
        )
        failed_registered = failed_registered[
            failed_registered["included_in_comparison"].fillna(False).astype(bool)
            | (failed_registered["model_id"] == "ALL_COMPLETE_MODELS")
        ]
        if not failed_registered.empty:
            raise RuntimeError(
                "Controlli di confrontabilità falliti per risultati inclusi:\n"
                + failed_registered[
                    ["protocol", "model_id", "check", "expected", "observed"]
                ].to_string(index=False)
            )

    if overall.empty or subjects.empty:
        raise RuntimeError("Nessun risultato completo disponibile per il confronto.")
    overall["_order"] = overall["model_id"].map(
        {model: index for index, model in enumerate(MODEL_ORDER)}
    )
    overall = overall.sort_values(["protocol", "_order"]).drop(columns="_order")
    subjects["_order"] = subjects["model_id"].map(
        {model: index for index, model in enumerate(MODEL_ORDER)}
    )
    subjects = subjects.sort_values(
        ["protocol", "subject", "_order"]
    ).drop(columns="_order")
    overall.to_csv(output_dir / "overall_metrics_long.csv", index=False)
    subjects.to_csv(output_dir / "subject_metrics_long.csv", index=False)

    bootstrap = bootstrap_subject_metrics(
        subjects, args.bootstrap_iterations, args.seed
    )
    bootstrap.to_csv(output_dir / "subject_bootstrap_ci.csv", index=False)
    statistical_primary = build_statistical_input(subjects, primary_only=True)
    statistical_all = build_statistical_input(subjects, primary_only=False)
    statistical_primary.to_csv(
        output_dir / "statistical_input_primary_long.csv", index=False
    )
    statistical_all.to_csv(
        output_dir / "statistical_input_all_long.csv", index=False
    )

    for protocol in args.protocols:
        for metric in ["accuracy", "macro_f1", "kappa", "macro_ovr_roc_auc"]:
            matrix = subjects[
                subjects["protocol"] == protocol
            ].pivot(index="subject", columns="model_id", values=metric)
            ordered_columns = [model for model in MODEL_ORDER if model in matrix.columns]
            matrix.reindex(columns=ordered_columns).to_csv(
                tables_dir / f"paired_subject_matrix_{protocol}_{metric}.csv"
            )

    rankings = descriptive_rankings(overall)
    rankings.to_csv(output_dir / "descriptive_rankings_within_protocol.csv", index=False)
    difficulty = subject_difficulty(subjects)
    difficulty.to_csv(output_dir / "subject_difficulty.csv", index=False)

    report_tables: dict[str, pd.DataFrame] = {}
    table_registry_rows: list[dict[str, Any]] = []
    figure_registry_rows: list[dict[str, Any]] = []
    for protocol in args.protocols:
        for view, primary_only in [("primary", True), ("extended", False)]:
            table = build_report_table(
                overall, bootstrap, protocol, primary_only
            )
            csv_path = tables_dir / f"table_{view}_results_{protocol}.csv"
            md_path = tables_dir / f"table_{view}_results_{protocol}.md"
            table.to_csv(csv_path, index=False)
            md_path.write_text(markdown_table(table), encoding="utf-8")
            report_tables[f"{protocol}_{view}_results"] = table
            table_registry_rows.append({
                "table_id": f"{protocol}_{view}_results",
                "protocol": protocol,
                "view": view,
                "csv_path": str(csv_path),
                "markdown_path": str(md_path),
                "source_table": str(output_dir / "overall_metrics_long.csv"),
                "suggested_report_section": "MI Results and Discussion",
                "status": "generated",
            })

        figure_builders = [
            (
                "primary_forest",
                plot_primary_forest(overall, bootstrap, protocol, figures_dir, args.figure_dpi),
                output_dir / "subject_bootstrap_ci.csv",
                "Subject-level mean accuracy and macro-F1 with subject bootstrap 95% confidence intervals.",
            ),
            (
                "pooled_metric_heatmap",
                plot_metric_heatmap(overall, protocol, figures_dir, args.figure_dpi),
                output_dir / "overall_metrics_long.csv",
                "Pooled outer-test metrics for complete models within one evaluation protocol.",
            ),
            (
                "subject_accuracy_heatmap",
                plot_subject_heatmap(subjects, protocol, figures_dir, args.figure_dpi),
                output_dir / "subject_metrics_long.csv",
                "Subject-level accuracy showing inter-subject heterogeneity across primary models.",
            ),
            (
                "calibration_comparison",
                plot_calibration_comparison(overall, protocol, figures_dir, args.figure_dpi),
                output_dir / "overall_metrics_long.csv",
                "Descriptive probabilistic metrics; lower values are preferable and no calibration model was fitted.",
            ),
            (
                "performance_variability",
                plot_performance_variability(
                    bootstrap, overall, protocol, figures_dir, args.figure_dpi
                ),
                output_dir / "subject_bootstrap_ci.csv",
                "Mean subject accuracy versus between-subject variability.",
            ),
        ]
        for figure_type, paths, source_table, caption in figure_builders:
            if paths is not None:
                figure_registry_rows.append(figure_registry_row(
                    f"{protocol}_{figure_type}", protocol, paths,
                    source_table, caption,
                ))

    pd.DataFrame(table_registry_rows).to_csv(
        output_dir / "table_registry.csv", index=False
    )
    pd.DataFrame(figure_registry_rows).to_csv(
        output_dir / "figure_registry.csv", index=False
    )

    claims = build_claim_registry(inventory, overall, bootstrap)
    claims.to_csv(output_dir / "claim_to_evidence.csv", index=False)
    report_numbers: dict[str, Any] = {}
    for record in overall.to_dict(orient="records"):
        report_numbers.setdefault(record["protocol"], {})[record["model_id"]] = {
            "display_name": record["display_name"],
            "role": record["role"],
            "result_type": record["result_type"],
            "n_trials": record["n_trials"],
            "n_subjects": record["n_subjects"],
            "n_seeds": record["n_seeds"],
            "metrics": {metric: record[metric] for metric in METRICS},
            "run_sd": {
                metric: record[f"{metric}_run_sd"] for metric in METRICS
            },
            "source_metrics_file": record["source_metrics_file"],
            "source_predictions_file": record["source_predictions_file"],
        }
    write_json(report_numbers, output_dir / "report_numbers.json")
    write_report_summary(
        output_dir / "report_ready_summary.md", inventory, report_tables
    )

    manifest = {
        "schema_version": "2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "traceable_MI_model_comparison_and_report_registry",
        "command": sys.argv,
        "protocols": args.protocols,
        "required_models": args.required_models,
        "input_roots": {
            "baseline": str(args.baseline_dir.resolve()),
            "fbcsp": str(args.fbcsp_dir.resolve()),
            "riemannian": str(args.riemannian_dir.resolve()),
            "eegnet": str(args.eegnet_dir.resolve()),
        },
        "interpretation_contract": {
            "cross_protocol_ranking_allowed": False,
            "point_estimate_implies_superiority": False,
            "subject_is_inference_unit": True,
            "eegnet_repeated_is_primary": True,
            "eegnet_ensemble_is_secondary": True,
            "eegnet_variability_source": "seed_and_rotating_validation_fold",
            "clinical_validation_claim_allowed": False,
        },
        "status_counts": inventory["status"].value_counts().to_dict(),
        "complete_models": inventory.loc[
            inventory["status"] == "complete_and_validated",
            ["protocol", "model_id"],
        ].to_dict(orient="records"),
        "python": sys.version,
        "platform": platform.platform(),
        "generated_files": sorted(
            str(path.relative_to(output_dir))
            for path in output_dir.rglob("*") if path.is_file()
        ),
    }
    write_json(manifest, output_dir / "comparison_manifest.json")

    print("\n" + "=" * 88)
    print("MODEL COMPARISON REGISTRY COMPLETATO")
    print("=" * 88)
    print("\nExperiment status:")
    print(inventory[
        ["protocol", "model_id", "status", "included_in_comparison"]
    ].to_string(index=False))
    print("\nComplete-model pooled metrics:")
    print(overall[
        ["protocol", "display_name", "result_type", "accuracy", "macro_f1", "kappa"]
    ].to_string(index=False))
    print(f"\nResults: {output_dir}")
    print(
        "Next step: code 10 must consume statistical_input_primary_long.csv "
        "and perform paired subject-level inference separately by protocol."
    )


if __name__ == "__main__":
    main()
