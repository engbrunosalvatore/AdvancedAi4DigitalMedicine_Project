#!/usr/bin/env python3

# ======================================================================
# 19b - EXPLORATORY SIGNAL ANALYSIS SSVEP / MAMEM1
# ======================================================================
# Progetto:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# SCOPO
# -----
# Questo script esegue un'analisi esplorativa descrittiva dei trial SSVEP
# MAMEM1 validati dal codice 19. Non addestra classificatori e non produce
# accuracy, F1, AUC o confronti tra modelli.
#
# Pipeline descrittiva:
#
#   trial EEG salvati
#       -> controlli contro il manifest del codice 19
#       -> campionamento deterministico per soggetto e classe
#       -> detrending costante
#       -> Welch PSD
#       -> risposta alla frequenza target e alle armoniche
#       -> tabelle e figure report-ready
#
# INPUT E LABEL
# -------------
# Il modello futuro riceverà il segnale EEG. La frequenza di stimolazione è
# il target/label usato qui per raggruppare descrittivamente i trial; non viene
# presentata come feature fornita in input.
#
# DURATA DELL'EPOCA
# -----------------
# Con 1251 campioni a 250 Hz, l'asse temporale da t=0 include il campione a
# t=5.000 s. Per evitare ambiguità il manifest salva entrambe le quantità:
#
#   time_support_seconds = (n_samples - 1) / sfreq = 5.000 s
#   sample_count_over_sfreq = n_samples / sfreq = 5.004 s
#
# FIGURE PRINCIPALI
# -----------------
# 1. pannello di ispezione per un trial di ogni classe;
# 2. PSD media per classe;
# 3. matrice descrittiva true class x candidate frequency;
# 4. distribuzione del target-frequency SNR per classe;
# 5. eterogeneità subject x class del target-frequency SNR.
#
# La matrice di risposta NON è una confusion matrix: non contiene predizioni.
# Ogni cella è una media di misure spettrali ottenute da trial etichettati.
#
# CANALI
# ------
# Gli artefatti locali non garantiscono la disponibilità dei nomi dei 256
# elettrodi. Per questo motivo lo script non attribuisce significato
# anatomico agli indici. I pannelli temporali usano per default indici
# equidistanti; le PSD aggregate usano tutti i canali, salvo scelta esplicita.
#
# OUTPUT
# ------
# results_new/ssvep/eda/mamem1/
#   validation_checks.csv
#   selected_trials.csv
#   spectral_response_trials.csv
#   true_target_response_trials.csv
#   class_target_response_summary.csv
#   subject_class_target_response.csv
#   class_mean_psd.csv
#   channel_registry.csv
#   trial_example_registry.csv
#   figure_registry.csv
#   eda_manifest.json
#   report_ready_notes.md
#   figures/*.png|pdf
#
# ESECUZIONE RACCOMANDATA
# -----------------------
# python 19b-ssvep_visualize_signal.py \
#   --npz ssvep_processed/ssvep_dataset_raw_trials.npz \
#   --metadata ssvep_processed/ssvep_trial_metadata.csv \
#   --inventory-manifest \
#     results_new/dataset_inventory/ssvep/mamem1/dataset_manifest.json \
#   --output-dir results_new/ssvep/eda/mamem1 \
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
from scipy.signal import detrend, spectrogram, welch


# ----------------------------------------------------------------------
# COSTANTI E CONFIGURAZIONE SPETTRALE
# ----------------------------------------------------------------------

DEFAULT_NPZ = Path("ssvep_processed/ssvep_dataset_raw_trials.npz")
DEFAULT_METADATA = Path("ssvep_processed/ssvep_trial_metadata.csv")
DEFAULT_INVENTORY_MANIFEST = Path(
    "results_new/dataset_inventory/ssvep/mamem1/dataset_manifest.json"
)
DEFAULT_OUTPUT = Path("results_new/ssvep/eda/mamem1")
EXPECTED_DATASET = "MAMEM1"

ILLUSTRATIVE_COMMANDS = {
    6.66: "LEFT",
    7.50: "RIGHT",
    8.57: "STOP",
    10.00: "CONFIRM",
    12.00: "CANCEL",
}
EXPECTED_FREQUENCIES_HZ = sorted(ILLUSTRATIVE_COMMANDS)


@dataclass(frozen=True)
class SpectralConfig:
    """Parametri dichiarati della rappresentazione descrittiva."""

    fmin_hz: float
    fmax_hz: float
    noise_half_width_hz: float
    target_exclusion_half_width_hz: float
    max_harmonics: int
    trials_per_subject_class: int
    random_seed: int
    welch_window: str = "hann"
    welch_detrend: str = "constant"
    welch_scaling: str = "density"


# ----------------------------------------------------------------------
# ARGOMENTI
# ----------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "EDA spettrale tracciabile di MAMEM1. Non addestra modelli e non "
            "produce metriche di classificazione."
        )
    )
    parser.add_argument("--npz", type=Path, default=DEFAULT_NPZ)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument(
        "--inventory-manifest", "--inventory_manifest",
        dest="inventory_manifest", type=Path,
        default=DEFAULT_INVENTORY_MANIFEST,
    )
    parser.add_argument(
        "--output-dir", "--output_dir", dest="output_dir",
        type=Path, default=DEFAULT_OUTPUT,
    )
    parser.add_argument(
        "--trials-per-subject-class", "--trials_per_subject_class",
        dest="trials_per_subject_class", type=int, default=4,
        help="0 usa tutti i trial; default 4 per ogni cella subject x class.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fmin", type=float, default=4.0)
    parser.add_argument("--fmax", type=float, default=45.0)
    parser.add_argument("--noise-half-width", type=float, default=1.0)
    parser.add_argument("--target-exclusion-half-width", type=float, default=0.30)
    parser.add_argument("--max-harmonics", type=int, default=3)
    parser.add_argument(
        "--spectral-channels", nargs="+", default=["all"],
        help="all oppure indici di canale numerici per PSD/SNR.",
    )
    parser.add_argument(
        "--display-channels", nargs="*", type=int, default=None,
        help="Indici mostrati nei pannelli; default: indici equidistanti.",
    )
    parser.add_argument("--n-display-channels", type=int, default=8)
    parser.add_argument("--trial-index", type=int, default=None)
    parser.add_argument("--label", type=str, default="10.00")
    parser.add_argument("--subject", type=str, default=None)
    parser.add_argument("--trial-in-class", type=int, default=0)
    parser.add_argument(
        "--class-examples", action=argparse.BooleanOptionalAction, default=True,
        help="Genera un pannello single-trial per ciascuna classe.",
    )
    parser.add_argument("--figure-dpi", type=int, default=300)
    parser.add_argument("--skip-input-hash-check", action="store_true")
    parser.add_argument(
        "--strict", action="store_true",
        help="Modalità finale: non consente di saltare il confronto SHA-256.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.trials_per_subject_class < 0:
        parser.error("--trials-per-subject-class deve essere >= 0.")
    if not 0 < args.fmin < args.fmax:
        parser.error("Richiesto 0 < fmin < fmax.")
    if args.noise_half_width <= args.target_exclusion_half_width:
        parser.error(
            "--noise-half-width deve superare --target-exclusion-half-width."
        )
    if args.max_harmonics < 1:
        parser.error("--max-harmonics deve essere >= 1.")
    if args.n_display_channels < 1:
        parser.error("--n-display-channels deve essere >= 1.")
    if args.figure_dpi < 72:
        parser.error("--figure-dpi deve essere >= 72.")
    if args.strict and args.skip_input_hash_check:
        parser.error(
            "--strict non è compatibile con --skip-input-hash-check: gli "
            "asset finali devono essere collegati tramite SHA-256 al codice 19."
        )
    return args


# ----------------------------------------------------------------------
# FILE, JSON, HASH E OUTPUT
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


def preflight_output(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output non vuoto: {path}. Usare --overwrite per rigenerare "
                "soltanto gli asset EDA del codice 19b."
            )
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def save_figure_pair(
    figure: plt.Figure, directory: Path, stem: str, dpi: int
) -> list[Path]:
    directory.mkdir(parents=True, exist_ok=True)
    png, pdf = directory / f"{stem}.png", directory / f"{stem}.pdf"
    figure.savefig(png, dpi=dpi, bbox_inches="tight")
    figure.savefig(pdf, bbox_inches="tight")
    plt.close(figure)
    return [png, pdf]


# ----------------------------------------------------------------------
# NORMALIZZAZIONE E CARICAMENTO SICURO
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


def label_frequency(value: Any) -> float:
    try:
        return float(normalize_label(value))
    except ValueError:
        return float("nan")


def normalize_subject(value: Any) -> str:
    text = str(value).strip()
    try:
        number = float(text)
        if np.isfinite(number) and abs(number - round(number)) < 1e-10:
            return str(int(round(number)))
    except ValueError:
        pass
    return text


def numeric_sort_key(value: Any) -> tuple[int, float | str]:
    text = normalize_label(value)
    try:
        return 0, float(text)
    except ValueError:
        return 1, text


def command_for_frequency(frequency: float) -> str:
    closest = min(
        ILLUSTRATIVE_COMMANDS,
        key=lambda candidate: abs(candidate - frequency),
    )
    return (
        ILLUSTRATIVE_COMMANDS[closest]
        if abs(closest - frequency) < 0.02 else "UNMAPPED_TARGET"
    )


def load_data(
    npz_path: Path, metadata_path: Path
) -> tuple[np.ndarray, np.ndarray, float, pd.DataFrame]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"NPZ non trovato: {npz_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata non trovati: {metadata_path}")
    # Non viene abilitato pickle. I vecchi object array accessori non sono
    # necessari: label e command vengono letti dal CSV canonico.
    with np.load(npz_path, allow_pickle=False) as archive:
        missing = [key for key in ["X", "y"] if key not in archive.files]
        if missing:
            raise KeyError(f"Chiavi NPZ obbligatorie mancanti: {missing}")
        X = np.asarray(archive["X"])
        y = np.asarray(archive["y"]).reshape(-1)
        sfreq = (
            float(np.asarray(archive["sfreq"]).reshape(-1)[0])
            if "sfreq" in archive.files else float("nan")
        )
    metadata = pd.read_csv(metadata_path)
    return X, y, sfreq, metadata


# ----------------------------------------------------------------------
# VALIDAZIONE CONTRO IL MANIFEST DEL CODICE 19
# ----------------------------------------------------------------------


def check_row(
    check: str, category: str, severity: str, expected: Any,
    observed: Any, passed: bool, detail: str,
) -> dict[str, Any]:
    return {
        "check": check, "category": category, "severity": severity,
        "expected": expected, "observed": observed,
        "passed": bool(passed), "detail": detail,
    }


def finite_in_batches(array: np.ndarray, batch_size: int = 128) -> bool:
    for start in range(0, len(array), batch_size):
        if not np.isfinite(array[start:start + batch_size]).all():
            return False
    return True


def validate_inputs(
    X: np.ndarray,
    y_raw: np.ndarray,
    sfreq: float,
    metadata: pd.DataFrame,
    npz_path: Path,
    metadata_path: Path,
    inventory_manifest_path: Path,
    skip_hash_check: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray, pd.DataFrame]:
    if not inventory_manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest codice 19 non trovato: {inventory_manifest_path}"
        )
    manifest = json.loads(inventory_manifest_path.read_text(encoding="utf-8"))
    checks: list[dict[str, Any]] = []
    manifest_status = str(manifest.get("status", "missing"))
    accepted_status = manifest_status in {
        "complete_and_validated", "complete_with_reference_deviations"
    }
    checks.append(check_row(
        "inventory_manifest_status", "provenance", "critical",
        "complete_and_validated or complete_with_reference_deviations",
        manifest_status, accepted_status,
        "Il codice 19 deve aver validato gli stessi artefatti locali.",
    ))

    observed_shape = list(X.shape)
    manifest_shape = manifest.get("local_observation", {}).get(
        "shape_trials_channels_samples"
    )
    checks.append(check_row(
        "shape_matches_inventory", "provenance", "critical",
        manifest_shape, observed_shape, observed_shape == manifest_shape,
        "Impedisce di usare un NPZ diverso da quello inventariato.",
    ))

    dataset_key = manifest.get("dataset", {}).get("key")
    checks.append(check_row(
        "dataset_identity", "provenance", "critical",
        EXPECTED_DATASET, dataset_key, dataset_key == EXPECTED_DATASET,
        "Il codice 19b corrente è l'EDA MAMEM1, non un benchmark deep.",
    ))

    if not skip_hash_check:
        observed_npz_hash = sha256_file(npz_path)
        observed_metadata_hash = sha256_file(metadata_path)
        expected_npz_hash = manifest.get("input_files", {}).get("npz", {}).get("sha256")
        expected_metadata_hash = manifest.get("input_files", {}).get(
            "metadata", {}
        ).get("sha256")
        checks.extend([
            check_row(
                "npz_sha256_matches_inventory", "provenance", "critical",
                expected_npz_hash, observed_npz_hash,
                bool(expected_npz_hash and observed_npz_hash == expected_npz_hash),
                "Hash del segnale rispetto al codice 19.",
            ),
            check_row(
                "metadata_sha256_matches_inventory", "provenance", "critical",
                expected_metadata_hash, observed_metadata_hash,
                bool(expected_metadata_hash and observed_metadata_hash == expected_metadata_hash),
                "Hash dei metadata rispetto al codice 19.",
            ),
        ])
    else:
        observed_npz_hash = observed_metadata_hash = None
        checks.append(check_row(
            "input_hash_check", "provenance", "information",
            "SHA-256 comparison", "skipped_by_user", True,
            "Usare il controllo hash nella generazione finale degli asset.",
        ))

    checks.append(check_row(
        "X_is_3d", "structure", "critical",
        "trials x channels x samples", tuple(X.shape), X.ndim == 3,
        "Convenzione canonica degli array EEG.",
    ))
    if X.ndim != 3:
        raise ValueError(f"X deve essere 3-D, osservato {X.shape}")
    n_trials = len(X)
    y_numeric = pd.to_numeric(pd.Series(y_raw), errors="coerce")
    y_valid = bool(
        len(y_raw) == n_trials and y_numeric.notna().all()
        and np.allclose(y_numeric, np.round(y_numeric))
    )
    y = y_numeric.to_numpy(int) if y_valid else np.array([], dtype=int)
    checks.extend([
        check_row(
            "target_alignment", "structure", "critical",
            n_trials, len(y_raw), y_valid,
            "Un target intero per ciascun trial.",
        ),
        check_row(
            "metadata_alignment", "structure", "critical",
            n_trials, len(metadata), len(metadata) == n_trials,
            "Una riga metadata per ciascun trial.",
        ),
        check_row(
            "finite_signal", "signal", "critical",
            True, "checked_in_batches", finite_in_batches(X),
            "NaN/inf invalidano PSD e visualizzazioni.",
        ),
        check_row(
            "sampling_frequency", "signal", "critical",
            "> 0 Hz", sfreq, bool(np.isfinite(sfreq) and sfreq > 0),
            "La frequenza di campionamento proviene dal NPZ.",
        ),
    ])

    required_metadata = {"trial_index", "label", "label_id", "subject"}
    missing_columns = sorted(required_metadata.difference(metadata.columns))
    checks.append(check_row(
        "metadata_required_columns", "metadata", "critical",
        sorted(required_metadata), missing_columns or "all_present",
        not missing_columns,
        "Servono trial ID, label e subject ID per una EDA tracciabile.",
    ))
    if missing_columns:
        raise ValueError(f"Colonne metadata mancanti: {missing_columns}")

    # Il CSV può essere stato risalvato in un ordine fisico diverso. La chiave
    # trial_index, non il numero di riga corrente, definisce l'allineamento con
    # X e y. Prima la validiamo, poi rendiamo nuovamente canonico l'ordine.
    metadata = metadata.copy()
    trial_index = pd.to_numeric(metadata["trial_index"], errors="coerce")
    integral_trial_index = bool(
        trial_index.notna().all()
        and np.allclose(trial_index, np.round(trial_index))
    )
    trial_index_valid = bool(
        len(metadata) == n_trials
        and integral_trial_index
        and not trial_index.duplicated().any()
        and set(trial_index.to_numpy(int)) == set(range(n_trials))
    )
    checks.append(check_row(
        "canonical_trial_index", "metadata", "critical",
        f"unique integer permutation of 0..{n_trials - 1}",
        "valid" if trial_index_valid else "invalid", trial_index_valid,
        "trial_index collega ogni misura EDA al trial canonico e consente "
        "di riordinare in sicurezza il CSV.",
    ))
    if trial_index_valid:
        metadata["trial_index"] = trial_index.to_numpy(int)
        metadata = (
            metadata.sort_values("trial_index", kind="stable")
            .reset_index(drop=True)
        )

    metadata["subject"] = metadata["subject"].map(normalize_subject)
    metadata["label"] = metadata["label"].map(normalize_label)
    metadata_label_id = pd.to_numeric(metadata["label_id"], errors="coerce")
    label_alignment = bool(
        y_valid and len(metadata) == n_trials and metadata_label_id.notna().all()
        and np.array_equal(metadata_label_id.to_numpy(int), y)
    )
    checks.append(check_row(
        "metadata_label_id_matches_y", "metadata", "critical",
        True, label_alignment, label_alignment,
        "Verifica trial-wise del target.",
    ))
    frequencies = metadata["label"].map(label_frequency)
    frequency_valid = bool(
        frequencies.notna().all() and np.isfinite(frequencies).all()
        and (frequencies > 0).all()
    )
    checks.append(check_row(
        "numeric_positive_frequency_labels", "target", "critical",
        True, sorted(frequencies.unique().tolist()) if frequency_valid else "invalid",
        frequency_valid,
        "La frequenza è il label descrittivo, non una feature in input.",
    ))
    metadata["frequency_hz"] = frequencies
    observed_frequencies = sorted(frequencies.unique().tolist())
    frequency_set_matches = bool(
        len(observed_frequencies) == len(EXPECTED_FREQUENCIES_HZ)
        and np.allclose(
            observed_frequencies, EXPECTED_FREQUENCIES_HZ, atol=0.02
        )
    )
    checks.append(check_row(
        "mamem1_frequency_set", "target", "critical",
        EXPECTED_FREQUENCIES_HZ, observed_frequencies,
        frequency_set_matches,
        "Verifica le cinque frequenze MAMEM1 attese.",
    ))

    observed_subjects = sorted(
        metadata["subject"].unique().tolist(), key=numeric_sort_key
    )
    manifest_subjects = [
        normalize_subject(subject)
        for subject in manifest.get("local_observation", {}).get("subjects", [])
    ]
    subject_set_matches = set(observed_subjects) == set(manifest_subjects)
    checks.append(check_row(
        "subject_set_matches_inventory", "provenance", "critical",
        manifest_subjects, observed_subjects, subject_set_matches,
        "L'EDA deve usare gli stessi undici soggetti inventariati.",
    ))
    manifest_sfreq = manifest.get("local_observation", {}).get(
        "sampling_frequency_hz"
    )
    sfreq_matches = bool(
        manifest_sfreq is not None
        and np.isclose(float(manifest_sfreq), sfreq)
    )
    checks.append(check_row(
        "sfreq_matches_inventory", "provenance", "critical",
        manifest_sfreq, sfreq, sfreq_matches,
        "La PSD deve usare la stessa frequenza di campionamento inventariata.",
    ))
    if "command" not in metadata.columns:
        metadata["command"] = metadata["frequency_hz"].map(command_for_frequency)
    else:
        metadata["command"] = metadata["command"].astype(str)

    checks.append(check_row(
        "no_classification_metrics", "interpretation", "information",
        "EDA only", "EDA only", True,
        "Il codice non calcola predizioni, accuracy, F1, AUC o kappa.",
    ))
    source_info = {
        "npz_sha256": observed_npz_hash,
        "metadata_sha256": observed_metadata_hash,
        "inventory_manifest": str(inventory_manifest_path.resolve()),
        "inventory_manifest_status": manifest_status,
    }
    return checks, source_info, y, metadata


# ----------------------------------------------------------------------
# SELEZIONE DETERMINISTICA DI TRIAL E CANALI
# ----------------------------------------------------------------------


def select_balanced_trials(
    metadata: pd.DataFrame, per_subject_class: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    selected = []
    for (subject, label_id), subset in metadata.groupby(
        ["subject", "label_id"], sort=True
    ):
        indices = subset.index.to_numpy(int)
        if per_subject_class > 0 and len(indices) > per_subject_class:
            indices = np.sort(rng.choice(
                indices, size=per_subject_class, replace=False
            ))
        for trial_index in indices:
            selected.append({
                "canonical_trial_index": int(trial_index),
                "subject": subject,
                "label_id": int(metadata.loc[trial_index, "label_id"]),
                "label": str(metadata.loc[trial_index, "label"]),
                "frequency_hz": float(metadata.loc[trial_index, "frequency_hz"]),
                "command": str(metadata.loc[trial_index, "command"]),
                "selection_seed": seed,
                "selection_rule": (
                    "all_trials" if per_subject_class == 0
                    else f"up_to_{per_subject_class}_trials_per_subject_class"
                ),
            })
    return pd.DataFrame(selected).sort_values("canonical_trial_index")


def resolve_spectral_channels(values: list[str], n_channels: int) -> np.ndarray:
    if len(values) == 1 and values[0].lower() == "all":
        return np.arange(n_channels, dtype=int)
    try:
        channels = np.array(sorted(set(int(value) for value in values)), dtype=int)
    except ValueError as error:
        raise ValueError("--spectral-channels richiede 'all' o indici interi.") from error
    if len(channels) == 0 or channels.min() < 0 or channels.max() >= n_channels:
        raise ValueError(
            f"Canali spettrali fuori range 0..{n_channels - 1}: {channels.tolist()}"
        )
    return channels


def resolve_display_channels(
    explicit: list[int] | None, n_display: int, n_channels: int
) -> np.ndarray:
    if explicit:
        channels = np.array(sorted(set(explicit)), dtype=int)
        if channels.min() < 0 or channels.max() >= n_channels:
            raise ValueError(
                f"Canali display fuori range 0..{n_channels - 1}: {channels.tolist()}"
            )
        return channels
    return np.unique(np.linspace(
        0, n_channels - 1, min(n_display, n_channels), dtype=int
    ))


def choose_trial(
    metadata: pd.DataFrame, label: str | None, subject: str | None,
    trial_index: int | None, trial_in_class: int,
) -> int:
    if trial_index is not None:
        if trial_index < 0 or trial_index >= len(metadata):
            raise ValueError(
                f"--trial-index deve essere in 0..{len(metadata) - 1}."
            )
        return int(trial_index)
    mask = np.ones(len(metadata), dtype=bool)
    if label is not None:
        target = label_frequency(label)
        mask &= np.isclose(
            metadata["frequency_hz"].to_numpy(float), target, atol=0.02
        )
    if subject is not None:
        mask &= metadata["subject"].astype(str).to_numpy() == normalize_subject(subject)
    candidates = np.flatnonzero(mask)
    if not len(candidates):
        raise ValueError(
            f"Nessun trial per label={label}, subject={subject}. "
            f"Label disponibili: {sorted(metadata['label'].unique(), key=numeric_sort_key)}"
        )
    position = min(max(int(trial_in_class), 0), len(candidates) - 1)
    return int(candidates[position])


# ----------------------------------------------------------------------
# PSD E SCORE DESCRITTIVI
# ----------------------------------------------------------------------


def trial_psd(
    trial: np.ndarray, channels: np.ndarray, sfreq: float
) -> tuple[np.ndarray, np.ndarray]:
    selected = detrend(
        np.asarray(trial[channels], dtype=np.float64), axis=-1, type="constant"
    )
    frequencies, psd = welch(
        selected, fs=sfreq, window="hann", nperseg=selected.shape[-1],
        noverlap=0, detrend=False, scaling="density", axis=-1,
    )
    return frequencies, psd.mean(axis=0)


def local_snr_db(
    frequencies: np.ndarray,
    psd: np.ndarray,
    target_hz: float,
    noise_half_width_hz: float,
    target_exclusion_half_width_hz: float,
) -> tuple[float, float, float]:
    target_index = int(np.argmin(np.abs(frequencies - target_hz)))
    target_power = float(psd[target_index])
    noise_mask = (
        (frequencies >= target_hz - noise_half_width_hz)
        & (frequencies <= target_hz + noise_half_width_hz)
        & (np.abs(frequencies - target_hz) > target_exclusion_half_width_hz)
    )
    noise_power = float(np.mean(psd[noise_mask])) if noise_mask.any() else np.nan
    snr = (
        float(10 * np.log10((target_power + 1e-30) / (noise_power + 1e-30)))
        if np.isfinite(noise_power) else np.nan
    )
    return snr, float(frequencies[target_index]), float(10 * np.log10(target_power + 1e-30))


def candidate_response(
    frequencies: np.ndarray,
    psd: np.ndarray,
    target_hz: float,
    config: SpectralConfig,
) -> dict[str, Any]:
    harmonic_rows = []
    for harmonic in range(1, config.max_harmonics + 1):
        frequency = harmonic * target_hz
        if frequency > config.fmax_hz or frequency >= frequencies[-1]:
            continue
        snr, bin_hz, power_db = local_snr_db(
            frequencies, psd, frequency,
            config.noise_half_width_hz,
            config.target_exclusion_half_width_hz,
        )
        harmonic_rows.append({
            "harmonic": harmonic, "requested_hz": frequency,
            "fft_bin_hz": bin_hz, "snr_db": snr, "power_db": power_db,
        })
    if not harmonic_rows:
        return {
            "fundamental_snr_db": np.nan, "fundamental_bin_hz": np.nan,
            "fundamental_power_db": np.nan, "harmonic_score_db": np.nan,
            "n_harmonics_used": 0,
        }
    weights = np.array([1 / row["harmonic"] for row in harmonic_rows], dtype=float)
    snrs = np.array([row["snr_db"] for row in harmonic_rows], dtype=float)
    valid = np.isfinite(snrs)
    harmonic_score = (
        float(np.average(snrs[valid], weights=weights[valid]))
        if valid.any() else np.nan
    )
    fundamental = harmonic_rows[0]
    return {
        "fundamental_snr_db": fundamental["snr_db"],
        "fundamental_bin_hz": fundamental["fft_bin_hz"],
        "fundamental_power_db": fundamental["power_db"],
        "harmonic_score_db": harmonic_score,
        "n_harmonics_used": len(harmonic_rows),
    }


def compute_spectral_tables(
    X: np.ndarray,
    metadata: pd.DataFrame,
    selected_trials: pd.DataFrame,
    spectral_channels: np.ndarray,
    sfreq: float,
    config: SpectralConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    target_table = (
        metadata[["label_id", "label", "frequency_hz"]]
        .drop_duplicates().sort_values("label_id")
    )
    response_rows: list[dict[str, Any]] = []
    class_psd_sum: dict[int, np.ndarray] = {}
    class_psd_count: dict[int, int] = {}
    common_frequencies: np.ndarray | None = None

    for position, trial in enumerate(selected_trials.itertuples(index=False), start=1):
        trial_index = int(trial.canonical_trial_index)
        frequencies, psd = trial_psd(
            X[trial_index], spectral_channels, sfreq
        )
        if common_frequencies is None:
            common_frequencies = frequencies
        label_id = int(trial.label_id)
        class_psd_sum[label_id] = class_psd_sum.get(label_id, 0) + psd
        class_psd_count[label_id] = class_psd_count.get(label_id, 0) + 1
        for candidate in target_table.itertuples(index=False):
            scores = candidate_response(
                frequencies, psd, float(candidate.frequency_hz), config
            )
            response_rows.append({
                "canonical_trial_index": trial_index,
                "subject": str(trial.subject),
                "true_label_id": label_id,
                "true_label": str(trial.label),
                "true_frequency_hz": float(trial.frequency_hz),
                "candidate_label_id": int(candidate.label_id),
                "candidate_label": str(candidate.label),
                "candidate_frequency_hz": float(candidate.frequency_hz),
                "is_true_target": label_id == int(candidate.label_id),
                **scores,
            })
        if position % 25 == 0 or position == len(selected_trials):
            print(
                f"  spectral EDA: {position}/{len(selected_trials)} trials",
                flush=True,
            )

    response = pd.DataFrame(response_rows)
    true_response = response[response["is_true_target"]].copy()
    if common_frequencies is None:
        raise RuntimeError("Nessun trial selezionato per l'EDA.")
    frequency_mask = (
        (common_frequencies >= config.fmin_hz)
        & (common_frequencies <= config.fmax_hz)
    )
    psd_frame = pd.DataFrame({
        "frequency_hz": common_frequencies[frequency_mask]
    })
    for label_id, total in sorted(class_psd_sum.items()):
        mean_psd = total / class_psd_count[label_id]
        psd_frame[f"label_{label_id}_psd_db"] = (
            10 * np.log10(mean_psd[frequency_mask] + 1e-30)
        )
        psd_frame[f"label_{label_id}_n_trials"] = class_psd_count[label_id]
    return response, true_response, psd_frame


# ----------------------------------------------------------------------
# FIGURE REPORT-READY
# ----------------------------------------------------------------------


def add_frequency_lines(
    axis: plt.Axes, target_hz: float, fmin: float, fmax: float,
    max_harmonics: int,
) -> None:
    for harmonic in range(1, max_harmonics + 1):
        frequency = harmonic * target_hz
        if fmin <= frequency <= fmax:
            axis.axvline(
                frequency, color="#C43C39", linewidth=1.0,
                linestyle="-" if harmonic == 1 else ":", alpha=0.8,
            )


def plot_trial_panel(
    X: np.ndarray,
    metadata: pd.DataFrame,
    trial_index: int,
    display_channels: np.ndarray,
    sfreq: float,
    config: SpectralConfig,
    figures_dir: Path,
    stem: str,
    dpi: int,
) -> list[Path]:
    x = detrend(
        np.asarray(X[trial_index, display_channels], dtype=float),
        axis=-1, type="constant",
    )
    row = metadata.iloc[trial_index]
    target_hz = float(row["frequency_hz"])
    times = np.arange(x.shape[-1]) / sfreq
    standardized = (
        (x - x.mean(axis=1, keepdims=True))
        / (x.std(axis=1, keepdims=True) + 1e-12)
    )
    offsets = np.arange(len(display_channels))[::-1] * 3.0
    frequencies, mean_psd = trial_psd(
        X[trial_index], display_channels, sfreq
    )
    frequency_mask = (
        (frequencies >= config.fmin_hz)
        & (frequencies <= config.fmax_hz)
    )
    mean_signal = x.mean(axis=0)
    fft_frequencies = np.fft.rfftfreq(x.shape[-1], d=1 / sfreq)
    # La media delle ampiezze per canale evita la cancellazione dovuta a
    # differenze di fase tra elettrodi, senza effettuare channel selection.
    fft_amplitude = np.abs(np.fft.rfft(x, axis=-1)).mean(axis=0)
    fft_mask = (
        (fft_frequencies >= config.fmin_hz)
        & (fft_frequencies <= config.fmax_hz)
    )
    spec_nperseg = min(x.shape[-1], max(64, int(round(2 * sfreq))))
    spec_noverlap = min(spec_nperseg - 1, int(round(0.75 * spec_nperseg)))
    spec_f, spec_t, spec_power = spectrogram(
        x, fs=sfreq, window="hann", nperseg=spec_nperseg,
        noverlap=spec_noverlap, detrend="constant", scaling="density",
        axis=-1,
    )
    mean_spec_power = spec_power.mean(axis=0)
    spec_mask = (spec_f >= config.fmin_hz) & (spec_f <= config.fmax_hz)

    figure = plt.figure(figsize=(15, 11))
    grid = figure.add_gridspec(3, 2, height_ratios=[1.25, 1, 1])
    axis_time = figure.add_subplot(grid[0, :])
    for index, channel in enumerate(display_channels):
        axis_time.plot(
            times, standardized[index] + offsets[index], linewidth=0.8,
            label=f"ch {channel}",
        )
    axis_time.set_title(
        f"MAMEM1 trial {trial_index} | target={row['label']} Hz | "
        f"command={row['command']} | subject={row['subject']}"
    )
    axis_time.set_xlim(times[0], times[-1])
    axis_time.set_xlabel("Time (s)")
    axis_time.set_ylabel("Z-scored channel traces + offset")
    axis_time.grid(alpha=0.2)
    axis_time.text(
        0.01, 0.98,
        "Input is the EEG time series; target frequency is used only as the label.",
        transform=axis_time.transAxes, va="top", fontsize=9,
        bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8},
    )

    axis_mean = figure.add_subplot(grid[1, 0])
    axis_mean.plot(times, mean_signal, color="#2878B5")
    axis_mean.set_title("Mean waveform over displayed channel indices")
    axis_mean.set_xlabel("Time (s)")
    axis_mean.set_ylabel("Amplitude (stored units)")
    axis_mean.grid(alpha=0.2)

    axis_fft = figure.add_subplot(grid[1, 1])
    axis_fft.plot(fft_frequencies[fft_mask], fft_amplitude[fft_mask])
    add_frequency_lines(
        axis_fft, target_hz, config.fmin_hz, config.fmax_hz,
        config.max_harmonics,
    )
    axis_fft.set_title("Mean channel-wise FFT amplitude")
    axis_fft.set_xlabel("Frequency (Hz)")
    axis_fft.set_ylabel("Amplitude")
    axis_fft.grid(alpha=0.2)

    axis_psd = figure.add_subplot(grid[2, 0])
    axis_psd.plot(
        frequencies[frequency_mask],
        10 * np.log10(mean_psd[frequency_mask] + 1e-30),
        color="#3C9D5A",
    )
    add_frequency_lines(
        axis_psd, target_hz, config.fmin_hz, config.fmax_hz,
        config.max_harmonics,
    )
    axis_psd.set_title("Welch PSD over displayed channels")
    axis_psd.set_xlabel("Frequency (Hz)")
    axis_psd.set_ylabel("PSD (dB)")
    axis_psd.grid(alpha=0.2)

    axis_spec = figure.add_subplot(grid[2, 1])
    image = axis_spec.pcolormesh(
        spec_t, spec_f[spec_mask],
        10 * np.log10(mean_spec_power[spec_mask] + 1e-30),
        shading="auto", cmap="viridis",
    )
    axis_spec.axhline(target_hz, color="white", linewidth=1.2)
    axis_spec.set_title("Mean channel-wise spectrogram")
    axis_spec.set_xlabel("Time (s)")
    axis_spec.set_ylabel("Frequency (Hz)")
    figure.colorbar(image, ax=axis_spec, label="PSD (dB)")
    figure.tight_layout()
    return save_figure_pair(figure, figures_dir, stem, dpi)


def plot_class_mean_psd(
    psd_frame: pd.DataFrame,
    label_table: pd.DataFrame,
    figures_dir: Path,
    dpi: int,
) -> list[Path]:
    figure, axis = plt.subplots(figsize=(12, 6.5))
    for row in label_table.itertuples(index=False):
        column = f"label_{int(row.label_id)}_psd_db"
        axis.plot(
            psd_frame["frequency_hz"], psd_frame[column], linewidth=1.4,
            label=f"{row.label} Hz → {row.command}",
        )
        axis.axvline(float(row.frequency_hz), linewidth=0.7, alpha=0.25)
    axis.set_title(
        "MAMEM1 descriptive mean PSD by true target class\n"
        "Averaged across the registered EDA trial sample and selected spectral channels"
    )
    axis.set_xlabel("Frequency (Hz)")
    axis.set_ylabel("PSD (dB)")
    axis.grid(alpha=0.25)
    axis.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    return save_figure_pair(figure, figures_dir, "class_mean_psd", dpi)


def plot_response_matrices(
    response: pd.DataFrame,
    figures_dir: Path,
    dpi: int,
) -> list[Path]:
    summaries = []
    for metric in ["fundamental_snr_db", "harmonic_score_db"]:
        summaries.append(response.pivot_table(
            index="true_label", columns="candidate_label",
            values=metric, aggfunc="mean"
        ))
    ordered = sorted(response["true_label"].unique(), key=numeric_sort_key)
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
    titles = ["Fundamental local SNR (dB)", "Weighted harmonic SNR score (dB)"]
    for axis, matrix, title in zip(axes, summaries, titles):
        matrix = matrix.reindex(index=ordered, columns=ordered)
        image = axis.imshow(matrix.to_numpy(float), cmap="viridis", aspect="auto")
        axis.set_xticks(range(len(ordered)), ordered, rotation=45, ha="right")
        axis.set_yticks(range(len(ordered)), ordered)
        axis.set_xlabel("Candidate frequency (Hz)")
        axis.set_ylabel("True target label (Hz)")
        axis.set_title(title)
        for row in range(len(ordered)):
            for column in range(len(ordered)):
                value = matrix.iloc[row, column]
                axis.text(
                    column, row, f"{value:.1f}" if np.isfinite(value) else "NA",
                    ha="center", va="center", fontsize=8,
                    color="white" if np.isfinite(value) and value > np.nanmedian(matrix) else "black",
                )
        figure.colorbar(image, ax=axis, fraction=0.046)
    figure.suptitle(
        "Descriptive frequency-response matrices — these are not confusion matrices"
    )
    figure.tight_layout()
    return save_figure_pair(figure, figures_dir, "frequency_response_matrices", dpi)


def plot_target_snr_distribution(
    true_response: pd.DataFrame,
    figures_dir: Path,
    dpi: int,
    seed: int,
) -> list[Path]:
    labels = sorted(true_response["true_label"].unique(), key=numeric_sort_key)
    values = [
        true_response.loc[
            true_response["true_label"] == label, "fundamental_snr_db"
        ].dropna().to_numpy(float)
        for label in labels
    ]
    figure, axis = plt.subplots(figsize=(10, 6))
    axis.boxplot(values, tick_labels=labels, showfliers=False)
    rng = np.random.default_rng(seed)
    for position, group in enumerate(values, start=1):
        jitter = rng.normal(position, 0.045, size=len(group))
        axis.scatter(jitter, group, s=12, alpha=0.35, color="#2878B5")
    axis.axhline(0, color="grey", linestyle="--", linewidth=1)
    axis.set_title("Target-frequency local SNR by true SSVEP class")
    axis.set_xlabel("True target frequency (Hz)")
    axis.set_ylabel("Fundamental local SNR (dB)")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return save_figure_pair(figure, figures_dir, "target_snr_by_class", dpi)


def plot_subject_class_heatmap(
    subject_class: pd.DataFrame,
    figures_dir: Path,
    dpi: int,
) -> list[Path]:
    matrix = subject_class.pivot(
        index="subject", columns="true_label", values="mean_fundamental_snr_db"
    )
    subjects = sorted(matrix.index.astype(str), key=numeric_sort_key)
    labels = sorted(matrix.columns.astype(str), key=numeric_sort_key)
    matrix.index = matrix.index.astype(str)
    matrix.columns = matrix.columns.astype(str)
    matrix = matrix.reindex(index=subjects, columns=labels)
    figure, axis = plt.subplots(figsize=(9, 7))
    image = axis.imshow(matrix.to_numpy(float), cmap="coolwarm", aspect="auto")
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(subjects)), subjects)
    axis.set_xlabel("True target frequency (Hz)")
    axis.set_ylabel("Subject")
    axis.set_title("Between-subject heterogeneity of target-frequency local SNR")
    for row in range(len(subjects)):
        for column in range(len(labels)):
            value = matrix.iloc[row, column]
            axis.text(
                column, row, f"{value:.1f}" if np.isfinite(value) else "NA",
                ha="center", va="center", fontsize=8,
            )
    figure.colorbar(image, ax=axis, label="Mean local SNR (dB)")
    figure.tight_layout()
    return save_figure_pair(figure, figures_dir, "subject_class_target_snr", dpi)


# ----------------------------------------------------------------------
# TABELLE RIASSUNTIVE E NOTE REPORT
# ----------------------------------------------------------------------


def build_summaries(
    true_response: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    class_summary = (
        true_response.groupby(
            ["true_label_id", "true_label", "true_frequency_hz"], as_index=False
        ).agg(
            n_sampled_trials=("canonical_trial_index", "nunique"),
            n_subjects=("subject", "nunique"),
            mean_fundamental_snr_db=("fundamental_snr_db", "mean"),
            std_fundamental_snr_db=("fundamental_snr_db", "std"),
            median_fundamental_snr_db=("fundamental_snr_db", "median"),
            mean_harmonic_score_db=("harmonic_score_db", "mean"),
            std_harmonic_score_db=("harmonic_score_db", "std"),
        )
        .sort_values("true_label_id")
    )
    subject_class = (
        true_response.groupby(
            ["subject", "true_label_id", "true_label"], as_index=False
        ).agg(
            n_sampled_trials=("canonical_trial_index", "nunique"),
            mean_fundamental_snr_db=("fundamental_snr_db", "mean"),
            std_fundamental_snr_db=("fundamental_snr_db", "std"),
            mean_harmonic_score_db=("harmonic_score_db", "mean"),
        )
    )
    return class_summary, subject_class


def markdown_table(frame: pd.DataFrame) -> str:
    """Crea una tabella Markdown senza dipendere dal pacchetto tabulate."""
    if frame.empty:
        return "_No data available._"
    display = frame.copy()
    for column in display.select_dtypes(include=["float"]).columns:
        display[column] = display[column].map(
            lambda value: f"{value:.4f}" if np.isfinite(value) else "NA"
        )
    display = display.fillna("NA")
    headers = [str(column) for column in display.columns]
    rows = [headers, ["---"] * len(headers)]
    rows.extend([
        [str(value).replace("|", "\\|") for value in values]
        for values in display.itertuples(index=False, name=None)
    ])
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def write_report_notes(
    path: Path,
    X: np.ndarray,
    sfreq: float,
    selected_trials: pd.DataFrame,
    class_summary: pd.DataFrame,
) -> None:
    lines = [
        "# MAMEM1 SSVEP exploratory signal analysis",
        "",
        "## Dataset observation",
        "",
        f"- Local array shape: `{tuple(X.shape)}` (trials, channels, samples).",
        f"- Sampling frequency: `{sfreq:.3f} Hz`.",
        f"- Time support: `{(X.shape[-1] - 1) / sfreq:.3f} s` from the first to the last sample.",
        f"- Sample-count convention: `{X.shape[-1] / sfreq:.3f} s`.",
        f"- Spectral EDA sample: `{len(selected_trials)}` deterministically selected trials.",
        "",
        "## Interpretation contract",
        "",
        "- PSD and SNR summaries are descriptive signal analyses, not classification results.",
        "- The stimulation frequency is the target label and is not supplied as an input feature.",
        "- Channel indices are not interpreted anatomically because channel-name provenance is unavailable in the canonical NPZ.",
        "- The command mapping is illustrative and has not been clinically validated.",
        "- No statement of model superiority or clinical usability follows from these figures.",
        "",
        "## Class-level descriptive summary",
        "",
        markdown_table(class_summary),
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    figures_dir = output_dir / "figures"
    preflight_output(output_dir, args.overwrite)
    config = SpectralConfig(
        fmin_hz=args.fmin,
        fmax_hz=args.fmax,
        noise_half_width_hz=args.noise_half_width,
        target_exclusion_half_width_hz=args.target_exclusion_half_width,
        max_harmonics=args.max_harmonics,
        trials_per_subject_class=args.trials_per_subject_class,
        random_seed=args.seed,
    )

    print("\n" + "=" * 88)
    print("MAMEM1 SSVEP EXPLORATORY SIGNAL ANALYSIS")
    print("=" * 88)
    print(f"NPZ:               {args.npz.resolve()}")
    print(f"Metadata:          {args.metadata.resolve()}")
    print(f"Inventory manifest:{args.inventory_manifest.resolve()}")
    print(f"Output:            {output_dir}")
    print(f"Strict:            {args.strict}")

    X, y_raw, sfreq, metadata = load_data(args.npz, args.metadata)
    checks, source_info, _y, metadata = validate_inputs(
        X, y_raw, sfreq, metadata, args.npz, args.metadata,
        args.inventory_manifest, args.skip_input_hash_check,
    )
    checks_frame = pd.DataFrame(checks)
    checks_frame.to_csv(output_dir / "validation_checks.csv", index=False)
    critical_failures = checks_frame[
        (checks_frame["severity"] == "critical")
        & (~checks_frame["passed"].astype(bool))
    ]
    if not critical_failures.empty:
        raise RuntimeError(
            "Controlli MAMEM1 falliti:\n"
            + critical_failures[[
                "check", "expected", "observed", "detail"
            ]].to_string(index=False)
        )

    spectral_channels = resolve_spectral_channels(
        args.spectral_channels, X.shape[1]
    )
    display_channels = resolve_display_channels(
        args.display_channels, args.n_display_channels, X.shape[1]
    )
    selected_trials = select_balanced_trials(
        metadata, args.trials_per_subject_class, args.seed
    )
    selected_trials.to_csv(output_dir / "selected_trials.csv", index=False)
    channel_registry = pd.DataFrame([
        {
            "analysis": "spectral_aggregation",
            "selection_rule": (
                "all_channels" if len(spectral_channels) == X.shape[1]
                else "explicit_indices"
            ),
            "n_channels": len(spectral_channels),
            "channel_indices": " ".join(map(str, spectral_channels.tolist())),
            "anatomical_interpretation_allowed": False,
        },
        {
            "analysis": "single_trial_display",
            "selection_rule": (
                "explicit_indices" if args.display_channels else "evenly_spaced_indices"
            ),
            "n_channels": len(display_channels),
            "channel_indices": " ".join(map(str, display_channels.tolist())),
            "anatomical_interpretation_allowed": False,
        },
    ])
    channel_registry.to_csv(output_dir / "channel_registry.csv", index=False)

    print(
        f"Loaded shape:      {X.shape}\n"
        f"Sampling rate:     {sfreq:.3f} Hz\n"
        f"Time support:      {(X.shape[-1] - 1) / sfreq:.3f} s\n"
        f"Subjects:          {metadata['subject'].nunique()}\n"
        f"Classes:           {metadata['label_id'].nunique()}\n"
        f"Selected trials:   {len(selected_trials)}\n"
        f"Spectral channels: {len(spectral_channels)}",
        flush=True,
    )

    response, true_response, psd_frame = compute_spectral_tables(
        X, metadata, selected_trials, spectral_channels, sfreq, config
    )
    response.to_csv(output_dir / "spectral_response_trials.csv", index=False)
    true_response.to_csv(
        output_dir / "true_target_response_trials.csv", index=False
    )
    psd_frame.to_csv(output_dir / "class_mean_psd.csv", index=False)
    class_summary, subject_class = build_summaries(true_response)
    class_summary.to_csv(
        output_dir / "class_target_response_summary.csv", index=False
    )
    subject_class.to_csv(
        output_dir / "subject_class_target_response.csv", index=False
    )

    label_table = (
        metadata[["label_id", "label", "frequency_hz", "command"]]
        .drop_duplicates().sort_values("label_id")
    )
    figure_registry: list[dict[str, Any]] = []

    def register(
        figure_id: str, paths: list[Path], source_table: Path,
        caption: str,
    ) -> None:
        figure_registry.append({
            "figure_id": figure_id,
            "png_path": str(paths[0].resolve()),
            "pdf_path": str(paths[1].resolve()),
            "source_table": str(source_table.resolve()),
            "suggested_report_section": "3.5.2 SSVEP Exploratory Data Analysis",
            "suggested_caption": caption,
            "classification_result": False,
        })

    register(
        "class_mean_psd",
        plot_class_mean_psd(psd_frame, label_table, figures_dir, args.figure_dpi),
        output_dir / "class_mean_psd.csv",
        "Descriptive mean Welch PSD by true MAMEM1 target class; this is not classification performance.",
    )
    register(
        "frequency_response_matrices",
        plot_response_matrices(response, figures_dir, args.figure_dpi),
        output_dir / "spectral_response_trials.csv",
        "True-label grouped frequency-response summaries. These matrices contain no model predictions.",
    )
    register(
        "target_snr_by_class",
        plot_target_snr_distribution(
            true_response, figures_dir, args.figure_dpi, args.seed
        ),
        output_dir / "true_target_response_trials.csv",
        "Distribution of descriptive local SNR at each trial's true stimulation frequency.",
    )
    register(
        "subject_class_target_snr",
        plot_subject_class_heatmap(subject_class, figures_dir, args.figure_dpi),
        output_dir / "subject_class_target_response.csv",
        "Subject-level heterogeneity of descriptive target-frequency local SNR.",
    )

    example_indices: list[int] = []
    selected_index = choose_trial(
        metadata, args.label, args.subject,
        args.trial_index, args.trial_in_class,
    )
    example_indices.append(selected_index)
    if args.class_examples:
        for row in label_table.itertuples(index=False):
            example_indices.append(choose_trial(
                metadata, str(row.label), args.subject, None, args.trial_in_class
            ))
    example_indices = list(dict.fromkeys(example_indices))
    example_registry = []
    for trial_index in example_indices:
        row = metadata.iloc[trial_index]
        stem = (
            f"trial_{trial_index}_label_"
            f"{str(row['label']).replace('.', 'p')}_subject_{row['subject']}"
        )
        paths = plot_trial_panel(
            X, metadata, trial_index, display_channels, sfreq, config,
            figures_dir, stem, args.figure_dpi,
        )
        register(
            stem, paths, args.metadata,
            "Single-trial signal, FFT, Welch PSD and spectrogram for visual inspection only.",
        )
        example_registry.append({
            "canonical_trial_index": trial_index,
            "subject": row["subject"], "label_id": int(row["label_id"]),
            "label": row["label"], "frequency_hz": row["frequency_hz"],
            "command": row["command"],
            "png_path": str(paths[0].resolve()),
            "pdf_path": str(paths[1].resolve()),
        })
    pd.DataFrame(example_registry).to_csv(
        output_dir / "trial_example_registry.csv", index=False
    )
    pd.DataFrame(figure_registry).to_csv(
        output_dir / "figure_registry.csv", index=False
    )

    write_report_notes(
        output_dir / "report_ready_notes.md",
        X, sfreq, selected_trials, class_summary,
    )
    manifest = {
        "schema_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "descriptive_mamem1_ssvep_signal_eda",
        "command": sys.argv,
        "strict_mode": bool(args.strict),
        "input": {
            "npz": str(args.npz.resolve()),
            "metadata": str(args.metadata.resolve()),
            **source_info,
        },
        "observed_dataset": {
            "shape_trials_channels_samples": list(map(int, X.shape)),
            "sampling_frequency_hz": sfreq,
            "time_support_seconds": (X.shape[-1] - 1) / sfreq,
            "sample_count_over_sfreq_seconds": X.shape[-1] / sfreq,
            "subjects": sorted(metadata["subject"].unique(), key=numeric_sort_key),
            "target_frequencies_hz": label_table["frequency_hz"].tolist(),
        },
        "spectral_config": asdict(config),
        "channel_config": {
            "spectral_indices": spectral_channels.tolist(),
            "display_indices": display_channels.tolist(),
            "channel_names_available": False,
            "anatomical_interpretation_allowed": False,
        },
        "trial_selection": {
            "n_selected": len(selected_trials),
            "balanced_by": ["subject", "label_id"],
            "selection_seed": args.seed,
        },
        "interpretation_contract": {
            "classification_result": False,
            "frequency_is_target_not_input_feature": True,
            "frequency_response_matrix_is_confusion_matrix": False,
            "causal_neurophysiological_claim_allowed": False,
            "clinical_validation_claim_allowed": False,
            "command_mapping_is_illustrative": True,
        },
        "generated_files": sorted(
            str(path.relative_to(output_dir))
            for path in output_dir.rglob("*") if path.is_file()
        ),
        "python": sys.version,
        "platform": platform.platform(),
    }
    write_json(manifest, output_dir / "eda_manifest.json")

    print("\n" + "=" * 88)
    print("MAMEM1 EDA COMPLETATA")
    print("=" * 88)
    print(class_summary.to_string(index=False))
    print(f"\nFigures: {len(figure_registry)}")
    print(f"Results: {output_dir}")
    print(
        "Interpretation reminder: PSD/SNR are descriptive signal summaries, "
        "not classification results."
    )


if __name__ == "__main__":
    main()
