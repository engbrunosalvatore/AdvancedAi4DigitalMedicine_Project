#!/usr/bin/env python3

# ======================================================================
# 22c - SSVEPFORMER OFFLINE CAR REPLAY SIMULATOR
# ======================================================================
# Progetto: EEG-Based Assistive Command Selection in Digital Medicine
#
# SCOPO
# -----
# Questo programma riproduce trial SSVEP già registrati e appartenenti
# esclusivamente all'outer test di un esperimento prodotto dal nuovo 21b.
# Per ogni trial:
#
#   EEG registrato -> crop/canali del training -> FFT complessa
#   -> scaler outer-train -> ensemble SSVEPformer -> target predetto
#   -> mapping target/azione -> dinamica illustrativa di un'automobile
#
# Non acquisisce EEG online, non è un sistema real-time, non implementa un
# controllo veicolare reale e non costituisce una validazione safety/clinica.
# Il tempo della GUI è soltanto il tempo del replay grafico.
#
# MAPPING NAKANISHI2015
# ---------------------
# Le 12 classi vengono tutte utilizzate, senza ridurre il benchmark:
#
#   classi 0-2   -> STEER_LEFT,  intensità lieve/media/forte
#   classi 3-5   -> STEER_RIGHT, intensità lieve/media/forte
#   classi 6-8   -> ACCELERATE,  intensità lieve/media/forte
#   classi 9-11  -> BRAKE,       intensità lieve/media/forte
#
# Il mapping è illustrativo e viene letto da JSON. Vengono calcolate sia le
# metriche esatte sulle 12 classi sia le metriche sulle quattro famiglie.
# Una predizione sotto soglia produce NO_COMMAND: nessun nuovo input, sterzo
# che ritorna al centro e rallentamento passivo. Non è idle-state detection.
#
# PROTOCOLLI SUPPORTATI
# ---------------------
# mixed-subject:
#   usa l'outer test trial-level del run mixed-subject. Non misura soggetti
#   nuovi. Le probabilità dei seed richiesti vengono mediate.
#
# loso:
#   richiede --subject. Carica esclusivamente il fold in cui quel soggetto è
#   outer-test e media i checkpoint dei seed richiesti.
#
# MODALITÀ
# --------
# --preflight-only : un solo trial, controllo completo di shape e probabilità.
# --headless       : replay deterministico senza pygame; adatto al cluster.
# GUI              : automobile top-down, EEG, spettro, probabilità e log.
# ======================================================================

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import shutil
import sys
import time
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


DEFAULT_DATA = Path(
    "ssvep_processed_nakanishi2015/ssvep_dataset_raw_trials.npz"
)
DEFAULT_METADATA = Path(
    "ssvep_processed_nakanishi2015/ssvep_trial_metadata.csv"
)
DEFAULT_INVENTORY = Path(
    "results_new/dataset_inventory/ssvep/nakanishi2015/dataset_manifest.json"
)
DEFAULT_MODEL_ROOT = Path(
    "results_new/ssvep/ssvepformer/nakanishi2015_loso_seed42_44"
)
DEFAULT_MAPPING = Path("ssvep_car_command_mapping_nakanishi12.json")
DEFAULT_OUTPUT = Path("results_new/ssvep/simulators/car_replay")

FAMILY_ORDER = ["STEER_LEFT", "STEER_RIGHT", "ACCELERATE", "BRAKE"]


@dataclass(frozen=True)
class VehicleAction:
    class_id: Optional[int]
    family: str
    intensity: float
    display: str


@dataclass
class VehicleState:
    x_m: float = 0.0
    y_m: float = 42.0
    heading_rad: float = -math.pi / 2
    speed_mps: float = 0.0
    steering: float = 0.0
    throttle: float = 0.0
    brake: float = 0.0
    elapsed_seconds: float = 0.0
    distance_m: float = 0.0
    collisions: int = 0


class VehicleDynamics:
    """Dinamica 2-D puramente illustrativa, non un modello fisico validato."""

    def __init__(self, road_half_width: float = 45.0,
                 road_half_height: float = 58.0) -> None:
        self.state = VehicleState()
        self.road_half_width = float(road_half_width)
        self.road_half_height = float(road_half_height)
        self.max_speed_mps = 18.0
        self.acceleration_mps2 = 4.5
        self.brake_mps2 = 9.0
        self.linear_drag = 0.10
        self.rolling_drag_mps2 = 0.20
        self.max_turn_rate_rad_s = 1.35
        self.action = VehicleAction(None, "NO_COMMAND", 0.0, "NO COMMAND")
        self.action_time_remaining = 0.0
        self.trajectory: list[dict[str, Any]] = []

    def set_action(self, action: VehicleAction, hold_seconds: float) -> None:
        self.action = action
        self.action_time_remaining = max(float(hold_seconds), 0.0)

    def update(self, dt: float) -> None:
        state = self.state
        dt = min(max(float(dt), 1e-5), 0.10)
        active = self.action_time_remaining > 0
        family = self.action.family if active else "NO_COMMAND"
        intensity = self.action.intensity if active else 0.0
        target_steering = 0.0
        target_throttle = 0.0
        target_brake = 0.0
        if family == "STEER_LEFT":
            target_steering = -intensity
        elif family == "STEER_RIGHT":
            target_steering = intensity
        elif family == "ACCELERATE":
            target_throttle = intensity
        elif family == "BRAKE":
            target_brake = intensity

        # Gli attuatori raggiungono gradualmente il comando e tornano verso
        # zero quando non arriva un nuovo comando.
        response = min(1.0, 5.0 * dt)
        state.steering += (target_steering - state.steering) * response
        state.throttle += (target_throttle - state.throttle) * response
        state.brake += (target_brake - state.brake) * response

        acceleration = (
            self.acceleration_mps2 * state.throttle
            - self.brake_mps2 * state.brake
            - self.linear_drag * state.speed_mps
        )
        if state.speed_mps > 0:
            acceleration -= self.rolling_drag_mps2
        state.speed_mps = float(np.clip(
            state.speed_mps + acceleration * dt, 0.0, self.max_speed_mps
        ))
        speed_fraction = state.speed_mps / max(self.max_speed_mps, 1e-8)
        state.heading_rad += (
            state.steering * self.max_turn_rate_rad_s
            * (0.20 + 0.80 * speed_fraction) * dt
        )
        dx = math.cos(state.heading_rad) * state.speed_mps * dt
        dy = math.sin(state.heading_rad) * state.speed_mps * dt
        state.x_m += dx
        state.y_m += dy
        state.distance_m += math.hypot(dx, dy)
        state.elapsed_seconds += dt
        self.action_time_remaining = max(0.0, self.action_time_remaining - dt)

        collided = False
        if abs(state.x_m) > self.road_half_width:
            state.x_m = float(np.clip(
                state.x_m, -self.road_half_width, self.road_half_width
            ))
            collided = True
        if abs(state.y_m) > self.road_half_height:
            state.y_m = float(np.clip(
                state.y_m, -self.road_half_height, self.road_half_height
            ))
            collided = True
        if collided:
            state.collisions += 1
            state.speed_mps *= 0.20
            state.heading_rad += math.pi

        self.trajectory.append({
            "simulation_time_seconds": state.elapsed_seconds,
            "x_m": state.x_m,
            "y_m": state.y_m,
            "heading_rad": state.heading_rad,
            "speed_mps": state.speed_mps,
            "steering": state.steering,
            "throttle": state.throttle,
            "brake": state.brake,
            "active_family": family,
            "active_intensity": intensity,
            "collisions": state.collisions,
        })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline SSVEPformer car replay compatible with 21b."
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--inventory-manifest", type=Path,
                        default=DEFAULT_INVENTORY)
    parser.add_argument("--model-root", type=Path, default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--model-script", type=Path,
                        default=Path("21b-ssvepformer_paperlike.py"))
    parser.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--protocol", choices=["mixed-subject", "loso"],
                        default="loso")
    parser.add_argument("--subject", type=str)
    parser.add_argument("--seeds", nargs="+", type=int,
                        default=[42, 43, 44])
    parser.add_argument(
        "--replay-mode",
        choices=["dataset-order", "shuffle", "scripted-car"],
        default="scripted-car",
    )
    parser.add_argument("--max-trials", type=int, default=72)
    parser.add_argument("--threshold", type=float)
    parser.add_argument(
        "--threshold-source",
        choices=["none", "validation", "exploratory"], default="none",
    )
    parser.add_argument("--seconds-per-trial", type=float, default=1.5)
    parser.add_argument("--command-hold-seconds", type=float, default=0.75)
    parser.add_argument("--physics-hz", type=int, default=60)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"],
                        default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=940)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--start-paused", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    args.seeds = list(dict.fromkeys(args.seeds))
    if args.protocol == "loso" and args.subject is None:
        parser.error("--protocol loso richiede --subject.")
    if args.max_trials < 1 or args.physics_hz < 1:
        parser.error("--max-trials e --physics-hz devono essere >= 1.")
    if args.seconds_per_trial <= 0 or args.command_hold_seconds < 0:
        parser.error("Durate di replay non valide.")
    if args.threshold is None and args.threshold_source != "none":
        parser.error("--threshold-source richiede --threshold.")
    if args.threshold is not None:
        if not 0 < args.threshold < 1:
            parser.error("--threshold deve appartenere a (0,1).")
        if args.threshold_source == "none":
            parser.error(
                "Dichiarare --threshold-source validation oppure exploratory."
            )
    return args


def normalize_numeric_text(value: Any) -> str:
    text = str(value).strip()
    try:
        number = float(text)
        if abs(number - round(number)) < 1e-10:
            return str(int(round(number)))
        return f"{number:.8f}".rstrip("0").rstrip(".")
    except ValueError:
        return text


def normalize_subject(value: Any) -> str:
    return normalize_numeric_text(value)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.bool_)):
        return value.item()
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if np.isfinite(number) else None
    return value


def save_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(payload), indent=2, ensure_ascii=False,
                   allow_nan=False), encoding="utf-8"
    )


def prepare_output(path: Path, overwrite: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if not overwrite:
            raise FileExistsError(f"Output non vuoto: {path}; usare --overwrite.")
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def load_model_module(path: Path):
    if not path.is_file():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("ssvepformer21b_runtime", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Impossibile importare {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def safe_torch_load(path: Path) -> dict[str, Any]:
    try:
        checkpoint = torch.load(
            path, map_location="cpu", weights_only=False
        )
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint non canonico: {path}")
    return checkpoint


def load_mapping(path: Path, class_names: list[str], strict: bool
                 ) -> tuple[dict[int, VehicleAction], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = payload.get("classes", {})
    expected_ids = set(range(len(class_names)))
    observed_ids = {int(key) for key in rows}
    if observed_ids != expected_ids:
        raise ValueError(
            f"Mapping class IDs {sorted(observed_ids)} != {sorted(expected_ids)}"
        )
    mapping: dict[int, VehicleAction] = {}
    label_checks = []
    for class_id in sorted(expected_ids):
        row = rows[str(class_id)]
        family = str(row["family"]).upper()
        intensity = float(row["intensity"])
        if family not in FAMILY_ORDER or not 0 < intensity <= 1:
            raise ValueError(f"Mapping non valido per classe {class_id}: {row}")
        expected_label = normalize_numeric_text(row.get("expected_label", ""))
        observed_label = normalize_numeric_text(class_names[class_id])
        passed = not expected_label or expected_label == observed_label
        label_checks.append({
            "class_id": class_id, "expected_label": expected_label,
            "observed_label": observed_label, "passed": passed,
        })
        mapping[class_id] = VehicleAction(
            class_id, family, intensity, str(row.get("display", family))
        )
    failed = [row for row in label_checks if not row["passed"]]
    if strict and failed:
        raise RuntimeError(f"Label del mapping non corrispondenti: {failed}")
    payload["label_validation"] = label_checks
    return mapping, payload


def discover_checkpoint_paths(model_root: Path, protocol: str,
                              subject: Optional[str], seeds: list[int]
                              ) -> tuple[Path, list[Path]]:
    if protocol == "mixed-subject":
        unit_candidates = [
            model_root / "mixed_subject" / "mixed_subject_split",
            model_root / "mixed_subject_split",
        ]
    else:
        normalized = normalize_subject(subject)
        bases = [model_root / "loso", model_root]
        unit_candidates = []
        for base in bases:
            unit_candidates.extend(sorted(
                path for path in base.glob("fold_*_subject_*")
                if normalize_subject(path.name.split("_subject_", 1)[-1])
                == normalized
            ))
    unit_dir = next((path for path in unit_candidates if path.is_dir()), None)
    if unit_dir is None:
        raise FileNotFoundError(
            f"Unit directory non trovata sotto {model_root}; "
            f"protocol={protocol}, subject={subject}"
        )
    paths = [unit_dir / f"seed_{seed}" / "final_model_checkpoint.pt"
             for seed in seeds]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Checkpoint mancanti: {missing}")
    return unit_dir, paths


class SSVEPformerEnsemble:
    def __init__(self, module, checkpoints: list[dict[str, Any]],
                 paths: list[Path], device: torch.device,
                 current_npz_sha: str, current_metadata_sha: str,
                 strict: bool) -> None:
        self.module = module
        self.paths = paths
        first = checkpoints[0]
        self.class_names = [str(value) for value in first["class_names"]]
        self.channel_indices = np.asarray(first["channel_indices"], dtype=int)
        self.spectral_info = first["spectral_info"]
        self.crop_info = first.get("crop_info")
        self.legacy_full_epoch_assumption = self.crop_info is None
        self.scaler_mean = np.asarray(first["scaler_mean"], dtype=np.float32)
        self.scaler_std = np.asarray(first["scaler_std"], dtype=np.float32)
        self.architecture = first["architecture"]
        self.models = []
        self.device = device

        for checkpoint, path in zip(checkpoints, paths):
            if [str(value) for value in checkpoint["class_names"]] != self.class_names:
                raise RuntimeError(f"Class order discordante: {path}")
            if checkpoint["architecture"] != self.architecture:
                raise RuntimeError(f"Architettura discordante tra seed: {path}")
            for key in ["spectrum_mode", "n_fft", "fft_fmin_hz",
                        "fft_fmax_hz", "n_spectral_features",
                        "complex_concatenation_axis"]:
                if checkpoint["spectral_info"].get(key) != self.spectral_info.get(key):
                    raise RuntimeError(
                        f"Contratto spettrale {key} discordante: {path}"
                    )
            if not np.array_equal(
                np.asarray(checkpoint["channel_indices"], dtype=int),
                self.channel_indices,
            ):
                raise RuntimeError(f"Canali discordanti: {path}")
            if not np.array_equal(
                np.asarray(checkpoint["scaler_mean"], dtype=np.float32),
                self.scaler_mean,
            ) or not np.array_equal(
                np.asarray(checkpoint["scaler_std"], dtype=np.float32),
                self.scaler_std,
            ):
                raise RuntimeError(f"Scaler discordante tra seed: {path}")
            for key, current in [
                ("dataset_npz_sha256", current_npz_sha),
                ("metadata_sha256", current_metadata_sha),
            ]:
                recorded = checkpoint.get(key)
                if strict and recorded is not None and recorded != current:
                    raise RuntimeError(
                        f"Hash {key} discordante nel checkpoint {path}."
                    )
            architecture = module.ArchitectureConfig(**checkpoint["architecture"])
            model = module.SSVEPformerPaperLike(
                input_channels=len(self.channel_indices),
                n_spectral_features=int(self.scaler_mean.shape[-1]),
                n_classes=len(self.class_names),
                config=architecture,
            ).to(device)
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.eval()
            self.models.append(model)

    def spectral_map(self, raw_trial: np.ndarray, sfreq: float
                     ) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        selected = raw_trial[self.channel_indices]
        if self.crop_info is None:
            cropped = selected
        else:
            start = int(self.crop_info["start_sample"])
            stop = int(self.crop_info["stop_sample_exclusive"])
            cropped = selected[:, start:stop]
        info = self.spectral_info
        spectral, observed_info = self.module.compute_spectral_representation(
            cropped[None], sfreq=sfreq,
            fmin=float(info["fft_fmin_hz"]),
            fmax=float(info["fft_fmax_hz"]),
            spectrum_mode=str(info["spectrum_mode"]),
            fft_resolution=info.get("requested_fft_resolution_hz"),
            chunk_size=1,
        )
        if spectral.shape[1:] != self.scaler_mean.shape:
            raise RuntimeError(
                f"Shape spectral replay {spectral.shape[1:]} != scaler "
                f"{self.scaler_mean.shape}"
            )
        standardized = (
            (spectral - self.scaler_mean[None]) / self.scaler_std[None]
        ).astype(np.float32)
        return standardized, observed_info, cropped

    @torch.no_grad()
    def predict(self, raw_trial: np.ndarray, sfreq: float
                ) -> tuple[np.ndarray, np.ndarray, dict[str, Any], np.ndarray]:
        features, observed_info, cropped = self.spectral_map(raw_trial, sfreq)
        tensor = torch.from_numpy(features).to(self.device)
        seed_probabilities = []
        for model in self.models:
            logits = model(tensor)
            seed_probabilities.append(
                torch.softmax(logits, dim=1).cpu().numpy()[0]
            )
        matrix = np.asarray(seed_probabilities, dtype=np.float64)
        ensemble = matrix.mean(axis=0)
        ensemble /= ensemble.sum()
        return ensemble, matrix, observed_info, cropped


def read_outer_test_indices(unit_dir: Path, metadata: pd.DataFrame,
                            protocol: str, subject: Optional[str],
                            strict: bool) -> np.ndarray:
    registries = sorted(unit_dir.glob("seed_*/split_registry.csv"))
    if not registries:
        raise FileNotFoundError(f"split_registry.csv mancante sotto {unit_dir}")
    frames = [pd.read_csv(path) for path in registries]
    reference = frames[0][["trial_index", "role"]].copy()
    for path, frame in zip(registries[1:], frames[1:]):
        if not reference.equals(frame[["trial_index", "role"]]):
            raise RuntimeError(f"Split differente tra seed: {path}")
    indices = reference.loc[
        reference["role"].astype(str).eq("outer_test"), "trial_index"
    ].to_numpy(int)
    if not len(indices):
        raise RuntimeError("Outer test vuoto.")
    if protocol == "loso":
        observed = set(
            metadata.iloc[indices]["subject"].map(normalize_subject)
        )
        expected = {normalize_subject(subject)}
        if strict and observed != expected:
            raise RuntimeError(
                f"LOSO outer-test subjects {observed} != {expected}"
            )
    return indices


def scripted_class_sequence(n_classes: int) -> list[int]:
    if n_classes != 12:
        return list(range(n_classes))
    # Scenario deterministico costruito soltanto sui target veri, mai sulle
    # predizioni: accelerazione, curve, nuova accelerazione e frenata.
    return [6, 7, 8, 8, 0, 1, 2, 6, 3, 4, 5, 7, 8, 9, 10, 11]


def choose_replay_indices(indices: np.ndarray, y: np.ndarray, mode: str,
                          max_trials: int, seed: int,
                          n_classes: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices, dtype=int).copy()
    if mode == "dataset-order":
        return indices[:max_trials]
    if mode == "shuffle":
        rng.shuffle(indices)
        return indices[:max_trials]
    pools: dict[int, list[int]] = {}
    for class_id in range(n_classes):
        values = indices[y[indices] == class_id].copy()
        rng.shuffle(values)
        pools[class_id] = values.tolist()
    sequence, pattern = [], scripted_class_sequence(n_classes)
    while len(sequence) < max_trials:
        progressed = False
        for class_id in pattern:
            if pools[class_id]:
                sequence.append(pools[class_id].pop())
                progressed = True
                if len(sequence) == max_trials:
                    break
        if not progressed:
            break
    return np.asarray(sequence, dtype=int)


def configure_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA richiesta ma non disponibile.")
    return torch.device(requested)


def family_confusion(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.crosstab(
        pd.Categorical(frame["true_family"], categories=FAMILY_ORDER),
        pd.Categorical(frame["predicted_family"], categories=FAMILY_ORDER),
        rownames=["true_family"], colnames=["predicted_family"],
        dropna=False,
    )


def plot_outputs(trial_log: pd.DataFrame, trajectory: pd.DataFrame,
                 output_dir: Path) -> None:
    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(7.5, 8.5))
    axis.plot(trajectory.x_m, trajectory.y_m, linewidth=1.5)
    axis.scatter(trajectory.x_m.iloc[0], trajectory.y_m.iloc[0],
                 marker="o", s=70, label="Start")
    axis.scatter(trajectory.x_m.iloc[-1], trajectory.y_m.iloc[-1],
                 marker="X", s=80, label="End")
    axis.axvline(-45, color="black"); axis.axvline(45, color="black")
    axis.axhline(-58, color="black"); axis.axhline(58, color="black")
    axis.set(title="Offline command-replay vehicle trajectory",
             xlabel="x [illustrative m]", ylabel="y [illustrative m]",
             xlim=(-52, 52), ylim=(-65, 65), aspect="equal")
    axis.grid(alpha=.2); axis.legend(frameon=False); figure.tight_layout()
    figure.savefig(figures / "vehicle_trajectory.png", dpi=300)
    figure.savefig(figures / "vehicle_trajectory.pdf")
    plt.close(figure)

    confusion = family_confusion(trial_log)
    confusion.to_csv(output_dir / "command_family_confusion_matrix.csv")
    figure, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(confusion.to_numpy(), cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=.046, pad=.04)
    axis.set_xticks(range(len(FAMILY_ORDER)), FAMILY_ORDER, rotation=30,
                    ha="right")
    axis.set_yticks(range(len(FAMILY_ORDER)), FAMILY_ORDER)
    axis.set(xlabel="Predicted family", ylabel="True family",
             title="Vehicle-command family confusion")
    values = confusion.to_numpy()
    threshold = values.max() / 2 if values.size else 0
    for row in range(values.shape[0]):
        for column in range(values.shape[1]):
            axis.text(column, row, str(values[row, column]), ha="center",
                      va="center",
                      color="white" if values[row, column] > threshold
                      else "black")
    figure.tight_layout()
    figure.savefig(figures / "command_family_confusion.png", dpi=300)
    figure.savefig(figures / "command_family_confusion.pdf")
    plt.close(figure)


def init_pygame():
    try:
        import pygame
        return pygame
    except Exception as error:
        raise RuntimeError(
            "pygame richiesto per la GUI; usare --headless oppure installarlo."
        ) from error


def world_to_screen(x_m: float, y_m: float,
                    rect: tuple[int, int, int, int]) -> tuple[int, int]:
    x0, y0, width, height = rect
    x = x0 + (x_m + 50.0) / 100.0 * width
    y = y0 + (y_m + 63.0) / 126.0 * height
    return int(x), int(y)


def draw_car(surface, pygame, state: VehicleState,
             rect: tuple[int, int, int, int]) -> None:
    center = world_to_screen(state.x_m, state.y_m, rect)
    angle = state.heading_rad
    forward = np.array([math.cos(angle), math.sin(angle)])
    side = np.array([-math.sin(angle), math.cos(angle)])
    points = []
    for longitudinal, lateral in [(18, 0), (-13, -10), (-8, 0), (-13, 10)]:
        vector = forward * longitudinal + side * lateral
        points.append((int(center[0] + vector[0]),
                       int(center[1] + vector[1])))
    pygame.draw.polygon(surface, (245, 92, 82), points)
    pygame.draw.polygon(surface, (255, 210, 200), points, 2)


def draw_dashboard(pygame, screen, vehicle: VehicleDynamics,
                   trial_log: list[dict[str, Any]], current: dict[str, Any],
                   class_mapping: dict[int, VehicleAction],
                   size: tuple[int, int]) -> None:
    width, height = size
    screen.fill((11, 17, 27))
    font_title = pygame.font.SysFont("Arial", 27, bold=True)
    font = pygame.font.SysFont("Arial", 18)
    small = pygame.font.SysFont("Arial", 15)
    screen.blit(font_title.render(
        "Offline SSVEPformer Car Command Replay", True, (240, 245, 250)
    ), (20, 14))
    road = (20, 58, int(width * .63), height - 80)
    pygame.draw.rect(screen, (42, 48, 56), road, border_radius=12)
    pygame.draw.rect(screen, (180, 185, 190), road, 3, border_radius=12)
    for fraction in np.linspace(.1, .9, 9):
        yy = road[1] + int(fraction * road[3])
        pygame.draw.line(screen, (86, 92, 100),
                         (road[0] + 8, yy),
                         (road[0] + road[2] - 8, yy), 1)
    if len(vehicle.trajectory) > 1:
        trail = [world_to_screen(row["x_m"], row["y_m"], road)
                 for row in vehicle.trajectory[-1500:]]
        pygame.draw.lines(screen, (80, 190, 245), False, trail, 2)
    draw_car(screen, pygame, vehicle.state, road)

    panel_x = road[0] + road[2] + 22
    y = 62
    state = vehicle.state
    lines = [
        f"Trial: {current.get('trial_index', '-')}",
        f"True: {current.get('true_display', '-')}",
        f"Predicted: {current.get('predicted_display', '-')}",
        f"Sent: {current.get('sent_display', '-')}",
        f"Confidence: {current.get('confidence', 0):.3f}",
        f"Speed: {state.speed_mps * 3.6:.1f} km/h",
        f"Distance: {state.distance_m:.1f} illustrative m",
        f"Collisions: {state.collisions}",
    ]
    for index, line in enumerate(lines):
        color = (255, 220, 110) if index in {2, 3} else (220, 228, 238)
        screen.blit(font.render(line, True, color), (panel_x, y))
        y += 27
    y += 12
    probabilities = current.get("probabilities")
    if probabilities is not None:
        max_probability = float(np.max(probabilities))
        for class_id, probability in enumerate(probabilities):
            action = class_mapping[class_id]
            label = f"{class_id:02d} {action.display}"
            screen.blit(small.render(label, True, (195, 205, 218)),
                        (panel_x, y))
            bar_x, bar_width = panel_x + 115, max(100, width - panel_x - 145)
            pygame.draw.rect(screen, (42, 52, 68),
                             (bar_x, y, bar_width, 15), border_radius=4)
            color = (255, 180, 80) if abs(probability - max_probability) < 1e-10 else (75, 155, 225)
            pygame.draw.rect(screen, color,
                             (bar_x, y, int(bar_width * probability), 15),
                             border_radius=4)
            y += 21
    y += 6
    screen.blit(font.render("Recent commands", True, (235, 240, 245)),
                (panel_x, y)); y += 25
    for row in trial_log[-8:][::-1]:
        text = (
            f"#{row['replay_step']:03d} {row['sent_family'][:9]:9s} "
            f"p={row['confidence']:.2f} "
            f"{'OK' if row['exact_target_correct'] else 'ERR'}"
        )
        screen.blit(small.render(text, True, (180, 195, 210)),
                    (panel_x, y)); y += 19


def build_summary(frame: pd.DataFrame, vehicle: VehicleDynamics,
                  args: argparse.Namespace) -> dict[str, Any]:
    accepted = frame[~frame["rejected"].astype(bool)]
    same_family = frame["true_family"].eq(frame["predicted_family"])
    intensity_error = np.abs(
        frame.loc[same_family, "true_intensity"]
        - frame.loc[same_family, "predicted_intensity"]
    )
    return {
        "n_replayed_trials": int(len(frame)),
        "exact_12_target_accuracy": float(frame.exact_target_correct.mean()),
        "raw_four_family_accuracy": float(frame.raw_family_correct.mean()),
        "coverage": float((~frame.rejected.astype(bool)).mean()),
        "rejection_rate": float(frame.rejected.mean()),
        "accepted_four_family_accuracy": (
            float(accepted.accepted_family_correct.mean())
            if len(accepted) else None
        ),
        "intensity_mae_when_family_correct": (
            float(intensity_error.mean()) if len(intensity_error) else None
        ),
        "mean_confidence": float(frame.confidence.mean()),
        "distance_illustrative_m": vehicle.state.distance_m,
        "final_speed_mps": vehicle.state.speed_mps,
        "collisions": vehicle.state.collisions,
        "protocol": args.protocol,
        "subject": args.subject,
        "seeds": args.seeds,
        "replay_mode": args.replay_mode,
        "threshold": args.threshold,
        "threshold_source": args.threshold_source,
        "offline_replay": True,
        "real_time_acquisition": False,
        "closed_loop_control": False,
        "clinical_or_safety_validation": False,
        "no_command_is_idle_detection": False,
    }


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    output_dir = args.output_dir.resolve()
    prepare_output(output_dir, args.overwrite)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = configure_device(args.device)
    module = load_model_module(args.model_script.resolve())

    print("=" * 92, flush=True)
    print("SSVEPFORMER OFFLINE CAR REPLAY SIMULATOR", flush=True)
    print("=" * 92, flush=True)
    print(f"Protocol: {args.protocol} | subject={args.subject} | seeds={args.seeds}")
    print(f"Model root: {args.model_root.resolve()}\nDevice: {device}")

    data = module.load_dataset(args.data_path.resolve(), args.metadata.resolve())
    data, dataset_checks = module.validate_dataset(
        data, "nakanishi2015", args.data_path.resolve(),
        args.metadata.resolve(), args.inventory_manifest.resolve(), False,
    )
    dataset_checks.to_csv(output_dir / "dataset_validation_checks.csv", index=False)
    critical = dataset_checks[
        dataset_checks.severity.eq("critical")
        & ~dataset_checks.passed.astype(bool)
    ]
    if len(critical):
        raise RuntimeError(
            f"Controlli dataset falliti:\n{critical.to_string(index=False)}"
        )

    unit_dir, checkpoint_paths = discover_checkpoint_paths(
        args.model_root.resolve(), args.protocol, args.subject, args.seeds
    )
    checkpoints = [safe_torch_load(path) for path in checkpoint_paths]
    ensemble = SSVEPformerEnsemble(
        module, checkpoints, checkpoint_paths, device,
        data["npz_sha256"], data["metadata_sha256"], args.strict,
    )
    class_mapping, mapping_payload = load_mapping(
        args.mapping.resolve(), ensemble.class_names, args.strict
    )
    save_json(mapping_payload, output_dir / "effective_command_mapping.json")
    outer_test = read_outer_test_indices(
        unit_dir, data["metadata"], args.protocol, args.subject, args.strict
    )
    replay_indices = choose_replay_indices(
        outer_test, data["y"], args.replay_mode, args.max_trials,
        args.seed, len(ensemble.class_names),
    )
    if not len(replay_indices):
        raise RuntimeError("Nessun trial selezionato per il replay.")
    pd.DataFrame({"replay_order": np.arange(len(replay_indices)),
                  "trial_index": replay_indices,
                  "true_label_id": data["y"][replay_indices]}).to_csv(
                      output_dir / "replay_registry.csv", index=False)

    # Il primo trial costituisce anche il preflight di compatibilità tra
    # dataset, preprocessing, scaler, architettura e checkpoint.
    first_index = int(replay_indices[0])
    first_probabilities, first_seed_probabilities, first_spectral_info, _ = ensemble.predict(
        data["X"][first_index], data["sfreq"]
    )
    preflight = {
        "status": "passed",
        "trial_index": first_index,
        "probability_shape": list(first_probabilities.shape),
        "seed_probability_shape": list(first_seed_probabilities.shape),
        "finite_probabilities": bool(np.isfinite(first_probabilities).all()),
        "probability_sum": float(first_probabilities.sum()),
        "n_models": len(ensemble.models),
        "n_classes": len(ensemble.class_names),
        "legacy_full_epoch_assumption": ensemble.legacy_full_epoch_assumption,
        "spectral_info": first_spectral_info,
    }
    if args.strict and not (
        preflight["finite_probabilities"]
        and first_probabilities.shape == (len(ensemble.class_names),)
        and abs(preflight["probability_sum"] - 1.0) < 1e-6
    ):
        raise RuntimeError(f"Preflight fallito: {preflight}")
    save_json(preflight, output_dir / "car_simulator_preflight.json")
    print(f"Preflight passed: probability shape={first_probabilities.shape}, "
          f"sum={first_probabilities.sum():.6f}", flush=True)
    if args.preflight_only:
        return

    vehicle = VehicleDynamics()
    trial_rows: list[dict[str, Any]] = []
    current: dict[str, Any] = {}

    def process_trial(trial_index: int) -> None:
        nonlocal current
        probabilities, seed_probabilities, _, cropped = ensemble.predict(
            data["X"][trial_index], data["sfreq"]
        )
        true_id = int(data["y"][trial_index])
        predicted_id = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_id])
        true_action = class_mapping[true_id]
        predicted_action = class_mapping[predicted_id]
        rejected = bool(
            args.threshold is not None and confidence < args.threshold
        )
        sent_action = (
            VehicleAction(None, "NO_COMMAND", 0.0, "NO COMMAND")
            if rejected else predicted_action
        )
        vehicle.set_action(sent_action, args.command_hold_seconds)
        row = {
            "replay_step": len(trial_rows),
            "trial_index": trial_index,
            "subject": str(data["metadata"].iloc[trial_index]["subject"]),
            "true_label_id": true_id,
            "predicted_label_id": predicted_id,
            "true_label": ensemble.class_names[true_id],
            "predicted_label": ensemble.class_names[predicted_id],
            "true_family": true_action.family,
            "predicted_family": predicted_action.family,
            "sent_family": sent_action.family,
            "true_intensity": true_action.intensity,
            "predicted_intensity": predicted_action.intensity,
            "sent_intensity": sent_action.intensity,
            "confidence": confidence,
            "exact_target_correct": int(true_id == predicted_id),
            "raw_family_correct": int(true_action.family == predicted_action.family),
            "accepted_family_correct": int(
                not rejected and true_action.family == predicted_action.family
            ),
            "rejected": int(rejected),
            "vehicle_x_before_m": vehicle.state.x_m,
            "vehicle_y_before_m": vehicle.state.y_m,
            "vehicle_speed_before_mps": vehicle.state.speed_mps,
        }
        for class_id, probability in enumerate(probabilities):
            row[f"prob_{class_id}"] = float(probability)
        for seed_index, seed in enumerate(args.seeds):
            row[f"seed_{seed}_confidence"] = float(
                seed_probabilities[seed_index].max()
            )
        trial_rows.append(row)
        current = {
            "trial_index": trial_index,
            "probabilities": probabilities,
            "raw_trial": cropped,
            "true_display": true_action.display,
            "predicted_display": predicted_action.display,
            "sent_display": sent_action.display,
            "confidence": confidence,
        }
        print(
            f"step={len(trial_rows):03d}/{len(replay_indices):03d} "
            f"trial={trial_index} true={true_action.display:<9s} "
            f"pred={predicted_action.display:<9s} sent={sent_action.display:<10s} "
            f"confidence={confidence:.3f}", flush=True,
        )

    dt = 1.0 / args.physics_hz
    if args.headless:
        for trial_index in replay_indices:
            process_trial(int(trial_index))
            for _ in range(max(1, round(args.seconds_per_trial * args.physics_hz))):
                vehicle.update(dt)
    else:
        pygame = init_pygame(); pygame.init()
        pygame.display.set_caption("Offline SSVEPformer Car Replay")
        screen = pygame.display.set_mode((args.width, args.height))
        clock = pygame.time.Clock()
        paused = bool(args.start_paused)
        # Il primo trial viene inferito anche quando la GUI parte in pausa,
        # così lo schermo è informativo e l'output non può restare vuoto.
        process_trial(int(replay_indices[0]))
        replay_pointer = 1
        seconds_since_trial = 0.0
        running = True
        while running:
            frame_dt = min(clock.tick(args.physics_hz) / 1000.0, 0.10)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in {pygame.K_ESCAPE, pygame.K_q}:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_n and replay_pointer < len(replay_indices):
                        process_trial(int(replay_indices[replay_pointer]))
                        replay_pointer += 1; seconds_since_trial = 0.0
                    elif event.key == pygame.K_s:
                        pygame.image.save(
                            screen, str(output_dir / f"car_frame_{int(time.time())}.png")
                        )
            if not paused:
                vehicle.update(frame_dt)
                seconds_since_trial += frame_dt
                if (seconds_since_trial >= args.seconds_per_trial
                        and replay_pointer < len(replay_indices)):
                    process_trial(int(replay_indices[replay_pointer]))
                    replay_pointer += 1; seconds_since_trial = 0.0
            draw_dashboard(
                pygame, screen, vehicle, trial_rows, current,
                class_mapping, (args.width, args.height)
            )
            pygame.display.flip()
            if replay_pointer >= len(replay_indices) and not paused:
                # Lascia un secondo di coast prima di terminare automaticamente.
                if seconds_since_trial >= 1.0:
                    running = False
        pygame.image.save(screen, str(output_dir / "final_car_dashboard.png"))
        pygame.quit()

    trial_frame = pd.DataFrame(trial_rows)
    if not vehicle.trajectory:
        state = vehicle.state
        vehicle.trajectory.append({
            "simulation_time_seconds": state.elapsed_seconds,
            "x_m": state.x_m, "y_m": state.y_m,
            "heading_rad": state.heading_rad, "speed_mps": state.speed_mps,
            "steering": state.steering, "throttle": state.throttle,
            "brake": state.brake, "active_family": "NO_COMMAND",
            "active_intensity": 0.0, "collisions": state.collisions,
        })
    trajectory_frame = pd.DataFrame(vehicle.trajectory)
    trial_frame.to_csv(output_dir / "car_replay_trial_log.csv", index=False)
    trajectory_frame.to_csv(output_dir / "car_replay_trajectory.csv", index=False)
    plot_outputs(trial_frame, trajectory_frame, output_dir)
    summary = build_summary(trial_frame, vehicle, args)
    save_json(summary, output_dir / "car_replay_summary.json")
    save_json({
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": Path(__file__).name,
        "command": sys.argv,
        "dataset": str(args.data_path.resolve()),
        "dataset_sha256": data["npz_sha256"],
        "metadata": str(args.metadata.resolve()),
        "metadata_sha256": data["metadata_sha256"],
        "inventory_manifest": str(args.inventory_manifest.resolve()),
        "model_script": str(args.model_script.resolve()),
        "model_script_sha256": sha256_file(args.model_script.resolve()),
        "model_root": str(args.model_root.resolve()),
        "unit_dir": str(unit_dir),
        "checkpoint_paths": checkpoint_paths,
        "checkpoint_sha256": [sha256_file(path) for path in checkpoint_paths],
        "mapping": str(args.mapping.resolve()),
        "mapping_sha256": sha256_file(args.mapping.resolve()),
        "protocol": args.protocol,
        "subject": args.subject,
        "seeds": args.seeds,
        "outer_test_trials_available": len(outer_test),
        "replayed_trials": len(replay_indices),
        "replay_mode": args.replay_mode,
        "preprocessing": {
            "channel_indices": ensemble.channel_indices,
            "crop_info": ensemble.crop_info,
            "spectral_info": ensemble.spectral_info,
            "scaler_source": "outer-train checkpoint",
            "legacy_full_epoch_assumption": ensemble.legacy_full_epoch_assumption,
        },
        "threshold": args.threshold,
        "threshold_source": args.threshold_source,
        "runtime_seconds": time.perf_counter() - started,
        "interpretation": {
            "offline_replay_only": True,
            "scripted_mode_selects_trials_by_true_target_not_prediction": (
                args.replay_mode == "scripted-car"
            ),
            "command_mapping_is_illustrative": True,
            "game_metrics_are_clinical_or_safety_metrics": False,
            "no_command_is_idle_detection": False,
        },
    }, output_dir / "car_replay_manifest.json")
    print("=" * 92)
    print("CAR REPLAY COMPLETATO")
    print("=" * 92)
    print(json.dumps(json_safe(summary), indent=2, ensure_ascii=False))
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
