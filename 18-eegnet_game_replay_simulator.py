"""
18-eegnet_game_replay_simulator.py

Mode B game-like offline EEG command replay simulator.

This script does REAL offline inference trial-by-trial:
    processed EEG test trial -> trained EEGNet -> class probabilities -> command -> game state

Important scientific scope:
- This is NOT real-time EEG acquisition.
- This is NOT online device control.
- It replays held-out EEG trials already recorded in BCI Competition IV 2a and visualizes how
  a trained EEGNet model would translate each trial into a high-level assistive command.

Default inputs:
    processed/bciciv2a_preprocessed.npz
    results/eegnet_baseline/eegnet_model.pt

Run examples:
    python 18-eegnet_game_replay_simulator.py
    python 18-eegnet_game_replay_simulator.py --threshold 0.70 --delay 0.75 --max_trials 200
    python 18-eegnet_game_replay_simulator.py --device cuda --threshold 0.70

Controls:
    SPACE  pause/resume
    N      process one next trial while paused
    ESC    quit
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# These environment variables reduce common OpenMP issues on Windows scientific stacks.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "PyTorch is required. Activate the eeg-mi environment and install the CUDA/CPU build of torch."
    ) from exc

try:
    import pygame
except Exception as exc:  # pragma: no cover
    raise ImportError(
        "pygame is required for the graphical simulator. Install it with:\n"
        "    python -m pip install pygame\n"
        "then rerun this script."
    ) from exc


DEFAULT_CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
DEFAULT_COMMAND_NAMES = ["LEFT", "RIGHT", "STOP", "CONFIRM"]
COMMAND_TO_LABEL = {
    "LEFT": "left_hand",
    "RIGHT": "right_hand",
    "STOP": "feet",
    "CONFIRM": "tongue",
    "NO_COMMAND": "rejected",
}


# -----------------------------------------------------------------------------
# Model definition: must match 13-eegnet_baseline.py
# -----------------------------------------------------------------------------
class Conv2dWithConstraint(nn.Conv2d):
    def __init__(self, *args: Any, max_norm: float = 1.0, **kwargs: Any) -> None:
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class EEGNet(nn.Module):
    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        F1: int = 8,
        D: int = 2,
        F2: int = 16,
        kernel_length: int = 64,
        dropout_rate: float = 0.5,
        pool1: int = 4,
        pool2: int = 8,
        max_norm: float = 1.0,
    ) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, kernel_length), padding=(0, kernel_length // 2), bias=False),
            nn.BatchNorm2d(F1),
            Conv2dWithConstraint(F1, F1 * D, kernel_size=(n_channels, 1), groups=F1, bias=False, max_norm=max_norm),
            nn.BatchNorm2d(F1 * D),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool1)),
            nn.Dropout(dropout_rate),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, kernel_size=(1, 16), padding=(0, 8), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, pool2)),
            nn.Dropout(dropout_rate),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            out = self.block2(self.block1(dummy))
            self.flatten_dim = int(out.reshape(1, -1).shape[1])
        self.classifier = nn.Linear(self.flatten_dim, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = x.reshape(x.size(0), -1)
        return self.classifier(x)


# -----------------------------------------------------------------------------
# Data/model utilities
# -----------------------------------------------------------------------------
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def decode_strings(values: np.ndarray) -> List[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.ravel(values)]


def load_npz(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing data file: {path}\n"
            "Run Step 4 first or copy the processed/ folder into the project root."
        )
    data = np.load(path, allow_pickle=True)
    for key in ["X_test", "y_test"]:
        if key not in data.files:
            raise KeyError(f"Missing key in {path}: {key}")
    out: Dict[str, Any] = {
        "X_test": np.asarray(data["X_test"], dtype=np.float32),
        "y_test": np.asarray(data["y_test"], dtype=np.int64).ravel(),
        "class_names": DEFAULT_CLASS_NAMES.copy(),
        "command_names": DEFAULT_COMMAND_NAMES.copy(),
    }
    if "class_names" in data.files:
        out["class_names"] = decode_strings(data["class_names"])
    if "command_names" in data.files:
        out["command_names"] = decode_strings(data["command_names"])
    return out


def torch_load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing EEGNet model file: {path}\n"
            "Run Step 13 first:\n"
            "    python 13-eegnet_baseline.py\n"
        )
    try:
        return torch.load(path, map_location=device, weights_only=False)  # PyTorch >= 2.6 compatible
    except TypeError:
        return torch.load(path, map_location=device)


def get_arg(saved_args: Dict[str, Any], name: str, default: Any) -> Any:
    value = saved_args.get(name, default)
    # Some checkpoints may contain pathlib.Path values; here we only read numeric architecture args.
    return value


def build_model_from_checkpoint(checkpoint: Dict[str, Any], data: Dict[str, Any], device: torch.device) -> Tuple[EEGNet, List[str]]:
    X_test = data["X_test"]
    n_channels = int(checkpoint.get("n_channels", X_test.shape[1]))
    n_samples = int(checkpoint.get("n_samples", X_test.shape[2]))
    n_classes = int(checkpoint.get("n_classes", len(np.unique(data["y_test"]))))
    saved_args = checkpoint.get("args", {}) or {}

    command_names = checkpoint.get("command_names", data.get("command_names", DEFAULT_COMMAND_NAMES))
    command_names = [str(x) for x in command_names]

    model = EEGNet(
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes,
        F1=int(get_arg(saved_args, "F1", 8)),
        D=int(get_arg(saved_args, "D", 2)),
        F2=int(get_arg(saved_args, "F2", 16)),
        kernel_length=int(get_arg(saved_args, "kernel_length", 64)),
        dropout_rate=float(get_arg(saved_args, "dropout_rate", 0.5)),
        pool1=int(get_arg(saved_args, "pool1", 4)),
        pool2=int(get_arg(saved_args, "pool2", 8)),
        max_norm=float(get_arg(saved_args, "max_norm", 1.0)),
    )
    state_dict = checkpoint.get("model_state_dict")
    if state_dict is None:
        raise KeyError("Checkpoint does not contain 'model_state_dict'. Use results/eegnet_baseline/eegnet_model.pt.")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, command_names


def resolve_device(arg: str) -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if arg == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(arg)


def infer_one_trial(model: nn.Module, trial: np.ndarray, device: torch.device) -> Tuple[int, float, np.ndarray]:
    # trial [channels, samples] -> tensor [1, 1, channels, samples]
    x = torch.from_numpy(trial.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        prob = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
    pred = int(np.argmax(prob))
    conf = float(np.max(prob))
    return pred, conf, prob


# -----------------------------------------------------------------------------
# Game state
# -----------------------------------------------------------------------------
@dataclass
class GameMetrics:
    trials_seen: int = 0
    accepted: int = 0
    rejected: int = 0
    correct_accepted: int = 0
    wrong_accepted: int = 0
    directional_reversal: int = 0
    missed_stop: int = 0
    false_confirm: int = 0
    missed_confirm: int = 0
    successful_confirm: int = 0
    score: int = 0

    @property
    def coverage(self) -> float:
        return self.accepted / self.trials_seen if self.trials_seen else 0.0

    @property
    def accepted_accuracy(self) -> float:
        return self.correct_accepted / self.accepted if self.accepted else 0.0

    @property
    def rejection_rate(self) -> float:
        return self.rejected / self.trials_seen if self.trials_seen else 0.0


@dataclass
class TrialResult:
    replay_step: int
    test_index: int
    true_class: int
    true_command: str
    predicted_class: int
    predicted_command_raw: str
    executed_command: str
    confidence: float
    accepted: bool
    correct_if_accepted: bool
    prob_LEFT: float
    prob_RIGHT: float
    prob_STOP: float
    prob_CONFIRM: float
    intended_cursor_before: int
    executed_cursor_before: int
    intended_cursor_after: int
    executed_cursor_after: int
    target_position: int
    game_event: str
    score_after: int


class CommandGame:
    def __init__(self, n_positions: int, seed: int) -> None:
        self.n_positions = n_positions
        self.rng = random.Random(seed)
        self.center = n_positions // 2
        self.intended_cursor = self.center
        self.executed_cursor = self.center
        self.target_position = self._new_target(exclude=None)
        self.metrics = GameMetrics()

    def _new_target(self, exclude: Optional[int]) -> int:
        choices = list(range(self.n_positions))
        if exclude is not None and len(choices) > 1:
            choices = [c for c in choices if c != exclude]
        return self.rng.choice(choices)

    def apply_move(self, cursor: int, command: str) -> int:
        if command == "LEFT":
            return max(0, cursor - 1)
        if command == "RIGHT":
            return min(self.n_positions - 1, cursor + 1)
        return cursor

    def step(
        self,
        replay_step: int,
        test_index: int,
        true_class: int,
        pred_class: int,
        confidence: float,
        proba: np.ndarray,
        command_names: List[str],
        threshold: Optional[float],
    ) -> TrialResult:
        true_command = command_names[int(true_class)]
        predicted_raw = command_names[int(pred_class)]
        accepted = bool(threshold is None or confidence >= threshold)
        executed_command = predicted_raw if accepted else "NO_COMMAND"

        intended_before = self.intended_cursor
        executed_before = self.executed_cursor
        game_event = ""

        self.metrics.trials_seen += 1
        if accepted:
            self.metrics.accepted += 1
            if pred_class == true_class:
                self.metrics.correct_accepted += 1
                self.metrics.score += 1
            else:
                self.metrics.wrong_accepted += 1
                self.metrics.score -= 1
        else:
            self.metrics.rejected += 1

        if accepted and {true_command, predicted_raw} == {"LEFT", "RIGHT"} and true_command != predicted_raw:
            self.metrics.directional_reversal += 1
        if accepted and true_command == "STOP" and predicted_raw != "STOP":
            self.metrics.missed_stop += 1
        if accepted and predicted_raw == "CONFIRM" and true_command != "CONFIRM":
            self.metrics.false_confirm += 1
            self.metrics.score -= 5
            game_event = "FALSE CONFIRM"
        if true_command == "CONFIRM" and executed_command != "CONFIRM":
            self.metrics.missed_confirm += 1

        # Intended cursor follows the true intention, while executed cursor follows the model output.
        self.intended_cursor = self.apply_move(self.intended_cursor, true_command)
        if executed_command != "NO_COMMAND":
            self.executed_cursor = self.apply_move(self.executed_cursor, executed_command)

        # CONFIRM is interpreted as selecting the target from the executed cursor.
        # A successful confirm advances the target, like a simple assistive selection game.
        if executed_command == "CONFIRM":
            if self.executed_cursor == self.target_position:
                self.metrics.successful_confirm += 1
                self.metrics.score += 10
                game_event = "TARGET CONFIRMED"
                self.target_position = self._new_target(exclude=self.target_position)
            elif game_event == "":
                self.metrics.false_confirm += 1
                self.metrics.score -= 5
                game_event = "CONFIRM OFF TARGET"
        elif executed_command == "NO_COMMAND":
            game_event = "NO_COMMAND"
        elif true_command == executed_command:
            game_event = "CORRECT COMMAND"
        elif game_event == "":
            game_event = "WRONG COMMAND"

        # Pad proba defensively.
        prob4 = np.zeros(4, dtype=float)
        prob4[: min(4, len(proba))] = proba[: min(4, len(proba))]

        return TrialResult(
            replay_step=int(replay_step),
            test_index=int(test_index),
            true_class=int(true_class),
            true_command=true_command,
            predicted_class=int(pred_class),
            predicted_command_raw=predicted_raw,
            executed_command=executed_command,
            confidence=float(confidence),
            accepted=accepted,
            correct_if_accepted=bool(accepted and pred_class == true_class),
            prob_LEFT=float(prob4[0]),
            prob_RIGHT=float(prob4[1]),
            prob_STOP=float(prob4[2]),
            prob_CONFIRM=float(prob4[3]),
            intended_cursor_before=int(intended_before),
            executed_cursor_before=int(executed_before),
            intended_cursor_after=int(self.intended_cursor),
            executed_cursor_after=int(self.executed_cursor),
            target_position=int(self.target_position),
            game_event=game_event,
            score_after=int(self.metrics.score),
        )


# -----------------------------------------------------------------------------
# Drawing utilities
# -----------------------------------------------------------------------------
class Palette:
    BG = (15, 18, 26)
    PANEL = (28, 34, 48)
    PANEL_2 = (38, 45, 62)
    TEXT = (238, 241, 245)
    MUTED = (165, 173, 186)
    GRID = (88, 99, 123)
    TARGET = (255, 203, 107)
    INTENDED = (125, 211, 252)
    EXECUTED = (167, 139, 250)
    GOOD = (74, 222, 128)
    BAD = (248, 113, 113)
    WARN = (251, 191, 36)
    REJECT = (148, 163, 184)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)


def draw_text(screen: pygame.Surface, font: pygame.font.Font, text: str, pos: Tuple[int, int], color: Tuple[int, int, int] = Palette.TEXT) -> None:
    surface = font.render(text, True, color)
    screen.blit(surface, pos)


def draw_bar(
    screen: pygame.Surface,
    x: int,
    y: int,
    w: int,
    h: int,
    value: float,
    color: Tuple[int, int, int],
    border_color: Tuple[int, int, int] = Palette.GRID,
) -> None:
    value = max(0.0, min(1.0, float(value)))
    pygame.draw.rect(screen, border_color, (x, y, w, h), 1, border_radius=4)
    inner_w = int((w - 4) * value)
    if inner_w > 0:
        pygame.draw.rect(screen, color, (x + 2, y + 2, inner_w, h - 4), border_radius=4)


def draw_lane(
    screen: pygame.Surface,
    font: pygame.font.Font,
    game: CommandGame,
    x0: int,
    y: int,
    spacing: int,
) -> None:
    # lane
    start = (x0, y)
    end = (x0 + spacing * (game.n_positions - 1), y)
    pygame.draw.line(screen, Palette.GRID, start, end, 4)
    for i in range(game.n_positions):
        cx = x0 + i * spacing
        pygame.draw.circle(screen, Palette.PANEL_2, (cx, y), 18)
        pygame.draw.circle(screen, Palette.GRID, (cx, y), 18, 2)
        draw_text(screen, font, str(i), (cx - 5, y + 26), Palette.MUTED)

    # target marker
    tx = x0 + game.target_position * spacing
    points = [(tx, y - 72), (tx + 24, y - 48), (tx, y - 24), (tx - 24, y - 48)]
    pygame.draw.polygon(screen, Palette.TARGET, points)
    draw_text(screen, font, "TARGET", (tx - 34, y - 105), Palette.TARGET)

    # intended cursor ghost
    ix = x0 + game.intended_cursor * spacing
    pygame.draw.circle(screen, Palette.INTENDED, (ix, y + 70), 18)
    draw_text(screen, font, "TRUE", (ix - 22, y + 95), Palette.INTENDED)

    # executed cursor/player
    px = x0 + game.executed_cursor * spacing
    pygame.draw.circle(screen, Palette.EXECUTED, (px, y - 4), 24)
    pygame.draw.circle(screen, Palette.WHITE, (px, y - 4), 24, 2)
    draw_text(screen, font, "AI", (px - 9, y - 14), Palette.WHITE)
    draw_text(screen, font, "PLAYER", (px - 32, y - 44), Palette.EXECUTED)


def event_color(event: str) -> Tuple[int, int, int]:
    if "CORRECT" in event or "TARGET" in event:
        return Palette.GOOD
    if "NO_COMMAND" in event:
        return Palette.REJECT
    if "FALSE" in event or "WRONG" in event or "OFF TARGET" in event:
        return Palette.BAD
    return Palette.WARN


def render(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    game: CommandGame,
    last: Optional[TrialResult],
    command_names: List[str],
    threshold: Optional[float],
    total_trials: int,
    paused: bool,
    device: torch.device,
) -> None:
    screen.fill(Palette.BG)
    W, H = screen.get_size()

    # Header
    pygame.draw.rect(screen, Palette.PANEL, (0, 0, W, 84))
    draw_text(screen, fonts["title"], "Offline EEGNet Command Replay Simulator", (28, 18), Palette.TEXT)
    subtitle = "Mode B: held-out EEG trial → EEGNet inference → command → game state"
    draw_text(screen, fonts["small"], subtitle, (30, 55), Palette.MUTED)
    draw_text(screen, fonts["small"], f"Device: {device} | Threshold: {threshold if threshold is not None else 'none'} | SPACE pause | N step | ESC quit", (610, 55), Palette.MUTED)

    # Main lane card
    pygame.draw.rect(screen, Palette.PANEL, (28, 106, W - 56, 330), border_radius=14)
    draw_text(screen, fonts["section"], "Assistive command lane", (52, 126), Palette.TEXT)
    draw_text(screen, fonts["small"], "Purple = executed AI/player cursor; cyan = true/intended cursor; yellow = target to confirm.", (52, 154), Palette.MUTED)
    draw_lane(screen, fonts["tiny"], game, x0=125, y=290, spacing=80)

    # Left metrics panel
    pygame.draw.rect(screen, Palette.PANEL, (28, 456, 340, 220), border_radius=14)
    draw_text(screen, fonts["section"], "Replay metrics", (50, 476), Palette.TEXT)
    m = game.metrics
    metric_lines = [
        f"Trials seen: {m.trials_seen}/{total_trials}",
        f"Accepted: {m.accepted} | Rejected: {m.rejected}",
        f"Coverage: {m.coverage:.3f}",
        f"Accepted accuracy: {m.accepted_accuracy:.3f}",
        f"Wrong accepted: {m.wrong_accepted}",
        f"Directional reversals: {m.directional_reversal}",
        f"Missed STOP: {m.missed_stop}",
        f"False CONFIRM: {m.false_confirm}",
        f"Successful target confirms: {m.successful_confirm}",
        f"Score: {m.score}",
    ]
    yy = 510
    for line in metric_lines:
        color = Palette.TEXT
        if "Wrong" in line or "reversals" in line or "False" in line or "Missed" in line:
            color = Palette.BAD
        elif "Successful" in line or line.startswith("Score"):
            color = Palette.GOOD
        draw_text(screen, fonts["small"], line, (52, yy), color)
        yy += 18

    # Current trial panel
    pygame.draw.rect(screen, Palette.PANEL, (390, 456, W - 418, 220), border_radius=14)
    draw_text(screen, fonts["section"], "Current EEG trial inference", (412, 476), Palette.TEXT)

    if last is None:
        draw_text(screen, fonts["body"], "Waiting for first trial...", (412, 524), Palette.MUTED)
    else:
        event_col = event_color(last.game_event)
        draw_text(screen, fonts["big"], last.game_event, (412, 514), event_col)
        draw_text(screen, fonts["body"], f"Trial {last.replay_step} | Test index {last.test_index}", (412, 552), Palette.TEXT)
        draw_text(screen, fonts["body"], f"True command: {last.true_command}", (412, 580), Palette.INTENDED)
        draw_text(screen, fonts["body"], f"Raw prediction: {last.predicted_command_raw}", (412, 608), Palette.EXECUTED)
        draw_text(screen, fonts["body"], f"Executed command: {last.executed_command}", (412, 636), event_col)

        # Confidence bar
        conf_color = Palette.GOOD if last.accepted else Palette.REJECT
        draw_text(screen, fonts["body"], f"Confidence: {last.confidence:.3f}", (720, 552), Palette.TEXT)
        draw_bar(screen, 720, 580, 250, 22, last.confidence, conf_color)
        if threshold is not None:
            threshold_x = 720 + int(250 * max(0.0, min(1.0, threshold)))
            pygame.draw.line(screen, Palette.WARN, (threshold_x, 576), (threshold_x, 607), 2)
            draw_text(screen, fonts["tiny"], f"thr {threshold:.2f}", (threshold_x - 18, 610), Palette.WARN)

        # Probabilities
        probs = [last.prob_LEFT, last.prob_RIGHT, last.prob_STOP, last.prob_CONFIRM]
        y0 = 632
        for i, (cmd, prob) in enumerate(zip(command_names[:4], probs)):
            x = 720 + i * 82
            draw_text(screen, fonts["tiny"], cmd, (x, y0), Palette.MUTED)
            draw_bar(screen, x, y0 + 20, 65, 14, prob, Palette.EXECUTED)
            draw_text(screen, fonts["tiny"], f"{prob:.2f}", (x + 16, y0 + 38), Palette.TEXT)

    if paused:
        overlay = pygame.Surface((W, H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 80))
        screen.blit(overlay, (0, 0))
        draw_text(screen, fonts["big"], "PAUSED", (W // 2 - 62, H // 2 - 25), Palette.WARN)
        draw_text(screen, fonts["body"], "Press SPACE to resume or N for one trial", (W // 2 - 170, H // 2 + 14), Palette.TEXT)

    pygame.display.flip()


# -----------------------------------------------------------------------------
# Output writing
# -----------------------------------------------------------------------------
def write_outputs(output_dir: Path, rows: List[TrialResult], game: CommandGame, args: argparse.Namespace, device: torch.device) -> None:
    ensure_dir(output_dir)
    df = pd.DataFrame([asdict(r) for r in rows])
    df.to_csv(output_dir / "game_trial_log.csv", index=False)

    metrics = asdict(game.metrics)
    metrics.update({
        "coverage": game.metrics.coverage,
        "accepted_accuracy": game.metrics.accepted_accuracy,
        "rejection_rate": game.metrics.rejection_rate,
        "device": str(device),
        "threshold": args.threshold,
        "data_path": str(args.data_path),
        "model_path": str(args.model_path),
        "max_trials_requested": args.max_trials,
    })
    (output_dir / "game_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    lines = [
        "EEGNET GAME-LIKE OFFLINE COMMAND REPLAY SUMMARY",
        "=" * 72,
        "",
        "Scope:",
        "- Offline replay of held-out EEG trials.",
        "- Each test trial is fed to the trained EEGNet model during the simulation.",
        "- Predicted motor imagery classes are mapped to high-level assistive commands.",
        "- This is not real-time EEG acquisition and not online device control.",
        "",
        f"Device: {device}",
        f"Data path: {args.data_path}",
        f"Model path: {args.model_path}",
        f"Threshold: {args.threshold if args.threshold is not None else 'none'}",
        "",
        "Metrics:",
    ]
    for key, value in metrics.items():
        lines.append(f"- {key}: {value}")
    (output_dir / "game_summary.txt").write_text("\n".join(lines), encoding="utf-8")


# -----------------------------------------------------------------------------
# Main loop
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Game-like offline EEGNet command replay simulator.")
    parser.add_argument("--data_path", type=Path, default=Path("processed/bciciv2a_preprocessed.npz"))
    parser.add_argument("--model_path", type=Path, default=Path("results/eegnet_baseline/eegnet_model.pt"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/eegnet_game_replay"))
    parser.add_argument("--threshold", type=float, default=None, help="Confidence threshold. Below it, execute NO_COMMAND.")
    parser.add_argument("--delay", type=float, default=0.75, help="Seconds between EEG trials in auto-play mode.")
    parser.add_argument("--max_trials", type=int, default=250, help="Maximum number of test trials to replay visually.")
    parser.add_argument("--start", type=int, default=0, help="Start index in the held-out test set.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle selected held-out test trials before replay.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--width", type=int, default=1100)
    parser.add_argument("--height", type=int, default=700)
    parser.add_argument("--n_positions", type=int, default=11, help="Number of positions in the assistive command lane.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    print("\n" + "=" * 72)
    print("STEP 18 - EEGNET GAME-LIKE OFFLINE COMMAND REPLAY")
    print("=" * 72)
    print(f"Data:      {args.data_path}")
    print(f"Model:     {args.model_path}")
    print(f"Output:    {args.output_dir}")
    print(f"Device:    {device}")
    if device.type == "cuda":
        print(f"GPU:       {torch.cuda.get_device_name(0)}")
    print(f"Threshold: {args.threshold if args.threshold is not None else 'none'}")
    print("Scope:     offline held-out EEG replay, not real-time acquisition")

    data = load_npz(args.data_path)
    checkpoint = torch_load_checkpoint(args.model_path, device)
    model, command_names = build_model_from_checkpoint(checkpoint, data, device)

    X_test = data["X_test"]
    y_test = data["y_test"]
    n_total = len(y_test)
    start = max(0, min(int(args.start), n_total - 1))
    indices = list(range(start, n_total))
    if args.shuffle:
        random.Random(args.seed).shuffle(indices)
    if args.max_trials is not None and args.max_trials > 0:
        indices = indices[: min(args.max_trials, len(indices))]

    print("\nLoaded")
    print("-" * 72)
    print(f"X_test shape:      {X_test.shape}")
    print(f"y_test shape:      {y_test.shape}")
    print(f"Commands:          {command_names}")
    print(f"Visual replay:     {len(indices)} trials")
    print("Controls:          SPACE pause/resume | N one step while paused | ESC quit")

    pygame.init()
    pygame.display.set_caption("Offline EEGNet Command Replay Simulator")
    screen = pygame.display.set_mode((args.width, args.height))
    fonts = {
        "title": pygame.font.SysFont("Segoe UI", 28, bold=True),
        "section": pygame.font.SysFont("Segoe UI", 22, bold=True),
        "big": pygame.font.SysFont("Segoe UI", 28, bold=True),
        "body": pygame.font.SysFont("Segoe UI", 20),
        "small": pygame.font.SysFont("Segoe UI", 15),
        "tiny": pygame.font.SysFont("Segoe UI", 12),
    }
    clock = pygame.time.Clock()

    game = CommandGame(n_positions=args.n_positions, seed=args.seed)
    rows: List[TrialResult] = []
    last: Optional[TrialResult] = None
    paused = False
    running = True
    i = 0
    next_time = time.time() + 0.25

    try:
        while running:
            manual_step = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key == pygame.K_n:
                        manual_step = True

            should_step = False
            now = time.time()
            if i < len(indices):
                if manual_step:
                    should_step = True
                elif not paused and now >= next_time:
                    should_step = True

            if should_step and i < len(indices):
                test_index = indices[i]
                pred_class, confidence, proba = infer_one_trial(model, X_test[test_index], device)
                last = game.step(
                    replay_step=i + 1,
                    test_index=test_index,
                    true_class=int(y_test[test_index]),
                    pred_class=pred_class,
                    confidence=confidence,
                    proba=proba,
                    command_names=command_names,
                    threshold=args.threshold,
                )
                rows.append(last)
                i += 1
                next_time = now + max(0.05, float(args.delay))

            render(screen, fonts, game, last, command_names, args.threshold, len(indices), paused, device)
            clock.tick(60)

            if i >= len(indices) and not paused:
                # Keep final frame visible briefly, then stop.
                pygame.time.wait(1200)
                running = False

    finally:
        try:
            pygame.image.save(screen, str(args.output_dir / "final_game_frame.png"))
        except Exception:
            pass
        pygame.quit()
        write_outputs(args.output_dir, rows, game, args, device)

    print("\nSimulation completed")
    print("-" * 72)
    print(f"Trials replayed:       {game.metrics.trials_seen}")
    print(f"Accepted:              {game.metrics.accepted}")
    print(f"Rejected:              {game.metrics.rejected}")
    print(f"Coverage:              {game.metrics.coverage:.6f}")
    print(f"Accepted accuracy:     {game.metrics.accepted_accuracy:.6f}")
    print(f"Wrong accepted:        {game.metrics.wrong_accepted}")
    print(f"Directional reversals: {game.metrics.directional_reversal}")
    print(f"Missed STOP:           {game.metrics.missed_stop}")
    print(f"False CONFIRM:         {game.metrics.false_confirm}")
    print(f"Successful confirms:   {game.metrics.successful_confirm}")
    print(f"Score:                 {game.metrics.score}")
    print(f"Outputs saved in:      {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
