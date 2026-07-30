"""
18b-eegnet_game_replay_simulator_intuitive.py

Mode B intuitive game-like offline EEG command replay simulator.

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
    python 18b-eegnet_game_replay_simulator_intuitive.py
    python 18b-eegnet_game_replay_simulator_intuitive.py --threshold 0.70 --delay 0.75 --max_trials 200
    python 18b-eegnet_game_replay_simulator_intuitive.py --device cuda --threshold 0.70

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
# Intuitive game state and rendering
# -----------------------------------------------------------------------------
@dataclass
class GameMetrics:
    trials_seen: int = 0
    accepted: int = 0
    rejected: int = 0
    correct_accepted: int = 0
    wrong_accepted: int = 0
    score: int = 0
    false_confirm: int = 0
    missed_stop: int = 0
    directional_reversal: int = 0
    successful_target_confirms: int = 0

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
    ai_position_before: int
    ai_position_after: int
    true_position_before: int
    true_position_after: int
    target_position: int
    game_event: str
    score_after: int


class IntuitiveCommandGame:
    def __init__(self, n_positions: int = 9, seed: int = 42) -> None:
        self.n_positions = int(n_positions)
        self.rng = random.Random(seed)
        self.center = self.n_positions // 2
        self.ai_position = self.center
        self.true_position = self.center
        self.target_position = self._new_target(exclude=None)
        self.metrics = GameMetrics()

    def _new_target(self, exclude: Optional[int]) -> int:
        choices = list(range(self.n_positions))
        if exclude is not None and len(choices) > 1:
            choices = [x for x in choices if x != exclude]
        return self.rng.choice(choices)

    def _move(self, pos: int, command: str) -> int:
        if command == "LEFT":
            return max(0, pos - 1)
        if command == "RIGHT":
            return min(self.n_positions - 1, pos + 1)
        # STOP, CONFIRM and NO_COMMAND do not move the cursor.
        return pos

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
        pred_raw = command_names[int(pred_class)]
        accepted = bool(threshold is None or confidence >= threshold)
        executed = pred_raw if accepted else "NO_COMMAND"

        ai_before = self.ai_position
        true_before = self.true_position
        event = ""

        self.metrics.trials_seen += 1
        if accepted:
            self.metrics.accepted += 1
            if int(pred_class) == int(true_class):
                self.metrics.correct_accepted += 1
                self.metrics.score += 1
                event = "CORRECT COMMAND"
            else:
                self.metrics.wrong_accepted += 1
                self.metrics.score -= 1
                event = "WRONG COMMAND"
        else:
            self.metrics.rejected += 1
            event = "NO_COMMAND: model uncertain"

        # Critical / application-level events.
        if accepted and {true_command, pred_raw} == {"LEFT", "RIGHT"} and true_command != pred_raw:
            self.metrics.directional_reversal += 1
            event = "DIRECTIONAL REVERSAL"
        if accepted and true_command == "STOP" and pred_raw != "STOP":
            self.metrics.missed_stop += 1
            event = "MISSED STOP"
        if accepted and pred_raw == "CONFIRM" and true_command != "CONFIRM":
            self.metrics.false_confirm += 1
            self.metrics.score -= 5
            event = "FALSE CONFIRM"

        # Apply true and AI commands to two cursors so the user can compare intent vs execution.
        self.true_position = self._move(self.true_position, true_command)
        if executed != "NO_COMMAND":
            self.ai_position = self._move(self.ai_position, executed)

        # Confirm target selection: only the AI/executed cursor can select.
        if executed == "CONFIRM":
            if self.ai_position == self.target_position:
                self.metrics.successful_target_confirms += 1
                self.metrics.score += 10
                event = "TARGET CONFIRMED"
                self.target_position = self._new_target(exclude=self.target_position)
            elif event not in {"FALSE CONFIRM"}:
                self.metrics.false_confirm += 1
                self.metrics.score -= 5
                event = "CONFIRM OFF TARGET"

        prob4 = np.zeros(4, dtype=float)
        prob4[: min(4, len(proba))] = proba[: min(4, len(proba))]

        return TrialResult(
            replay_step=int(replay_step),
            test_index=int(test_index),
            true_class=int(true_class),
            true_command=str(true_command),
            predicted_class=int(pred_class),
            predicted_command_raw=str(pred_raw),
            executed_command=str(executed),
            confidence=float(confidence),
            accepted=bool(accepted),
            correct_if_accepted=bool(accepted and int(pred_class) == int(true_class)),
            prob_LEFT=float(prob4[0]),
            prob_RIGHT=float(prob4[1]),
            prob_STOP=float(prob4[2]),
            prob_CONFIRM=float(prob4[3]),
            ai_position_before=int(ai_before),
            ai_position_after=int(self.ai_position),
            true_position_before=int(true_before),
            true_position_after=int(self.true_position),
            target_position=int(self.target_position),
            game_event=str(event),
            score_after=int(self.metrics.score),
        )


class Palette:
    BG = (12, 15, 22)
    PANEL = (25, 31, 44)
    PANEL_2 = (36, 44, 62)
    PANEL_3 = (48, 58, 82)
    TEXT = (242, 245, 249)
    MUTED = (160, 170, 188)
    GRID = (90, 102, 126)
    TARGET = (255, 209, 102)
    TRUE = (91, 207, 250)
    AI = (181, 140, 255)
    GOOD = (89, 227, 145)
    BAD = (255, 107, 107)
    WARN = (255, 193, 7)
    REJECT = (166, 176, 195)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)


def draw_text(screen: pygame.Surface, font: pygame.font.Font, text: str, pos: Tuple[int, int], color: Tuple[int, int, int] = Palette.TEXT) -> None:
    surf = font.render(text, True, color)
    screen.blit(surf, pos)


def draw_centered_text(screen: pygame.Surface, font: pygame.font.Font, text: str, rect: pygame.Rect, color: Tuple[int, int, int] = Palette.TEXT) -> None:
    surf = font.render(text, True, color)
    screen.blit(surf, surf.get_rect(center=rect.center))


def command_color(command: str) -> Tuple[int, int, int]:
    return {
        "LEFT": (96, 165, 250),
        "RIGHT": (96, 165, 250),
        "STOP": Palette.WARN,
        "CONFIRM": Palette.GOOD,
        "NO_COMMAND": Palette.REJECT,
    }.get(command, Palette.TEXT)


def command_symbol(command: str) -> str:
    return {
        "LEFT": "<- LEFT",
        "RIGHT": "RIGHT ->",
        "STOP": "STOP",
        "CONFIRM": "CONFIRM",
        "NO_COMMAND": "NO COMMAND",
    }.get(command, command)


def event_color(event: str) -> Tuple[int, int, int]:
    event_upper = event.upper()
    if "CORRECT" in event_upper or "TARGET CONFIRMED" in event_upper:
        return Palette.GOOD
    if "NO_COMMAND" in event_upper:
        return Palette.REJECT
    if "WRONG" in event_upper or "FALSE" in event_upper or "MISSED" in event_upper or "REVERSAL" in event_upper or "OFF TARGET" in event_upper:
        return Palette.BAD
    return Palette.WARN


def draw_bar(screen: pygame.Surface, x: int, y: int, w: int, h: int, value: float, color: Tuple[int, int, int], label: str, font: pygame.font.Font) -> None:
    value = max(0.0, min(1.0, float(value)))
    draw_text(screen, font, label, (x, y - 20), Palette.MUTED)
    pygame.draw.rect(screen, Palette.PANEL_3, (x, y, w, h), border_radius=8)
    pygame.draw.rect(screen, color, (x, y, int(w * value), h), border_radius=8)
    pygame.draw.rect(screen, Palette.GRID, (x, y, w, h), 1, border_radius=8)
    draw_text(screen, font, f"{value:.2f}", (x + w + 10, y + 1), Palette.TEXT)


def draw_command_buttons(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], last: Optional[TrialResult], x: int, y: int) -> None:
    commands = ["LEFT", "RIGHT", "STOP", "CONFIRM", "NO_COMMAND"]
    labels = {
        "LEFT": "<- LEFT",
        "RIGHT": "RIGHT ->",
        "STOP": "STOP / HOLD",
        "CONFIRM": "CONFIRM / SELECT",
        "NO_COMMAND": "NO_COMMAND",
    }
    highlighted = last.executed_command if last is not None else None
    draw_text(screen, fonts["section"], "Command sent to the assistive interface", (x, y), Palette.TEXT)
    y0 = y + 42
    for i, cmd in enumerate(commands):
        rect = pygame.Rect(x, y0 + i * 66, 350, 52)
        is_hot = cmd == highlighted
        fill = command_color(cmd) if is_hot else Palette.PANEL_2
        border = Palette.WHITE if is_hot else Palette.GRID
        pygame.draw.rect(screen, fill, rect, border_radius=12)
        pygame.draw.rect(screen, border, rect, 3 if is_hot else 1, border_radius=12)
        color = Palette.BLACK if is_hot and cmd in {"STOP", "CONFIRM"} else Palette.TEXT
        draw_centered_text(screen, fonts["body_bold"], labels[cmd], rect, color)


def draw_lane(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], game: IntuitiveCommandGame, x0: int, y: int, spacing: int) -> None:
    # Main line
    pygame.draw.line(screen, Palette.GRID, (x0, y), (x0 + (game.n_positions - 1) * spacing, y), 5)
    for i in range(game.n_positions):
        cx = x0 + i * spacing
        pygame.draw.circle(screen, Palette.PANEL_3, (cx, y), 18)
        pygame.draw.circle(screen, Palette.GRID, (cx, y), 18, 2)
        draw_centered_text(screen, fonts["tiny"], str(i), pygame.Rect(cx - 15, y + 22, 30, 20), Palette.MUTED)

    # Target diamond
    tx = x0 + game.target_position * spacing
    pygame.draw.polygon(screen, Palette.TARGET, [(tx, y - 78), (tx + 28, y - 50), (tx, y - 22), (tx - 28, y - 50)])
    draw_centered_text(screen, fonts["tiny_bold"], "TARGET", pygame.Rect(tx - 55, y - 112, 110, 22), Palette.TARGET)

    # True cursor below lane
    true_x = x0 + game.true_position * spacing
    pygame.draw.circle(screen, Palette.TRUE, (true_x, y + 78), 22)
    draw_centered_text(screen, fonts["tiny_bold"], "TRUE", pygame.Rect(true_x - 38, y + 105, 76, 20), Palette.TRUE)

    # AI cursor / player on lane
    ai_x = x0 + game.ai_position * spacing
    body = pygame.Rect(ai_x - 24, y - 30, 48, 48)
    pygame.draw.rect(screen, Palette.AI, body, border_radius=12)
    pygame.draw.rect(screen, Palette.WHITE, body, 2, border_radius=12)
    draw_centered_text(screen, fonts["tiny_bold"], "AI", body, Palette.WHITE)
    draw_centered_text(screen, fonts["tiny_bold"], "PLAYER", pygame.Rect(ai_x - 50, y - 62, 100, 20), Palette.AI)


def draw_trial_pipeline(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], x: int, y: int, last: Optional[TrialResult]) -> None:
    draw_text(screen, fonts["section"], "What happens at each replay step", (x, y), Palette.TEXT)
    boxes = [
        "EEG test trial",
        "EEGNet inference",
        "Class probabilities",
        "Command output",
        "Game action",
    ]
    x0 = x
    y0 = y + 46
    for i, box in enumerate(boxes):
        rect = pygame.Rect(x0 + i * 190, y0, 160, 54)
        pygame.draw.rect(screen, Palette.PANEL_2, rect, border_radius=10)
        pygame.draw.rect(screen, Palette.GRID, rect, 1, border_radius=10)
        draw_centered_text(screen, fonts["small"], box, rect, Palette.TEXT)
        if i < len(boxes) - 1:
            draw_text(screen, fonts["body_bold"], "->", (rect.right + 14, y0 + 15), Palette.MUTED)
    if last is not None:
        draw_text(screen, fonts["small"], f"Current: trial {last.replay_step}, test index {last.test_index}", (x, y0 + 76), Palette.MUTED)


def render(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    game: IntuitiveCommandGame,
    last: Optional[TrialResult],
    history: List[TrialResult],
    threshold: Optional[float],
    total_trials: int,
    paused: bool,
    device: torch.device,
    delay: float,
) -> None:
    screen.fill(Palette.BG)
    W, H = screen.get_size()

    # Header
    pygame.draw.rect(screen, Palette.PANEL, (0, 0, W, 90))
    draw_text(screen, fonts["title"], "EEGNet offline replay - intuitive assistive command simulator", (28, 18), Palette.TEXT)
    draw_text(screen, fonts["small"], "Held-out EEG trial -> trained EEGNet -> command sent to the interface. This is offline replay, not live EEG acquisition.", (30, 57), Palette.MUTED)
    draw_text(screen, fonts["small"], f"Device: {device} | Threshold: {threshold if threshold is not None else 'none'} | Delay: {delay:.2f}s | SPACE pause | N step | +/- speed | ESC quit", (650, 57), Palette.MUTED)

    # Big command panel
    pygame.draw.rect(screen, Palette.PANEL, (28, 110, W - 56, 130), border_radius=16)
    if last is None:
        draw_text(screen, fonts["mega"], "Waiting for first EEG trial...", (52, 145), Palette.MUTED)
    else:
        c = command_color(last.executed_command)
        event_c = event_color(last.game_event)
        draw_text(screen, fonts["small"], "AI command actually sent", (54, 124), Palette.MUTED)
        draw_text(screen, fonts["mega"], command_symbol(last.executed_command), (52, 148), c)
        draw_text(screen, fonts["body"], f"True intended command: {last.true_command}", (600, 136), Palette.TRUE)
        draw_text(screen, fonts["body"], f"Raw prediction: {last.predicted_command_raw} | confidence: {last.confidence:.3f}", (600, 166), Palette.TEXT)
        draw_text(screen, fonts["body_bold"], last.game_event, (600, 197), event_c)

    # Pipeline panel
    pygame.draw.rect(screen, Palette.PANEL, (28, 260, W - 56, 150), border_radius=16)
    draw_trial_pipeline(screen, fonts, 52, 280, last)

    # Lane / game
    pygame.draw.rect(screen, Palette.PANEL, (28, 430, 780, 260), border_radius=16)
    draw_text(screen, fonts["section"], "Game-like command lane", (52, 450), Palette.TEXT)
    draw_text(screen, fonts["small"], "TRUE cursor shows intended movement from the label; AI PLAYER shows what the model actually commands.", (52, 478), Palette.MUTED)
    draw_lane(screen, fonts, game, x0=90, y=590, spacing=78)

    # Command buttons
    pygame.draw.rect(screen, Palette.PANEL, (830, 430, W - 858, 390), border_radius=16)
    draw_command_buttons(screen, fonts, last, 854, 452)

    # Metrics panel
    pygame.draw.rect(screen, Palette.PANEL, (28, 710, 390, 110), border_radius=16)
    m = game.metrics
    draw_text(screen, fonts["section"], "Metrics", (52, 728), Palette.TEXT)
    draw_text(screen, fonts["small"], f"Trials: {m.trials_seen}/{total_trials} | accepted: {m.accepted} | rejected: {m.rejected}", (52, 760), Palette.TEXT)
    draw_text(screen, fonts["small"], f"Coverage: {m.coverage:.3f} | accepted accuracy: {m.accepted_accuracy:.3f} | score: {m.score}", (52, 785), Palette.TEXT)

    # Probabilities panel
    pygame.draw.rect(screen, Palette.PANEL, (438, 710, 370, 110), border_radius=16)
    draw_text(screen, fonts["section"], "EEGNet probabilities", (462, 728), Palette.TEXT)
    if last is not None:
        probs = [last.prob_LEFT, last.prob_RIGHT, last.prob_STOP, last.prob_CONFIRM]
        labels = ["LEFT", "RIGHT", "STOP", "CONFIRM"]
        for i, (lab, prob) in enumerate(zip(labels, probs)):
            draw_bar(screen, 462 + (i % 2) * 180, 775 + (i // 2) * 36, 110, 16, prob, command_color(lab), lab, fonts["tiny"])
        if threshold is not None:
            draw_text(screen, fonts["tiny"], f"Reject rule: max probability < {threshold:.2f} => NO_COMMAND", (462, 750), Palette.WARN)

    # History log
    pygame.draw.rect(screen, Palette.PANEL, (830, 110, W - 858, 300), border_radius=16)
    draw_text(screen, fonts["section"], "Recent commands", (854, 130), Palette.TEXT)
    y = 166
    draw_text(screen, fonts["tiny_bold"], "Trial   True       Sent          Conf   Event", (854, y), Palette.MUTED)
    y += 24
    for r in history[-8:][::-1]:
        col = event_color(r.game_event)
        line = f"{r.replay_step:>4}    {r.true_command:<8}   {r.executed_command:<11} {r.confidence:.2f}   {r.game_event[:18]}"
        draw_text(screen, fonts["tiny"], line, (854, y), col)
        y += 25

    if paused:
        overlay = pygame.Surface((W, H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 90))
        screen.blit(overlay, (0, 0))
        draw_text(screen, fonts["mega"], "PAUSED", (W // 2 - 110, H // 2 - 45), Palette.WARN)
        draw_text(screen, fonts["body"], "Press N to process exactly one EEG trial, SPACE to resume autoplay", (W // 2 - 310, H // 2 + 20), Palette.TEXT)

    pygame.display.flip()


def write_outputs(output_dir: Path, rows: List[TrialResult], game: IntuitiveCommandGame, args: argparse.Namespace, device: torch.device) -> None:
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
        "delay": args.delay,
        "data_path": str(args.data_path),
        "model_path": str(args.model_path),
        "max_trials_requested": args.max_trials,
    })
    (output_dir / "game_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    lines = [
        "EEGNET INTUITIVE GAME-LIKE OFFLINE COMMAND REPLAY SUMMARY",
        "=" * 78,
        "",
        "Scope:",
        "- Offline replay of held-out EEG trials.",
        "- Each test EEG trial is fed to the trained EEGNet model during the visual simulation.",
        "- The predicted class is mapped to LEFT, RIGHT, STOP, or CONFIRM.",
        "- If a confidence threshold is set, low-confidence predictions become NO_COMMAND.",
        "- This is not real-time EEG acquisition and not online device control.",
        "",
        f"Device: {device}",
        f"Data path: {args.data_path}",
        f"Model path: {args.model_path}",
        f"Threshold: {args.threshold if args.threshold is not None else 'none'}",
        f"Delay: {args.delay}",
        "",
        "Metrics:",
    ]
    for key, value in metrics.items():
        lines.append(f"- {key}: {value}")
    (output_dir / "game_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Intuitive game-like offline EEGNet command replay simulator.")
    parser.add_argument("--data_path", type=Path, default=Path("processed/bciciv2a_preprocessed.npz"))
    parser.add_argument("--model_path", type=Path, default=Path("results/eegnet_baseline/eegnet_model.pt"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/eegnet_game_replay_intuitive"))
    parser.add_argument("--threshold", type=float, default=None, help="Confidence threshold. Below it, execute NO_COMMAND.")
    parser.add_argument("--delay", type=float, default=1.75, help="Seconds between EEG trials in auto-play mode.")
    parser.add_argument("--max_trials", type=int, default=120, help="Maximum number of test trials to replay visually.")
    parser.add_argument("--start", type=int, default=0, help="Start index in the held-out test set.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle selected held-out test trials before replay.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=850)
    parser.add_argument("--n_positions", type=int, default=9)
    parser.add_argument("--start_paused", action="store_true", help="Open paused so you can press N and inspect one EEG trial at a time.")
    parser.add_argument("--print_commands", action="store_true", help="Print every command to the console as it is generated.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    print("\n" + "=" * 78)
    print("STEP 18B - INTUITIVE EEGNET GAME-LIKE OFFLINE COMMAND REPLAY")
    print("=" * 78)
    print(f"Data:      {args.data_path}")
    print(f"Model:     {args.model_path}")
    print(f"Output:    {args.output_dir}")
    print(f"Device:    {device}")
    if device.type == "cuda":
        print(f"GPU:       {torch.cuda.get_device_name(0)}")
    print(f"Threshold: {args.threshold if args.threshold is not None else 'none'}")
    print(f"Delay:     {args.delay:.2f}s")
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
    if args.max_trials and args.max_trials > 0:
        indices = indices[: min(args.max_trials, len(indices))]

    print("\nLoaded")
    print("-" * 78)
    print(f"X_test shape:      {X_test.shape}")
    print(f"y_test shape:      {y_test.shape}")
    print(f"Commands:          {command_names}")
    print(f"Visual replay:     {len(indices)} trials")
    print("Controls:          SPACE pause/resume | N one trial | + faster | - slower | ESC quit")

    pygame.init()
    pygame.display.set_caption("Intuitive Offline EEGNet Command Replay Simulator")
    screen = pygame.display.set_mode((args.width, args.height))
    fonts = {
        "title": pygame.font.SysFont("Segoe UI", 28, bold=True),
        "section": pygame.font.SysFont("Segoe UI", 21, bold=True),
        "mega": pygame.font.SysFont("Segoe UI", 46, bold=True),
        "body": pygame.font.SysFont("Segoe UI", 19),
        "body_bold": pygame.font.SysFont("Segoe UI", 19, bold=True),
        "small": pygame.font.SysFont("Segoe UI", 14),
        "tiny": pygame.font.SysFont("Consolas", 13),
        "tiny_bold": pygame.font.SysFont("Consolas", 13, bold=True),
    }
    clock = pygame.time.Clock()

    game = IntuitiveCommandGame(n_positions=args.n_positions, seed=args.seed)
    rows: List[TrialResult] = []
    last: Optional[TrialResult] = None
    paused = bool(args.start_paused)
    running = True
    i = 0
    next_time = time.time() + 0.5
    delay = float(args.delay)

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
                    elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        delay = max(0.10, delay - 0.25)
                    elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        delay = min(6.0, delay + 0.25)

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
                if args.print_commands:
                    print(
                        f"Trial {last.replay_step:04d} | true={last.true_command:<7} "
                        f"pred={last.predicted_command_raw:<7} sent={last.executed_command:<10} "
                        f"conf={last.confidence:.3f} | {last.game_event}"
                    )
                i += 1
                next_time = now + max(0.05, delay)

            render(screen, fonts, game, last, rows, args.threshold, len(indices), paused, device, delay)
            clock.tick(60)

            if i >= len(indices) and not paused:
                pygame.time.wait(2000)
                running = False

    finally:
        try:
            pygame.image.save(screen, str(args.output_dir / "final_game_frame.png"))
        except Exception:
            pass
        pygame.quit()
        write_outputs(args.output_dir, rows, game, args, device)

    print("\nSimulation completed")
    print("-" * 78)
    print(f"Trials replayed:           {game.metrics.trials_seen}")
    print(f"Accepted:                  {game.metrics.accepted}")
    print(f"Rejected:                  {game.metrics.rejected}")
    print(f"Coverage:                  {game.metrics.coverage:.6f}")
    print(f"Accepted accuracy:         {game.metrics.accepted_accuracy:.6f}")
    print(f"Wrong accepted:            {game.metrics.wrong_accepted}")
    print(f"Directional reversals:     {game.metrics.directional_reversal}")
    print(f"Missed STOP:               {game.metrics.missed_stop}")
    print(f"False CONFIRM:             {game.metrics.false_confirm}")
    print(f"Successful target confirms:{game.metrics.successful_target_confirms}")
    print(f"Score:                     {game.metrics.score}")
    print(f"Outputs saved in:          {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
