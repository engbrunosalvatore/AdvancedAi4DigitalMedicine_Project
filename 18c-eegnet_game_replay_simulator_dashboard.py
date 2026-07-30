"""
18c-eegnet_game_replay_simulator_dashboard.py

Highly intuitive, dashboard-style offline EEGNet command replay simulator.

Mode B: REAL offline inference trial-by-trial:
    processed EEG test trial -> trained EEGNet checkpoint -> class probabilities -> command -> visual simulator

Scientific scope:
- This is NOT live EEG acquisition.
- This is NOT online device control.
- It replays held-out EEG test trials and visualizes how a trained EEGNet model would translate
  each trial into a high-level assistive command: LEFT, RIGHT, STOP, CONFIRM, or NO_COMMAND.

Default inputs:
    processed/bciciv2a_preprocessed.npz
    results/eegnet_baseline/eegnet_model.pt

Run examples:
    python 18c-eegnet_game_replay_simulator_dashboard.py --device cuda --threshold 0.70 --max_trials 80 --delay 2.5 --start_paused --print_commands
    python 18c-eegnet_game_replay_simulator_dashboard.py --device cuda --threshold 0.70 --max_trials 120 --delay 2.0

Controls:
    SPACE  pause/resume
    N      process one EEG test trial while paused
    +      faster replay
    -      slower replay
    ESC    quit
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception as exc:  # pragma: no cover
    raise ImportError("PyTorch is required. Activate the eeg-mi environment first.") from exc

try:
    import pygame
except Exception as exc:  # pragma: no cover
    raise ImportError("pygame is required. Install it with: python -m pip install pygame") from exc


DEFAULT_CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]
DEFAULT_COMMAND_NAMES = ["LEFT", "RIGHT", "STOP", "CONFIRM"]


# -----------------------------------------------------------------------------
# EEGNet definition: must match 13-eegnet_baseline.py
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
# IO / model utilities
# -----------------------------------------------------------------------------
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def decode_strings(values: np.ndarray) -> List[str]:
    return [v.decode("utf-8") if isinstance(v, bytes) else str(v) for v in np.ravel(values)]


def load_data(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing data file: {path}\n"
            "Run Step 4 first or copy processed/bciciv2a_preprocessed.npz into the project."
        )
    data = np.load(path, allow_pickle=True)
    if "X_test" not in data.files or "y_test" not in data.files:
        raise KeyError(f"{path} must contain X_test and y_test.")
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
            f"Missing EEGNet checkpoint: {path}\n"
            "Run Step 13 first: python 13-eegnet_baseline.py"
        )
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def saved_arg(saved_args: Dict[str, Any], name: str, default: Any) -> Any:
    return saved_args.get(name, default)


def build_model(checkpoint: Dict[str, Any], data: Dict[str, Any], device: torch.device) -> Tuple[EEGNet, List[str]]:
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
        F1=int(saved_arg(saved_args, "F1", 8)),
        D=int(saved_arg(saved_args, "D", 2)),
        F2=int(saved_arg(saved_args, "F2", 16)),
        kernel_length=int(saved_arg(saved_args, "kernel_length", 64)),
        dropout_rate=float(saved_arg(saved_args, "dropout_rate", 0.5)),
        pool1=int(saved_arg(saved_args, "pool1", 4)),
        pool2=int(saved_arg(saved_args, "pool2", 8)),
        max_norm=float(saved_arg(saved_args, "max_norm", 1.0)),
    )
    state_dict = checkpoint.get("model_state_dict")
    if state_dict is None:
        raise KeyError("Checkpoint lacks 'model_state_dict'. Use results/eegnet_baseline/eegnet_model.pt.")
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model, command_names


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")
    return torch.device(name)


def infer_one_trial(model: nn.Module, trial: np.ndarray, device: torch.device) -> Tuple[int, float, np.ndarray]:
    x = torch.from_numpy(trial.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)
        proba = F.softmax(logits, dim=1).detach().cpu().numpy()[0]
    pred = int(np.argmax(proba))
    conf = float(np.max(proba))
    return pred, conf, proba


# -----------------------------------------------------------------------------
# Game logic
# -----------------------------------------------------------------------------
@dataclass
class DashboardMetrics:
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
    off_target_confirms: int = 0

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
    selector_before: int
    selector_after: int
    target_slot: int
    event: str
    score_after: int


class AssistiveMenuGame:
    def __init__(self, n_slots: int = 7, seed: int = 42) -> None:
        self.n_slots = int(max(3, n_slots))
        self.selector = self.n_slots // 2
        self.rng = random.Random(seed)
        self.target_slot = self._new_target(None)
        self.metrics = DashboardMetrics()

    def _new_target(self, exclude: Optional[int]) -> int:
        choices = list(range(self.n_slots))
        if exclude is not None and len(choices) > 1:
            choices = [c for c in choices if c != exclude]
        return self.rng.choice(choices)

    def _move(self, position: int, command: str) -> int:
        if command == "LEFT":
            return max(0, position - 1)
        if command == "RIGHT":
            return min(self.n_slots - 1, position + 1)
        return position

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
        raw_command = command_names[int(pred_class)]
        accepted = bool(threshold is None or confidence >= threshold)
        executed = raw_command if accepted else "NO_COMMAND"
        before = self.selector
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
            event = "NO_COMMAND: prediction rejected"

        # Application-level error categories.
        if accepted and {true_command, raw_command} == {"LEFT", "RIGHT"} and true_command != raw_command:
            self.metrics.directional_reversal += 1
            event = "DIRECTIONAL REVERSAL"
        if accepted and true_command == "STOP" and raw_command != "STOP":
            self.metrics.missed_stop += 1
            event = "MISSED STOP"
        if accepted and raw_command == "CONFIRM" and true_command != "CONFIRM":
            self.metrics.false_confirm += 1
            self.metrics.score -= 5
            event = "FALSE CONFIRM"

        # Apply command to the assistive menu selector.
        if executed in {"LEFT", "RIGHT"}:
            self.selector = self._move(self.selector, executed)
        elif executed == "STOP":
            # Explicitly hold the position.
            self.selector = self.selector
        elif executed == "CONFIRM":
            if self.selector == self.target_slot:
                self.metrics.successful_target_confirms += 1
                self.metrics.score += 10
                event = "TARGET CONFIRMED"
                self.target_slot = self._new_target(self.target_slot)
            else:
                self.metrics.off_target_confirms += 1
                if event != "FALSE CONFIRM":
                    self.metrics.false_confirm += 1
                    self.metrics.score -= 5
                    event = "CONFIRM OFF TARGET"
        elif executed == "NO_COMMAND":
            self.selector = self.selector

        p4 = np.zeros(4, dtype=float)
        p4[: min(4, len(proba))] = proba[: min(4, len(proba))]

        return TrialResult(
            replay_step=int(replay_step),
            test_index=int(test_index),
            true_class=int(true_class),
            true_command=true_command,
            predicted_class=int(pred_class),
            predicted_command_raw=raw_command,
            executed_command=executed,
            confidence=float(confidence),
            accepted=accepted,
            correct_if_accepted=bool(accepted and int(pred_class) == int(true_class)),
            prob_LEFT=float(p4[0]),
            prob_RIGHT=float(p4[1]),
            prob_STOP=float(p4[2]),
            prob_CONFIRM=float(p4[3]),
            selector_before=int(before),
            selector_after=int(self.selector),
            target_slot=int(self.target_slot),
            event=event,
            score_after=int(self.metrics.score),
        )


# -----------------------------------------------------------------------------
# Rendering
# -----------------------------------------------------------------------------
class C:
    BG = (10, 14, 22)
    PANEL = (25, 32, 45)
    PANEL2 = (35, 44, 62)
    PANEL3 = (48, 59, 82)
    TEXT = (245, 247, 250)
    MUTED = (160, 170, 188)
    GRID = (86, 100, 130)
    BLUE = (80, 160, 255)
    RED = (255, 80, 80)
    GREEN = (78, 220, 130)
    YELLOW = (255, 205, 80)
    GREY = (170, 180, 195)
    PURPLE = (178, 135, 255)
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)


def command_color(command: str) -> Tuple[int, int, int]:
    return {
        "LEFT": C.BLUE,
        "RIGHT": C.BLUE,
        "STOP": C.RED,
        "CONFIRM": C.GREEN,
        "NO_COMMAND": C.GREY,
    }.get(command, C.TEXT)


def command_label(command: str) -> str:
    return {
        "LEFT": "MOVE LEFT",
        "RIGHT": "MOVE RIGHT",
        "STOP": "STOP / HOLD",
        "CONFIRM": "CONFIRM / SELECT",
        "NO_COMMAND": "NO COMMAND SENT",
    }.get(command, command)


def event_color(event: str) -> Tuple[int, int, int]:
    up = event.upper()
    if "CORRECT" in up or "CONFIRMED" in up:
        return C.GREEN
    if "NO_COMMAND" in up:
        return C.GREY
    if "WRONG" in up or "FALSE" in up or "MISSED" in up or "REVERSAL" in up or "OFF TARGET" in up:
        return C.RED
    return C.YELLOW


def text(screen: pygame.Surface, font: pygame.font.Font, s: str, xy: Tuple[int, int], color: Tuple[int, int, int] = C.TEXT) -> None:
    screen.blit(font.render(str(s), True, color), xy)


def center_text(screen: pygame.Surface, font: pygame.font.Font, s: str, rect: pygame.Rect, color: Tuple[int, int, int] = C.TEXT) -> None:
    surf = font.render(str(s), True, color)
    screen.blit(surf, surf.get_rect(center=rect.center))


def rounded(screen: pygame.Surface, rect: pygame.Rect, fill: Tuple[int, int, int], border: Optional[Tuple[int, int, int]] = None, width: int = 1, radius: int = 16) -> None:
    pygame.draw.rect(screen, fill, rect, border_radius=radius)
    if border is not None:
        pygame.draw.rect(screen, border, rect, width, border_radius=radius)


def draw_left_arrow(screen: pygame.Surface, rect: pygame.Rect, color: Tuple[int, int, int]) -> None:
    x, y, w, h = rect
    pts = [
        (x + int(0.12*w), y + h//2),
        (x + int(0.42*w), y + int(0.15*h)),
        (x + int(0.42*w), y + int(0.34*h)),
        (x + int(0.88*w), y + int(0.34*h)),
        (x + int(0.88*w), y + int(0.66*h)),
        (x + int(0.42*w), y + int(0.66*h)),
        (x + int(0.42*w), y + int(0.85*h)),
    ]
    pygame.draw.polygon(screen, color, pts)


def draw_right_arrow(screen: pygame.Surface, rect: pygame.Rect, color: Tuple[int, int, int]) -> None:
    x, y, w, h = rect
    pts = [
        (x + int(0.88*w), y + h//2),
        (x + int(0.58*w), y + int(0.15*h)),
        (x + int(0.58*w), y + int(0.34*h)),
        (x + int(0.12*w), y + int(0.34*h)),
        (x + int(0.12*w), y + int(0.66*h)),
        (x + int(0.58*w), y + int(0.66*h)),
        (x + int(0.58*w), y + int(0.85*h)),
    ]
    pygame.draw.polygon(screen, color, pts)


def draw_stop_sign(screen: pygame.Surface, rect: pygame.Rect, color: Tuple[int, int, int], font: pygame.font.Font) -> None:
    cx, cy = rect.center
    r = min(rect.width, rect.height) // 2 - 10
    pts = []
    for i in range(8):
        a = math.pi / 8 + i * math.pi / 4
        pts.append((cx + int(r * math.cos(a)), cy + int(r * math.sin(a))))
    pygame.draw.polygon(screen, color, pts)
    pygame.draw.polygon(screen, C.WHITE, pts, 5)
    center_text(screen, font, "STOP", rect, C.WHITE)


def draw_check(screen: pygame.Surface, rect: pygame.Rect, color: Tuple[int, int, int]) -> None:
    x, y, w, h = rect
    p1 = (x + int(0.20*w), y + int(0.55*h))
    p2 = (x + int(0.42*w), y + int(0.76*h))
    p3 = (x + int(0.82*w), y + int(0.25*h))
    pygame.draw.lines(screen, color, False, [p1, p2, p3], 22)


def draw_pause_icon(screen: pygame.Surface, rect: pygame.Rect, color: Tuple[int, int, int]) -> None:
    bar_w = rect.width // 6
    gap = rect.width // 10
    h = int(rect.height * 0.70)
    y = rect.centery - h // 2
    x1 = rect.centerx - gap - bar_w
    x2 = rect.centerx + gap
    pygame.draw.rect(screen, color, (x1, y, bar_w, h), border_radius=8)
    pygame.draw.rect(screen, color, (x2, y, bar_w, h), border_radius=8)


def draw_command_visual(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], rect: pygame.Rect, command: str, event: str) -> None:
    rounded(screen, rect, C.PANEL, C.GRID, 1, 18)
    text(screen, fonts["small"], "AI COMMAND SENT TO THE INTERFACE", (rect.x + 24, rect.y + 18), C.MUTED)
    c = command_color(command)
    icon_rect = pygame.Rect(rect.x + 30, rect.y + 58, rect.width - 60, 150)
    if command == "LEFT":
        draw_left_arrow(screen, icon_rect, c)
    elif command == "RIGHT":
        draw_right_arrow(screen, icon_rect, c)
    elif command == "STOP":
        draw_stop_sign(screen, icon_rect, c, fonts["stop"])
    elif command == "CONFIRM":
        draw_check(screen, icon_rect, c)
    else:
        draw_pause_icon(screen, icon_rect, c)

    center_text(screen, fonts["huge"], command_label(command), pygame.Rect(rect.x + 20, rect.y + 212, rect.width - 40, 58), c)
    center_text(screen, fonts["body_bold"], event, pygame.Rect(rect.x + 20, rect.y + 282, rect.width - 40, 36), event_color(event))


def draw_expectation_card(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], rect: pygame.Rect, last: Optional[TrialResult]) -> None:
    rounded(screen, rect, C.PANEL, C.GRID, 1, 18)
    text(screen, fonts["small"], "TRUE INTENDED COMMAND FROM THE EEG TEST LABEL", (rect.x + 22, rect.y + 18), C.MUTED)
    if last is None:
        center_text(screen, fonts["large"], "Waiting for first trial", rect, C.MUTED)
        return
    c_true = command_color(last.true_command)
    c_raw = command_color(last.predicted_command_raw)
    text(screen, fonts["large"], command_label(last.true_command), (rect.x + 26, rect.y + 60), c_true)
    text(screen, fonts["body"], f"Raw EEGNet prediction: {last.predicted_command_raw}", (rect.x + 26, rect.y + 130), c_raw)
    text(screen, fonts["body"], f"Confidence: {last.confidence:.3f}", (rect.x + 26, rect.y + 162), C.TEXT)
    if last.executed_command == "NO_COMMAND":
        text(screen, fonts["body_bold"], "Rejected because confidence is below threshold", (rect.x + 26, rect.y + 196), C.GREY)
    elif last.predicted_command_raw == last.true_command:
        text(screen, fonts["body_bold"], "The sent command matches the intended command", (rect.x + 26, rect.y + 196), C.GREEN)
    else:
        text(screen, fonts["body_bold"], "The sent command does NOT match the intended command", (rect.x + 26, rect.y + 196), C.RED)


def draw_robot(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], rect: pygame.Rect) -> None:
    # Simple non-dot robot/wheelchair-like avatar.
    body = pygame.Rect(rect.x + 12, rect.y + 18, rect.width - 24, rect.height - 30)
    rounded(screen, body, C.PURPLE, C.WHITE, 3, 14)
    head = pygame.Rect(body.centerx - 22, body.y - 24, 44, 34)
    rounded(screen, head, C.PURPLE, C.WHITE, 2, 10)
    pygame.draw.circle(screen, C.WHITE, (head.centerx - 9, head.centery), 4)
    pygame.draw.circle(screen, C.WHITE, (head.centerx + 9, head.centery), 4)
    pygame.draw.circle(screen, C.PANEL, (body.x + 10, body.bottom + 4), 9)
    pygame.draw.circle(screen, C.PANEL, (body.right - 10, body.bottom + 4), 9)
    center_text(screen, fonts["tiny_bold"], "AI", body, C.WHITE)


def draw_assistive_menu(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], rect: pygame.Rect, game: AssistiveMenuGame, last: Optional[TrialResult]) -> None:
    rounded(screen, rect, C.PANEL, C.GRID, 1, 18)
    text(screen, fonts["section"], "Assistive menu controlled by EEG-derived commands", (rect.x + 24, rect.y + 18), C.TEXT)
    text(screen, fonts["small"], "LEFT/RIGHT move the selected option. STOP holds. CONFIRM selects the current option. NO_COMMAND does nothing.", (rect.x + 24, rect.y + 50), C.MUTED)

    slot_gap = 14
    slot_w = int((rect.width - 48 - slot_gap * (game.n_slots - 1)) / game.n_slots)
    slot_h = 130
    y = rect.y + 112
    for i in range(game.n_slots):
        x = rect.x + 24 + i * (slot_w + slot_gap)
        slot_rect = pygame.Rect(x, y, slot_w, slot_h)
        is_target = i == game.target_slot
        is_selected = i == game.selector
        fill = (58, 48, 36) if is_target else C.PANEL2
        border = C.YELLOW if is_target else C.GRID
        bw = 4 if is_target else 1
        rounded(screen, slot_rect, fill, border, bw, 14)
        center_text(screen, fonts["body_bold"], f"OPTION {i+1}", pygame.Rect(x, y + 14, slot_w, 28), C.TEXT)
        if is_target:
            center_text(screen, fonts["small_bold"], "TARGET", pygame.Rect(x, y + 48, slot_w, 28), C.YELLOW)
        else:
            center_text(screen, fonts["small"], "menu item", pygame.Rect(x, y + 48, slot_w, 28), C.MUTED)
        if is_selected:
            selector_rect = pygame.Rect(x + max(6, slot_w//2 - 38), y + 72, 76, 54)
            draw_robot(screen, fonts, selector_rect)

    # Show the last movement as text, not by subtle dots.
    if last is not None:
        movement = f"Selector moved: option {last.selector_before + 1} -> option {last.selector_after + 1}"
        if last.executed_command in {"STOP", "NO_COMMAND", "CONFIRM"}:
            movement = f"Selector held at option {last.selector_after + 1}"
        text(screen, fonts["body_bold"], movement, (rect.x + 24, rect.y + 270), C.TEXT)
        text(screen, fonts["body"], f"Current target option: {game.target_slot + 1}", (rect.x + 24, rect.y + 304), C.YELLOW)


def draw_probability_panel(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], rect: pygame.Rect, last: Optional[TrialResult], threshold: Optional[float]) -> None:
    rounded(screen, rect, C.PANEL, C.GRID, 1, 18)
    text(screen, fonts["section"], "EEGNet class probabilities", (rect.x + 22, rect.y + 18), C.TEXT)
    if last is None:
        text(screen, fonts["body"], "Waiting for model output...", (rect.x + 22, rect.y + 65), C.MUTED)
        return
    labels = ["LEFT", "RIGHT", "STOP", "CONFIRM"]
    probs = [last.prob_LEFT, last.prob_RIGHT, last.prob_STOP, last.prob_CONFIRM]
    max_i = int(np.argmax(probs))
    y = rect.y + 62
    for i, (lab, p) in enumerate(zip(labels, probs)):
        row = pygame.Rect(rect.x + 22, y + i * 42, rect.width - 44, 28)
        text(screen, fonts["small_bold"], lab, (row.x, row.y + 4), command_color(lab))
        bar_x = row.x + 85
        bar_w = row.width - 150
        pygame.draw.rect(screen, C.PANEL3, (bar_x, row.y + 4, bar_w, 20), border_radius=8)
        pygame.draw.rect(screen, command_color(lab), (bar_x, row.y + 4, int(bar_w * float(p)), 20), border_radius=8)
        pygame.draw.rect(screen, C.GRID, (bar_x, row.y + 4, bar_w, 20), 1, border_radius=8)
        text(screen, fonts["small"], f"{p:.3f}", (bar_x + bar_w + 14, row.y + 4), C.TEXT)
        if i == max_i:
            text(screen, fonts["tiny_bold"], "MAX", (row.right - 36, row.y + 6), C.YELLOW)
    if threshold is not None:
        text(screen, fonts["small"], f"Reject rule: max probability < {threshold:.2f} => NO_COMMAND", (rect.x + 22, rect.bottom - 32), C.YELLOW)


def draw_metrics_panel(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], rect: pygame.Rect, metrics: DashboardMetrics, total: int, paused: bool, delay: float, device: torch.device) -> None:
    rounded(screen, rect, C.PANEL, C.GRID, 1, 18)
    text(screen, fonts["section"], "Replay metrics", (rect.x + 22, rect.y + 18), C.TEXT)
    lines = [
        f"Trials: {metrics.trials_seen}/{total}",
        f"Accepted: {metrics.accepted}   Rejected: {metrics.rejected}",
        f"Coverage: {metrics.coverage:.3f}",
        f"Accepted accuracy: {metrics.accepted_accuracy:.3f}",
        f"False CONFIRM: {metrics.false_confirm}",
        f"Missed STOP: {metrics.missed_stop}",
        f"Directional reversal: {metrics.directional_reversal}",
        f"Score: {metrics.score}",
    ]
    y = rect.y + 58
    for line in lines:
        text(screen, fonts["small"], line, (rect.x + 22, y), C.TEXT)
        y += 24
    text(screen, fonts["tiny"], f"Device: {device} | Delay: {delay:.2f}s | {'PAUSED' if paused else 'AUTO'}", (rect.x + 22, rect.bottom - 28), C.MUTED)


def draw_history(screen: pygame.Surface, fonts: Dict[str, pygame.font.Font], rect: pygame.Rect, rows: List[TrialResult]) -> None:
    rounded(screen, rect, C.PANEL, C.GRID, 1, 18)
    text(screen, fonts["section"], "Recent commands", (rect.x + 22, rect.y + 18), C.TEXT)
    text(screen, fonts["tiny_bold"], "trial   true      sent          conf   event", (rect.x + 22, rect.y + 56), C.MUTED)
    y = rect.y + 82
    for r in rows[-8:][::-1]:
        line = f"{r.replay_step:>4}    {r.true_command:<8} {r.executed_command:<12} {r.confidence:.2f}   {r.event[:20]}"
        text(screen, fonts["tiny"], line, (rect.x + 22, y), event_color(r.event))
        y += 25


def render(
    screen: pygame.Surface,
    fonts: Dict[str, pygame.font.Font],
    game: AssistiveMenuGame,
    last: Optional[TrialResult],
    rows: List[TrialResult],
    threshold: Optional[float],
    total_trials: int,
    paused: bool,
    device: torch.device,
    delay: float,
) -> None:
    screen.fill(C.BG)
    W, H = screen.get_size()

    # Header
    pygame.draw.rect(screen, C.PANEL, (0, 0, W, 82))
    text(screen, fonts["title"], "EEGNet Offline Assistive Command Dashboard", (28, 14), C.TEXT)
    text(screen, fonts["small"], "Each held-out EEG trial is passed to the trained EEGNet model during this replay. The output is converted into a command.", (30, 50), C.MUTED)
    text(screen, fonts["tiny"], "SPACE pause/resume | N one trial | + faster | - slower | ESC quit", (W - 430, 52), C.MUTED)

    # Top cards: true label and actual command sent.
    draw_expectation_card(screen, fonts, pygame.Rect(28, 100, 455, 250), last)
    draw_command_visual(screen, fonts, pygame.Rect(505, 100, W - 533, 350), last.executed_command if last else "NO_COMMAND", last.event if last else "Waiting")

    # Assistive menu, no dots.
    draw_assistive_menu(screen, fonts, pygame.Rect(28, 375, 845, 355), game, last)

    # Right side panels.
    draw_probability_panel(screen, fonts, pygame.Rect(895, 475, W - 923, 255), last, threshold)
    draw_metrics_panel(screen, fonts, pygame.Rect(895, 750, W - 923, H - 772), game.metrics, total_trials, paused, delay, device)
    draw_history(screen, fonts, pygame.Rect(28, 750, 845, H - 772), rows)

    # Bottom explanatory strip
    pygame.draw.rect(screen, C.PANEL2, (0, H - 34, W, 34))
    text(screen, fonts["tiny"], "Interpretation: TRUE = intended MI command from the test label. AI COMMAND SENT = command actually produced by EEGNet and sent to the simulated interface.", (28, H - 25), C.MUTED)

    if paused:
        overlay = pygame.Surface((W, H), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 75))
        screen.blit(overlay, (0, 0))
        center_text(screen, fonts["huge"], "PAUSED", pygame.Rect(0, H//2 - 75, W, 60), C.YELLOW)
        center_text(screen, fonts["body"], "Press N to process exactly one EEG test trial, or SPACE for autoplay", pygame.Rect(0, H//2 - 10, W, 40), C.WHITE)

    pygame.display.flip()


# -----------------------------------------------------------------------------
# Outputs
# -----------------------------------------------------------------------------
def write_outputs(output_dir: Path, rows: List[TrialResult], game: AssistiveMenuGame, args: argparse.Namespace, device: torch.device) -> None:
    ensure_dir(output_dir)
    pd.DataFrame([asdict(r) for r in rows]).to_csv(output_dir / "dashboard_trial_log.csv", index=False)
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
    (output_dir / "dashboard_summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    lines = [
        "EEGNET OFFLINE ASSISTIVE COMMAND DASHBOARD SUMMARY",
        "=" * 76,
        "",
        "Scope:",
        "- Offline replay of held-out EEG trials.",
        "- Every visual step performs EEGNet inference on one test EEG trial.",
        "- The predicted motor-imagery class is mapped to LEFT, RIGHT, STOP, or CONFIRM.",
        "- Low-confidence predictions can be converted to NO_COMMAND by a confidence threshold.",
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
    for k, v in metrics.items():
        lines.append(f"- {k}: {v}")
    (output_dir / "dashboard_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dashboard-style offline EEGNet command replay simulator.")
    parser.add_argument("--data_path", type=Path, default=Path("processed/bciciv2a_preprocessed.npz"))
    parser.add_argument("--model_path", type=Path, default=Path("results/eegnet_baseline/eegnet_model.pt"))
    parser.add_argument("--output_dir", type=Path, default=Path("results/eegnet_game_replay_dashboard"))
    parser.add_argument("--threshold", type=float, default=None, help="Confidence threshold. Below it, send NO_COMMAND.")
    parser.add_argument("--delay", type=float, default=2.50, help="Seconds between EEG trials in autoplay.")
    parser.add_argument("--max_trials", type=int, default=120, help="Maximum number of held-out test trials to replay.")
    parser.add_argument("--start", type=int, default=0, help="Start index in the held-out test set.")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle selected test trials before replay.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--width", type=int, default=1360)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--n_slots", type=int, default=7)
    parser.add_argument("--start_paused", action="store_true", help="Open paused; press N to inspect one EEG trial at a time.")
    parser.add_argument("--print_commands", action="store_true", help="Print every generated command to the console.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_dir(args.output_dir)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = resolve_device(args.device)
    print("\n" + "=" * 78)
    print("STEP 18C - EEGNET OFFLINE ASSISTIVE COMMAND DASHBOARD")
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

    data = load_data(args.data_path)
    checkpoint = torch_load_checkpoint(args.model_path, device)
    model, command_names = build_model(checkpoint, data, device)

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
    pygame.display.set_caption("EEGNet Offline Assistive Command Dashboard")
    screen = pygame.display.set_mode((args.width, args.height))
    fonts = {
        "title": pygame.font.SysFont("Segoe UI", 30, bold=True),
        "section": pygame.font.SysFont("Segoe UI", 22, bold=True),
        "huge": pygame.font.SysFont("Segoe UI", 42, bold=True),
        "large": pygame.font.SysFont("Segoe UI", 34, bold=True),
        "stop": pygame.font.SysFont("Segoe UI", 46, bold=True),
        "body": pygame.font.SysFont("Segoe UI", 19),
        "body_bold": pygame.font.SysFont("Segoe UI", 19, bold=True),
        "small": pygame.font.SysFont("Segoe UI", 14),
        "small_bold": pygame.font.SysFont("Segoe UI", 14, bold=True),
        "tiny": pygame.font.SysFont("Consolas", 13),
        "tiny_bold": pygame.font.SysFont("Consolas", 13, bold=True),
    }
    clock = pygame.time.Clock()

    game = AssistiveMenuGame(n_slots=args.n_slots, seed=args.seed)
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
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    running = False
                elif ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        running = False
                    elif ev.key == pygame.K_SPACE:
                        paused = not paused
                    elif ev.key == pygame.K_n:
                        manual_step = True
                    elif ev.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                        delay = max(0.10, delay - 0.25)
                    elif ev.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                        delay = min(8.0, delay + 0.25)

            now = time.time()
            should_step = False
            if i < len(indices):
                if manual_step:
                    should_step = True
                elif not paused and now >= next_time:
                    should_step = True

            if should_step and i < len(indices):
                test_index = indices[i]
                pred_class, conf, proba = infer_one_trial(model, X_test[test_index], device)
                last = game.step(
                    replay_step=i + 1,
                    test_index=test_index,
                    true_class=int(y_test[test_index]),
                    pred_class=pred_class,
                    confidence=conf,
                    proba=proba,
                    command_names=command_names,
                    threshold=args.threshold,
                )
                rows.append(last)
                if args.print_commands:
                    print(
                        f"Trial {last.replay_step:04d} | true={last.true_command:<7} "
                        f"pred={last.predicted_command_raw:<7} sent={last.executed_command:<10} "
                        f"conf={last.confidence:.3f} | {last.event}"
                    )
                i += 1
                next_time = now + max(0.05, delay)

            render(screen, fonts, game, last, rows, args.threshold, len(indices), paused, device, delay)
            clock.tick(60)

            if i >= len(indices) and not paused:
                pygame.time.wait(2500)
                running = False

    finally:
        try:
            pygame.image.save(screen, str(args.output_dir / "final_dashboard_frame.png"))
        except Exception:
            pass
        pygame.quit()
        write_outputs(args.output_dir, rows, game, args, device)

    print("\nSimulation completed")
    print("-" * 78)
    print(f"Trials replayed:             {game.metrics.trials_seen}")
    print(f"Accepted:                    {game.metrics.accepted}")
    print(f"Rejected:                    {game.metrics.rejected}")
    print(f"Coverage:                    {game.metrics.coverage:.6f}")
    print(f"Accepted accuracy:           {game.metrics.accepted_accuracy:.6f}")
    print(f"Wrong accepted:              {game.metrics.wrong_accepted}")
    print(f"Directional reversals:       {game.metrics.directional_reversal}")
    print(f"Missed STOP:                 {game.metrics.missed_stop}")
    print(f"False CONFIRM:               {game.metrics.false_confirm}")
    print(f"Successful target confirms:  {game.metrics.successful_target_confirms}")
    print(f"Score:                       {game.metrics.score}")
    print(f"Outputs saved in:            {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
