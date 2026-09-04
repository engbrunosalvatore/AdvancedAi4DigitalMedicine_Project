#!/usr/bin/env python
"""
22b-ssvepformer_game_signal_simulator_avatar.py

Offline game-like SSVEP command replay simulator with live EEG signal display and visible avatar movement.

What it does
------------
This script replays held-out SSVEP EEG trials, feeds each trial to the trained
paper-like SSVEPformer model, converts the predicted SSVEP class/frequency into
an assistive command, and visualizes the result in a simple dashboard/game.

Pipeline per replay step:
    raw EEG test trial -> train-only time standardization -> FFT spectral map
    -> train-only spectral standardization -> SSVEPformer -> probabilities
    -> command -> simulated assistive interface

The simulator also displays the EEG trial currently being evaluated:
    - selected EEG channel waveforms in the time domain
    - mean spectral magnitude with target/predicted frequency markers

This is NOT real-time EEG acquisition. It is an offline replay/inference demo
using already-recorded test EEG trials.

Expected files
--------------
    ssvep_processed/ssvep_dataset_raw_trials.npz
    ssvep_processed/ssvep_trial_metadata.csv
    results/ssvepformer_paperlike/ssvepformer_paperlike_best_checkpoint.pt
    results/ssvepformer_paperlike/time_domain_standardization_stats.npz
    results/ssvepformer_paperlike/spectral_standardization_stats.npz
    results/ssvepformer_paperlike/split_metadata.csv

Install pygame first:
    python -m pip install pygame

Examples
--------
    python 22-ssvepformer_game_signal_simulator.py --device cuda --threshold 0.70 --delay 2.5 --start_paused
    python 22-ssvepformer_game_signal_simulator.py --device cuda --max_trials 120 --delay 1.5 --print_commands

Controls
--------
    SPACE   pause / resume
    N       process next EEG trial while paused
    + / =   faster replay
    -       slower replay
    S       save screenshot
    ESC/Q   quit
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import torch
from torch import nn


# -----------------------------
# Model definition matching 21b
# -----------------------------

class ChannelMLP(nn.Module):
    """Linear mixing over channels/features independently for each frequency bin."""

    def __init__(self, n_features: int):
        super().__init__()
        self.linear = nn.Linear(n_features, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = x.transpose(1, 2)
        z = self.linear(z)
        return z.transpose(1, 2)


class SSVEPformerSubEncoder(nn.Module):
    def __init__(self, n_features: int, n_freq_bins: int, kernel_size: int = 31, dropout: float = 0.5):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size should be odd to preserve length with symmetric padding.")
        pad = kernel_size // 2

        self.cnn_norm1 = nn.LayerNorm([n_features, n_freq_bins])
        self.cnn_conv = nn.Conv1d(n_features, n_features, kernel_size=kernel_size, padding=pad, bias=True)
        self.cnn_norm2 = nn.LayerNorm([n_features, n_freq_bins])
        self.cnn_act = nn.GELU()
        self.cnn_dropout = nn.Dropout(dropout)

        self.mlp_norm = nn.LayerNorm([n_features, n_freq_bins])
        self.channel_mlp = ChannelMLP(n_features)
        self.mlp_act = nn.GELU()
        self.mlp_dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        z = self.cnn_norm1(x)
        z = self.cnn_conv(z)
        z = self.cnn_norm2(z)
        z = self.cnn_act(z)
        z = self.cnn_dropout(z)
        x = residual + z

        residual = x
        z = self.mlp_norm(x)
        z = self.channel_mlp(z)
        z = self.mlp_act(z)
        z = self.mlp_dropout(z)
        x = residual + z
        return x


class SSVEPformerPaperLike(nn.Module):
    def __init__(
        self,
        input_channels: int,
        n_freq_bins: int,
        n_classes: int,
        n_subencoders: int = 2,
        kernel_size: int = 31,
        dropout: float = 0.5,
        hidden_multiplier: int = 6,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.n_freq_bins = int(n_freq_bins)
        self.n_classes = int(n_classes)
        self.n_features = int(2 * input_channels)
        self.hidden_dim = int(hidden_multiplier * n_classes)

        self.channel_combination = nn.Sequential(
            nn.Conv1d(input_channels, self.n_features, kernel_size=1, padding=0, bias=True),
            nn.LayerNorm([self.n_features, n_freq_bins]),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        self.encoder = nn.Sequential(
            *[
                SSVEPformerSubEncoder(
                    n_features=self.n_features,
                    n_freq_bins=n_freq_bins,
                    kernel_size=kernel_size,
                    dropout=dropout,
                )
                for _ in range(n_subencoders)
            ]
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.n_features * n_freq_bins, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.channel_combination(x)
        z = self.encoder(z)
        return self.head(z)


# -----------------------------
# Data and inference utilities
# -----------------------------

def parse_json_map_from_npz(data, name: str) -> Dict[int, str]:
    if name not in data.files:
        return {}
    raw = str(np.asarray(data[name]).item())
    parsed = json.loads(raw)
    return {int(k): str(v) for k, v in parsed.items()}


def load_raw_data(npz_path: Path, meta_path: Path):
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing raw SSVEP NPZ: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata CSV: {meta_path}")
    data = np.load(npz_path, allow_pickle=True)
    X = data["X"].astype(np.float32)
    y = data["y"].astype(np.int64)
    sfreq = float(np.asarray(data["sfreq"]).item())
    labels = data["labels"].astype(str) if "labels" in data.files else np.array([str(v) for v in y])
    commands = data["commands"].astype(str) if "commands" in data.files else None
    id_to_label = parse_json_map_from_npz(data, "id_to_label_json")
    id_to_command = parse_json_map_from_npz(data, "id_to_command_json")
    meta = pd.read_csv(meta_path)
    return X, y, labels, commands, sfreq, meta, id_to_label, id_to_command


def fft_frequency_mask(n_times: int, sfreq: float, fmin: float, fmax: float) -> Tuple[np.ndarray, np.ndarray]:
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    mask = (freqs >= fmin) & (freqs <= fmax)
    selected_freqs = freqs[mask]
    if selected_freqs.size == 0:
        raise ValueError(f"No FFT bins selected for {fmin}-{fmax} Hz.")
    return selected_freqs.astype(np.float32), mask


def compute_single_spectral_map(
    x_trial: np.ndarray,
    sfreq: float,
    fmin: float,
    fmax: float,
    spectrum_mode: str,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert one standardized EEG trial into a spectral map."""
    if x_trial.ndim != 2:
        raise ValueError(f"Expected trial shape (channels, times), got {x_trial.shape}")
    n_channels, n_times = x_trial.shape
    selected_freqs, mask = fft_frequency_mask(n_times, sfreq, fmin, fmax)
    spec = np.fft.rfft(x_trial.astype(np.float32), axis=-1) / np.sqrt(float(n_times))
    spec = spec[:, mask]
    if spectrum_mode == "logmag":
        out = np.log1p(np.abs(spec)).astype(np.float32)
    elif spectrum_mode == "mag":
        out = np.abs(spec).astype(np.float32)
    elif spectrum_mode == "power":
        out = np.log1p(np.abs(spec) ** 2).astype(np.float32)
    elif spectrum_mode == "complex":
        out = np.concatenate([spec.real.astype(np.float32), spec.imag.astype(np.float32)], axis=0)
    else:
        raise ValueError(f"Unsupported spectrum_mode: {spectrum_mode}")
    return out, selected_freqs


def load_split_indices(model_dir: Path, meta: pd.DataFrame, split_name: str) -> np.ndarray:
    split_path = model_dir / "split_metadata.csv"
    if split_path.exists():
        split_df = pd.read_csv(split_path)
        if "split" in split_df.columns and "trial_index" in split_df.columns:
            if split_name == "all":
                return split_df["trial_index"].astype(int).values
            idx = split_df.loc[split_df["split"].astype(str).str.lower() == split_name.lower(), "trial_index"].astype(int).values
            if len(idx) > 0:
                return idx
    # Fallback: all trials
    print(f"Warning: could not find split='{split_name}' in {split_path}; using all metadata trials.")
    if "trial_index" in meta.columns:
        return meta["trial_index"].astype(int).values
    return np.arange(len(meta), dtype=int)


def command_icon(command: str) -> str:
    c = str(command).upper()
    if c == "LEFT":
        return "← LEFT"
    if c == "RIGHT":
        return "RIGHT →"
    if c == "STOP":
        return "■ STOP"
    if c == "CONFIRM":
        return "✓ CONFIRM"
    if c == "CANCEL":
        return "✕ CANCEL"
    if c == "NO_COMMAND":
        return "Ⅱ NO_COMMAND"
    return c


# -----------------------------
# Simple assistive game state
# -----------------------------

class AssistiveMenuGame:
    def __init__(self, n_options: int = 5, seed: int = 42):
        self.n_options = int(n_options)
        self.rng = random.Random(seed)
        self.ai_pos = self.n_options // 2
        self.true_pos = self.n_options // 2
        self.target_pos = self.rng.randrange(self.n_options)
        self.ai_successes = 0
        self.ai_false_confirms = 0
        self.cancels = 0
        self.no_commands = 0

    def _move(self, pos: int, command: str) -> int:
        c = str(command).upper()
        if c == "LEFT":
            return max(0, pos - 1)
        if c == "RIGHT":
            return min(self.n_options - 1, pos + 1)
        if c in {"STOP", "NO_COMMAND"}:
            return pos
        if c == "CANCEL":
            return self.n_options // 2
        return pos

    def step(self, true_command: str, sent_command: str) -> Dict[str, int | str]:
        true_command = str(true_command).upper()
        sent_command = str(sent_command).upper()

        self.true_pos = self._move(self.true_pos, true_command)

        event = "NONE"
        if sent_command == "NO_COMMAND":
            self.no_commands += 1
            event = "NO_COMMAND_HOLD"
        elif sent_command == "CONFIRM":
            if self.ai_pos == self.target_pos:
                self.ai_successes += 1
                event = "AI_TARGET_CONFIRMED"
                self.target_pos = self.rng.randrange(self.n_options)
            else:
                self.ai_false_confirms += 1
                event = "AI_FALSE_CONFIRM"
        elif sent_command == "CANCEL":
            self.cancels += 1
            self.ai_pos = self.n_options // 2
            event = "AI_CANCEL_RESET"
        else:
            self.ai_pos = self._move(self.ai_pos, sent_command)
            event = f"AI_{sent_command}"

        return {
            "ai_pos": self.ai_pos,
            "true_pos": self.true_pos,
            "target_pos": self.target_pos,
            "event": event,
            "ai_successes": self.ai_successes,
            "ai_false_confirms": self.ai_false_confirms,
            "cancels": self.cancels,
            "no_commands": self.no_commands,
        }


# -----------------------------
# Pygame drawing helpers
# -----------------------------

def init_pygame():
    try:
        import pygame
        return pygame
    except Exception as exc:
        raise RuntimeError("pygame is required. Install it with: python -m pip install pygame") from exc


def draw_text(surface, font, text: str, pos: Tuple[int, int], color=(240, 240, 240)):
    img = font.render(str(text), True, color)
    surface.blit(img, pos)


def draw_text_center(surface, font, text: str, rect, color=(240, 240, 240)):
    img = font.render(str(text), True, color)
    x = rect[0] + (rect[2] - img.get_width()) // 2
    y = rect[1] + (rect[3] - img.get_height()) // 2
    surface.blit(img, (x, y))


def draw_rect(surface, pygame, rect, color, width=0, radius=8):
    pygame.draw.rect(surface, color, rect, width=width, border_radius=radius)


def normalize_for_plot(x: np.ndarray, robust: bool = True) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    x = x - np.nanmean(x)
    if robust:
        scale = np.nanpercentile(np.abs(x), 95)
    else:
        scale = np.nanstd(x)
    if not np.isfinite(scale) or scale < 1e-8:
        scale = 1.0
    return np.clip(x / scale, -2.5, 2.5)


def draw_eeg_waveforms(surface, pygame, rect, trial: np.ndarray, sfreq: float, channel_indices: List[int], font_small, color=(80, 200, 255)):
    x0, y0, w, h = rect
    draw_rect(surface, pygame, rect, (20, 28, 42), 0, 10)
    draw_rect(surface, pygame, rect, (70, 85, 105), 1, 10)
    draw_text(surface, font_small, "Current EEG test trial — selected channels/time waveforms", (x0 + 12, y0 + 8), (230, 230, 235))

    if len(channel_indices) == 0:
        return
    plot_top = y0 + 36
    plot_h = h - 52
    n = len(channel_indices)
    n_times = trial.shape[1]
    xs = np.linspace(x0 + 45, x0 + w - 20, n_times)
    t_end = n_times / sfreq

    # grid
    for frac in np.linspace(0, 1, 6):
        gx = int(x0 + 45 + frac * (w - 65))
        pygame.draw.line(surface, (45, 55, 72), (gx, plot_top), (gx, plot_top + plot_h), 1)
    for i in range(n):
        baseline = plot_top + (i + 0.5) * plot_h / n
        pygame.draw.line(surface, (45, 55, 72), (x0 + 45, int(baseline)), (x0 + w - 20, int(baseline)), 1)

    for i, ch in enumerate(channel_indices):
        baseline = plot_top + (i + 0.5) * plot_h / n
        amp = (plot_h / n) * 0.36
        y_norm = normalize_for_plot(trial[ch])
        points = [(int(xs[j]), int(baseline - y_norm[j] * amp)) for j in range(n_times)]
        if len(points) > 1:
            pygame.draw.lines(surface, color, False, points, 1)
        draw_text(surface, font_small, f"Ch {ch}", (x0 + 8, int(baseline - 8)), (190, 205, 220))

    draw_text(surface, font_small, f"0 s", (x0 + 45, y0 + h - 17), (160, 170, 185))
    draw_text(surface, font_small, f"{t_end:.1f} s", (x0 + w - 70, y0 + h - 17), (160, 170, 185))


def draw_spectrum(surface, pygame, rect, trial_std: np.ndarray, sfreq: float, true_freq: Optional[float], pred_freq: Optional[float], fmin: float, fmax: float, font_small):
    x0, y0, w, h = rect
    draw_rect(surface, pygame, rect, (20, 28, 42), 0, 10)
    draw_rect(surface, pygame, rect, (70, 85, 105), 1, 10)
    draw_text(surface, font_small, "Mean spectrum of current trial", (x0 + 12, y0 + 8), (230, 230, 235))

    n_times = trial_std.shape[1]
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    spec = np.abs(np.fft.rfft(trial_std, axis=-1))
    mean_spec = np.log1p(spec).mean(axis=0)
    mask = (freqs >= fmin) & (freqs <= fmax)
    freqs_m = freqs[mask]
    vals = mean_spec[mask]
    if vals.size == 0:
        return

    plot_left = x0 + 45
    plot_right = x0 + w - 20
    plot_top = y0 + 36
    plot_bottom = y0 + h - 28
    vals_norm = (vals - vals.min()) / (vals.max() - vals.min() + 1e-8)
    xs = plot_left + (freqs_m - fmin) / max(fmax - fmin, 1e-8) * (plot_right - plot_left)
    ys = plot_bottom - vals_norm * (plot_bottom - plot_top)
    pts = [(int(xs[i]), int(ys[i])) for i in range(len(xs))]
    if len(pts) > 1:
        pygame.draw.lines(surface, (255, 210, 90), False, pts, 2)

    # Target/predicted frequency markers
    def marker(freq, col, name, y_label):
        if freq is None or not np.isfinite(freq) or freq < fmin or freq > fmax:
            return
        xx = int(plot_left + (freq - fmin) / (fmax - fmin) * (plot_right - plot_left))
        pygame.draw.line(surface, col, (xx, plot_top), (xx, plot_bottom), 2)
        draw_text(surface, font_small, f"{name} {freq:.2f}Hz", (xx + 4, y_label), col)

    marker(true_freq, (80, 220, 140), "true", y0 + 28)
    marker(pred_freq, (255, 110, 110), "pred", y0 + 48)

    for f in [5, 10, 15, 20, 30, 40, 50]:
        if fmin <= f <= fmax:
            xx = int(plot_left + (f - fmin) / (fmax - fmin) * (plot_right - plot_left))
            pygame.draw.line(surface, (45, 55, 72), (xx, plot_top), (xx, plot_bottom), 1)
            draw_text(surface, font_small, str(f), (xx - 8, plot_bottom + 4), (160, 170, 185))
    draw_text(surface, font_small, "Hz", (plot_right - 10, plot_bottom + 4), (160, 170, 185))


def draw_probabilities(surface, pygame, rect, probs: np.ndarray, command_names: List[str], font_small, font_med):
    x0, y0, w, h = rect
    draw_rect(surface, pygame, rect, (20, 28, 42), 0, 10)
    draw_rect(surface, pygame, rect, (70, 85, 105), 1, 10)
    draw_text(surface, font_med, "SSVEPformer probabilities", (x0 + 12, y0 + 10), (240, 240, 245))
    if probs is None or len(probs) == 0:
        return
    max_p = float(np.max(probs))
    bar_x = x0 + 115
    bar_w = w - 145
    y = y0 + 50
    for i, cmd in enumerate(command_names):
        p = float(probs[i])
        label = f"{cmd}"
        draw_text(surface, font_small, label, (x0 + 12, y + 2), (210, 220, 230))
        pygame.draw.rect(surface, (45, 55, 72), (bar_x, y, bar_w, 18), border_radius=5)
        col = (255, 185, 90) if abs(p - max_p) < 1e-8 else (85, 160, 230)
        pygame.draw.rect(surface, col, (bar_x, y, int(bar_w * p), 18), border_radius=5)
        draw_text(surface, font_small, f"{p:.3f}", (bar_x + bar_w - 55, y + 1), (240, 240, 245))
        y += 30


def draw_menu(surface, pygame, rect, game: AssistiveMenuGame, command_sent: str, font_small, font_med):
    """Draw a much more intuitive game panel with a visible humanoid avatar.

    The previous version used small triangular selectors. This version shows:
    - a large AI PLAYER avatar standing on a horizontal path;
    - a yellow TARGET flag;
    - a faint TRUE/INTENDED marker for comparison;
    - a large command/action label explaining what is being sent.
    """
    x0, y0, w, h = rect
    draw_rect(surface, pygame, rect, (20, 28, 42), 0, 12)
    draw_rect(surface, pygame, rect, (70, 85, 105), 1, 12)
    draw_text(surface, font_med, "Game view: visible AI player moved by SSVEPformer commands", (x0 + 14, y0 + 10), (245, 245, 250))

    # Layout
    left_pad = 60
    right_pad = 60
    track_y = y0 + 108
    slot_y = y0 + 68
    track_left = x0 + left_pad
    track_right = x0 + w - right_pad
    slot_gap = (track_right - track_left) / max(game.n_options - 1, 1)

    # Ground/path line
    pygame.draw.line(surface, (95, 110, 135), (int(track_left), int(track_y)), (int(track_right), int(track_y)), 6)

    # Draw option pads and target flag
    for i in range(game.n_options):
        cx = int(track_left + i * slot_gap)
        pad_rect = (cx - 48, slot_y - 18, 96, 42)
        pad_color = (44, 58, 78)
        if i == game.target_pos:
            pad_color = (135, 108, 36)
        draw_rect(surface, pygame, pad_rect, pad_color, 0, 10)
        draw_rect(surface, pygame, pad_rect, (115, 130, 150), 1, 10)
        draw_text_center(surface, font_small, f"OPT {i+1}", pad_rect, (245, 245, 245))
        if i == game.target_pos:
            # Target flag above the option
            pygame.draw.line(surface, (255, 230, 110), (cx, slot_y - 48), (cx, slot_y - 20), 3)
            pygame.draw.polygon(surface, (255, 215, 80), [(cx, slot_y - 48), (cx + 34, slot_y - 39), (cx, slot_y - 30)])
            draw_text(surface, font_small, "TARGET", (cx - 27, slot_y - 68), (255, 235, 140))

    # Coordinates for true and AI player
    ai_x = int(track_left + game.ai_pos * slot_gap)
    true_x = int(track_left + game.true_pos * slot_gap)

    # TRUE / intended ghost marker, intentionally smaller and translucent-like
    pygame.draw.circle(surface, (70, 170, 120), (true_x, track_y + 36), 13, 2)
    pygame.draw.line(surface, (70, 170, 120), (true_x, track_y + 49), (true_x, track_y + 76), 2)
    pygame.draw.line(surface, (70, 170, 120), (true_x - 16, track_y + 60), (true_x + 16, track_y + 60), 2)
    pygame.draw.line(surface, (70, 170, 120), (true_x, track_y + 76), (true_x - 13, track_y + 98), 2)
    pygame.draw.line(surface, (70, 170, 120), (true_x, track_y + 76), (true_x + 13, track_y + 98), 2)
    draw_text(surface, font_small, "TRUE", (true_x - 20, track_y + 102), (120, 235, 165))

    # Large visible AI humanoid avatar
    # Head
    pygame.draw.circle(surface, (255, 120, 110), (ai_x, track_y - 18), 18)
    # Body
    pygame.draw.line(surface, (255, 120, 110), (ai_x, track_y), (ai_x, track_y + 48), 6)
    # Arms
    pygame.draw.line(surface, (255, 120, 110), (ai_x - 28, track_y + 18), (ai_x + 28, track_y + 18), 5)
    # Legs
    pygame.draw.line(surface, (255, 120, 110), (ai_x, track_y + 48), (ai_x - 24, track_y + 82), 5)
    pygame.draw.line(surface, (255, 120, 110), (ai_x, track_y + 48), (ai_x + 24, track_y + 82), 5)
    # Emphasize current position under the avatar
    pygame.draw.circle(surface, (255, 190, 150), (ai_x, track_y + 88), 8)
    draw_text(surface, font_med, "AI PLAYER", (ai_x - 54, track_y + 96), (255, 170, 160))

    # Command explanation panel on the right side
    c = str(command_sent).upper()
    if c == "LEFT":
        action_text = "MOVE LEFT"
        action_color = (120, 190, 255)
        arrow = "<===="
    elif c == "RIGHT":
        action_text = "MOVE RIGHT"
        action_color = (120, 190, 255)
        arrow = "====>"
    elif c == "STOP":
        action_text = "STOP / HOLD"
        action_color = (255, 215, 100)
        arrow = "HOLD"
    elif c == "CONFIRM":
        action_text = "CONFIRM OPTION"
        action_color = (120, 235, 150)
        arrow = "SELECT"
    elif c == "CANCEL":
        action_text = "CANCEL / RESET"
        action_color = (255, 150, 120)
        arrow = "RESET"
    elif c == "NO_COMMAND":
        action_text = "NO_COMMAND"
        action_color = (185, 200, 220)
        arrow = "NO ACTION"
    else:
        action_text = c
        action_color = (230, 230, 230)
        arrow = c

    info_x = x0 + w - 360
    info_rect = (info_x, y0 + 50, 325, h - 70)
    draw_rect(surface, pygame, info_rect, (30, 40, 58), 0, 12)
    draw_rect(surface, pygame, info_rect, action_color, 2, 12)
    draw_text(surface, font_small, "Command sent to game:", (info_x + 18, y0 + 64), (205, 215, 230))
    draw_text(surface, font_med, action_text, (info_x + 18, y0 + 92), action_color)
    draw_text(surface, font_med, arrow, (info_x + 18, y0 + 124), action_color)
    draw_text(surface, font_small, f"AI successes: {game.ai_successes}", (info_x + 18, y0 + 158), (220, 230, 240))
    draw_text(surface, font_small, f"False confirms: {game.ai_false_confirms}", (info_x + 18, y0 + 180), (220, 230, 240))

    # Legend
    legend_y = y0 + h - 24
    draw_text(surface, font_small, "LEFT/RIGHT move the AI player | STOP and NO_COMMAND hold | CONFIRM selects target | TRUE marker shows intended movement", (x0 + 14, legend_y), (185, 200, 218))


def draw_recent_log(surface, font_small, rows: List[str], pos: Tuple[int, int], max_rows: int = 8):
    x, y = pos
    draw_text(surface, font_small, "Recent EEG trial commands", (x, y), (220, 225, 235))
    y += 22
    for row in rows[-max_rows:][::-1]:
        draw_text(surface, font_small, row[:92], (x, y), (180, 195, 210))
        y += 19


def safe_float_from_label(label: str) -> Optional[float]:
    try:
        return float(label)
    except Exception:
        return None


def select_display_channels(n_channels: int, requested: Optional[str], n_display: int) -> List[int]:
    if requested:
        out = []
        for token in requested.split(","):
            token = token.strip()
            if not token:
                continue
            try:
                idx = int(token)
                if 0 <= idx < n_channels:
                    out.append(idx)
            except ValueError:
                pass
        if out:
            return out[:n_display]
    # Pick evenly spaced channels so MAMEM1's 256 channels are not only the first few.
    if n_channels <= n_display:
        return list(range(n_channels))
    return sorted(np.unique(np.linspace(0, n_channels - 1, n_display, dtype=int)).tolist())


# -----------------------------
# Main simulator
# -----------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Game-like SSVEPformer simulator with EEG signal display.")
    parser.add_argument("--input_npz", type=str, default="ssvep_processed/ssvep_dataset_raw_trials.npz")
    parser.add_argument("--metadata", type=str, default="ssvep_processed/ssvep_trial_metadata.csv")
    parser.add_argument("--model_dir", type=str, default="results/ssvepformer_paperlike")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional explicit checkpoint path.")
    parser.add_argument("--output_dir", type=str, default="results/ssvepformer_game_signal_simulator")
    parser.add_argument("--split", choices=["test", "validation", "train", "all"], default="test")
    parser.add_argument("--subject", type=str, default=None, help="Optional subject filter, matched as string.")
    parser.add_argument("--max_trials", type=int, default=200)
    parser.add_argument("--threshold", type=float, default=None, help="Confidence threshold; below it sends NO_COMMAND.")
    parser.add_argument("--delay", type=float, default=2.5, help="Seconds between trials during autoplay.")
    parser.add_argument("--start_paused", action="store_true")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--width", type=int, default=1500)
    parser.add_argument("--height", type=int, default=960)
    parser.add_argument("--n_display_channels", type=int, default=6)
    parser.add_argument("--display_channels", type=str, default=None, help="Comma-separated channel indices to display, e.g. 0,1,2,3,4,5")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle replay order.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--print_commands", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    pygame = init_pygame()
    pygame.init()
    pygame.display.set_caption("Offline SSVEPformer EEG Command Replay Simulator")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model_dir = Path(args.model_dir)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else model_dir / "ssvepformer_paperlike_best_checkpoint.pt"
    td_stats_path = model_dir / "time_domain_standardization_stats.npz"
    sp_stats_path = model_dir / "spectral_standardization_stats.npz"

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path}")
    if not td_stats_path.exists():
        raise FileNotFoundError(f"Missing time-domain standardization stats: {td_stats_path}")
    if not sp_stats_path.exists():
        raise FileNotFoundError(f"Missing spectral standardization stats: {sp_stats_path}")

    # Device
    if args.device == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device_str = args.device
    if device_str == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU.")
        device_str = "cpu"
    device = torch.device(device_str)

    # Load data
    X, y, labels, commands_arr, sfreq, meta, id_to_label_npz, id_to_command_npz = load_raw_data(Path(args.input_npz), Path(args.metadata))
    n_trials, n_channels, n_times = X.shape

    # Load checkpoint and model args
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_args = ckpt.get("args", {})
    id_to_label = {int(k): str(v) for k, v in ckpt.get("id_to_label", id_to_label_npz).items()}
    id_to_command = {int(k): str(v) for k, v in ckpt.get("id_to_command", id_to_command_npz).items()}
    n_classes = int(ckpt.get("n_classes", len(np.unique(y))))
    command_names = [id_to_command.get(i, f"CLASS_{i}") for i in range(n_classes)]
    label_names = [id_to_label.get(i, str(i)) for i in range(n_classes)]

    input_channels = int(ckpt["input_channels"])
    n_freq_bins = int(ckpt["n_freq_bins"])
    model = SSVEPformerPaperLike(
        input_channels=input_channels,
        n_freq_bins=n_freq_bins,
        n_classes=n_classes,
        n_subencoders=int(model_args.get("n_subencoders", ckpt.get("n_subencoders", 2))),
        kernel_size=int(model_args.get("kernel_size", ckpt.get("kernel_size", 31))),
        dropout=float(model_args.get("dropout", ckpt.get("dropout", 0.30))),
        hidden_multiplier=int(model_args.get("hidden_multiplier", ckpt.get("hidden_multiplier", 6))),
    )
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.to(device)
    model.eval()

    # Load preprocessing stats
    td_stats = np.load(td_stats_path)
    td_mean = td_stats["mean"].astype(np.float32)
    td_std = td_stats["std"].astype(np.float32)
    sp_stats = np.load(sp_stats_path)
    sp_mean = sp_stats["mean"].astype(np.float32)
    sp_std = sp_stats["std"].astype(np.float32)

    fft_fmin = float(model_args.get("fft_fmin", 5.0))
    fft_fmax = float(model_args.get("fft_fmax", 50.0))
    spectrum_mode = str(model_args.get("spectrum_mode", "logmag"))

    # Build replay indices
    indices = load_split_indices(model_dir, meta, args.split)
    # Optional subject filter
    if args.subject is not None and "subject" in meta.columns:
        sub_mask = meta.iloc[indices]["subject"].astype(str).values == str(args.subject)
        indices = indices[sub_mask]
    indices = np.array([int(i) for i in indices if 0 <= int(i) < n_trials], dtype=int)
    if len(indices) == 0:
        raise ValueError("No replay trials selected. Check --split and --subject.")
    if args.shuffle:
        rng = np.random.default_rng(args.seed)
        rng.shuffle(indices)
    if args.max_trials and args.max_trials > 0:
        indices = indices[: args.max_trials]

    display_ch = select_display_channels(n_channels, args.display_channels, args.n_display_channels)

    # Prepare window/fonts
    screen = pygame.display.set_mode((args.width, args.height))
    clock = pygame.time.Clock()
    font_title = pygame.font.SysFont("Arial", 32, bold=True)
    font_big = pygame.font.SysFont("Arial", 46, bold=True)
    font_med = pygame.font.SysFont("Arial", 22, bold=True)
    font_small = pygame.font.SysFont("Arial", 17)

    game = AssistiveMenuGame(n_options=max(5, len(command_names)), seed=args.seed)
    paused = bool(args.start_paused)
    trial_ptr = 0
    last_step_time = 0.0
    recent_rows: List[str] = []
    log_rows: List[Dict] = []

    current = {
        "trial_index": None,
        "raw_trial": np.zeros((n_channels, n_times), dtype=np.float32),
        "std_trial": np.zeros((n_channels, n_times), dtype=np.float32),
        "probs": np.zeros(n_classes, dtype=np.float32),
        "true_id": 0,
        "pred_id": 0,
        "true_label": "",
        "pred_label": "",
        "true_command": "",
        "raw_pred_command": "",
        "sent_command": "",
        "confidence": 0.0,
        "correct": False,
        "event": "",
    }

    def infer_and_step(trial_index: int):
        nonlocal current
        raw = X[trial_index].astype(np.float32)
        true_id = int(y[trial_index])
        true_label = id_to_label.get(true_id, str(labels[trial_index] if len(labels) > trial_index else true_id))
        true_command = id_to_command.get(true_id, str(commands_arr[trial_index] if commands_arr is not None else f"CLASS_{true_id}"))

        std_trial = ((raw[None, :, :] - td_mean) / td_std)[0].astype(np.float32)
        spectral, selected_freqs = compute_single_spectral_map(std_trial, sfreq, fft_fmin, fft_fmax, spectrum_mode)
        spectral = ((spectral[None, :, :] - sp_mean) / sp_std).astype(np.float32)
        xb = torch.as_tensor(spectral, dtype=torch.float32, device=device)
        with torch.no_grad():
            logits = model(xb)
            probs = torch.softmax(logits, dim=1).detach().cpu().numpy()[0]
        pred_id = int(np.argmax(probs))
        conf = float(probs[pred_id])
        pred_label = id_to_label.get(pred_id, str(pred_id))
        raw_pred_command = id_to_command.get(pred_id, f"CLASS_{pred_id}")
        sent_command = raw_pred_command
        if args.threshold is not None and conf < float(args.threshold):
            sent_command = "NO_COMMAND"
        state = game.step(true_command=true_command, sent_command=sent_command)
        correct = int(pred_id == true_id and sent_command != "NO_COMMAND")
        rejected = int(sent_command == "NO_COMMAND")

        row = {
            "replay_step": len(log_rows),
            "trial_index": int(trial_index),
            "true_label_id": true_id,
            "predicted_label_id": pred_id,
            "true_label": true_label,
            "predicted_label": pred_label,
            "true_command": true_command,
            "raw_predicted_command": raw_pred_command,
            "sent_command": sent_command,
            "confidence": conf,
            "correct_raw_prediction": int(pred_id == true_id),
            "accepted_correct_command": correct,
            "rejected": rejected,
            "event": state["event"],
            "ai_pos": int(state["ai_pos"]),
            "true_pos": int(state["true_pos"]),
            "target_pos": int(state["target_pos"]),
        }
        for k, p in enumerate(probs):
            row[f"prob_{k}_{command_names[k]}"] = float(p)
        log_rows.append(row)

        status = "NO_COMMAND" if rejected else ("OK" if pred_id == true_id else "WRONG")
        recent = (
            f"#{len(log_rows):03d} trial {trial_index} | true={true_command:<7s} "
            f"pred={raw_pred_command:<7s} sent={sent_command:<10s} conf={conf:.3f} | {status}"
        )
        recent_rows.append(recent)
        if args.print_commands:
            print(recent)

        current = {
            "trial_index": int(trial_index),
            "raw_trial": raw,
            "std_trial": std_trial,
            "probs": probs,
            "true_id": true_id,
            "pred_id": pred_id,
            "true_label": true_label,
            "pred_label": pred_label,
            "true_command": true_command,
            "raw_pred_command": raw_pred_command,
            "sent_command": sent_command,
            "confidence": conf,
            "correct": bool(pred_id == true_id),
            "event": state["event"],
        }

    def save_outputs(final_screenshot: bool = False):
        if log_rows:
            df = pd.DataFrame(log_rows)
            df.to_csv(out_dir / "ssvepformer_game_signal_trial_log.csv", index=False)
            summary = {
                "model_dir": str(model_dir),
                "checkpoint": str(checkpoint_path),
                "n_replayed_trials": int(len(df)),
                "threshold": None if args.threshold is None else float(args.threshold),
                "raw_prediction_accuracy": float(df["correct_raw_prediction"].mean()),
                "coverage": float(1.0 - df["rejected"].mean()),
                "rejection_rate": float(df["rejected"].mean()),
                "accepted_command_accuracy": float(df.loc[df["rejected"] == 0, "accepted_correct_command"].mean()) if (df["rejected"] == 0).any() else float("nan"),
                "mean_confidence": float(df["confidence"].mean()),
                "ai_successes": int(game.ai_successes),
                "ai_false_confirms": int(game.ai_false_confirms),
                "no_commands": int(game.no_commands),
                "cancels": int(game.cancels),
                "commands": command_names,
                "display_channels": display_ch,
                "note": "Offline replay. Each held-out SSVEP EEG trial is processed by SSVEPformer and converted into a simulated assistive command.",
            }
            with open(out_dir / "ssvepformer_game_signal_summary.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2, ensure_ascii=False)
            with open(out_dir / "ssvepformer_game_signal_summary.txt", "w", encoding="utf-8") as f:
                f.write("SSVEPformer game signal simulator summary\n")
                f.write("=========================================\n\n")
                for k, v in summary.items():
                    f.write(f"{k}: {v}\n")
        if final_screenshot:
            pygame.image.save(screen, str(out_dir / "final_dashboard_frame.png"))

    print("=" * 90)
    print("SSVEPformer game signal simulator")
    print("=" * 90)
    print(f"Raw EEG data       : {args.input_npz}")
    print(f"Model checkpoint   : {checkpoint_path}")
    print(f"Replay split       : {args.split}")
    print(f"Replay trials      : {len(indices)}")
    print(f"EEG shape          : {X.shape} (trials, channels, samples)")
    print(f"Sampling rate      : {sfreq:.2f} Hz")
    print(f"FFT range/model    : {fft_fmin:.2f}-{fft_fmax:.2f} Hz, {spectrum_mode}")
    print(f"Commands           : {command_names}")
    print(f"Threshold          : {args.threshold}")
    print(f"Device             : {device}")
    if device.type == "cuda":
        print(f"GPU                : {torch.cuda.get_device_name(0)}")
    print("Controls: SPACE pause/play | N next trial | +/- speed | S screenshot | ESC/Q quit")
    print("=" * 90)

    # Infer first trial immediately so screen is informative.
    infer_and_step(int(indices[trial_ptr]))
    trial_ptr += 1
    last_step_time = time.time()

    running = True
    while running:
        now = time.time()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key in {pygame.K_ESCAPE, pygame.K_q}:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_n:
                    if trial_ptr < len(indices):
                        infer_and_step(int(indices[trial_ptr]))
                        trial_ptr += 1
                        last_step_time = now
                elif event.key in {pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS}:
                    args.delay = max(0.2, float(args.delay) * 0.75)
                elif event.key in {pygame.K_MINUS, pygame.K_KP_MINUS}:
                    args.delay = min(10.0, float(args.delay) * 1.25)
                elif event.key == pygame.K_s:
                    pygame.image.save(screen, str(out_dir / f"dashboard_frame_{int(time.time())}.png"))

        if not paused and trial_ptr < len(indices) and (now - last_step_time) >= float(args.delay):
            infer_and_step(int(indices[trial_ptr]))
            trial_ptr += 1
            last_step_time = now

        if trial_ptr >= len(indices):
            paused = True

        # Draw dashboard
        screen.fill((10, 14, 24))
        W, H = args.width, args.height
        draw_text(screen, font_title, "Offline SSVEPformer EEG Command Replay", (24, 16), (250, 250, 255))
        subtitle = "Held-out SSVEP EEG trial → model inference → predicted frequency/class → assistive command"
        draw_text(screen, font_small, subtitle, (26, 54), (180, 195, 210))
        state_txt = "PAUSED" if paused else "AUTOPLAY"
        draw_text(screen, font_med, f"{state_txt} | step {len(log_rows)}/{len(indices)} | delay {args.delay:.2f}s | threshold {args.threshold}", (W - 560, 22), (255, 225, 140))

        # Command panel
        panel_rect = (24, 84, W - 48, 120)
        draw_rect(screen, pygame, panel_rect, (20, 28, 42), 0, 12)
        draw_rect(screen, pygame, panel_rect, (78, 93, 115), 1, 12)
        sent = current["sent_command"] or ""
        true_cmd = current["true_command"] or ""
        pred_cmd = current["raw_pred_command"] or ""
        conf = float(current["confidence"] or 0.0)
        sent_color = (255, 220, 100) if sent != "NO_COMMAND" else (170, 190, 210)
        draw_text(screen, font_med, "AI COMMAND SENT TO INTERFACE", (44, 100), (185, 200, 218))
        draw_text(screen, font_big, command_icon(sent), (44, 128), sent_color)
        draw_text(screen, font_med, f"True intended: {command_icon(true_cmd)}", (560, 108), (100, 235, 155))
        draw_text(screen, font_med, f"Raw model prediction: {command_icon(pred_cmd)}", (560, 138), (255, 150, 150))
        draw_text(screen, font_med, f"Confidence: {conf:.3f}", (560, 168), (220, 225, 235))
        trial_info = f"Trial index: {current['trial_index']} | true freq: {current['true_label']} Hz | pred freq: {current['pred_label']} Hz | event: {current['event']}"
        draw_text(screen, font_small, trial_info, (990, 136), (185, 200, 218))

        # EEG signal and spectrum panels
        eeg_rect = (24, 222, int(W * 0.62), 305)
        spec_rect = (24, 545, int(W * 0.62), 185)
        prob_rect = (int(W * 0.64), 222, W - int(W * 0.64) - 24, 305)
        log_pos = (int(W * 0.64) + 10, 552)
        draw_eeg_waveforms(screen, pygame, eeg_rect, current["raw_trial"], sfreq, display_ch, font_small)
        true_freq = safe_float_from_label(str(current["true_label"]))
        pred_freq = safe_float_from_label(str(current["pred_label"]))
        draw_spectrum(screen, pygame, spec_rect, current["std_trial"], sfreq, true_freq, pred_freq, fft_fmin, fft_fmax, font_small)
        draw_probabilities(screen, pygame, prob_rect, current["probs"], command_names, font_small, font_med)
        draw_recent_log(screen, font_small, recent_rows, log_pos, max_rows=8)

        # Menu/game panel
        menu_rect = (24, 735, W - 48, 205)
        draw_menu(screen, pygame, menu_rect, game, sent, font_small, font_med)

        pygame.display.flip()
        clock.tick(30)

    save_outputs(final_screenshot=True)
    pygame.quit()

    print("\nSaved outputs:")
    print(f"- {out_dir / 'ssvepformer_game_signal_trial_log.csv'}")
    print(f"- {out_dir / 'ssvepformer_game_signal_summary.txt'}")
    print(f"- {out_dir / 'final_dashboard_frame.png'}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
