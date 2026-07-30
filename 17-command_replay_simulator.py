#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
17-command_replay_simulator.py

Offline assistive command replay simulation for 4-class Motor Imagery EEG decoding.

This script maps model predictions to high-level assistive commands:
    0 -> LEFT
    1 -> RIGHT
    2 -> STOP
    3 -> CONFIRM

Optionally, a confidence threshold maps uncertain predictions to:
    NO_COMMAND

The goal is not real-time control. The goal is to quantify how EEG decoding
errors would propagate into a simple downstream assistive command interface.

Typical usage:
    python 17-command_replay_simulator.py --predictions results/eegnet_baseline/predictions.csv

With a descriptive confidence threshold:
    python 17-command_replay_simulator.py --predictions results/eegnet_baseline/predictions.csv --threshold 0.70

With threshold sweep:
    python 17-command_replay_simulator.py --predictions results/eegnet_baseline/predictions.csv --sweep
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


CLASS_TO_COMMAND: Dict[int, str] = {
    0: "LEFT",
    1: "RIGHT",
    2: "STOP",
    3: "CONFIRM",
}
COMMAND_ORDER = ["LEFT", "RIGHT", "STOP", "CONFIRM", "NO_COMMAND"]
BASE_COMMANDS = ["LEFT", "RIGHT", "STOP", "CONFIRM"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Offline assistive command replay simulation from EEG classifier predictions."
    )
    parser.add_argument(
        "--predictions",
        type=str,
        default="results/eegnet_baseline/predictions.csv",
        help="Path to predictions.csv produced by a model script.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/command_replay_simulation",
        help="Directory where simulation outputs will be saved.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Confidence threshold for accepting a predicted command. "
            "Predictions below this value become NO_COMMAND. "
            "If omitted, no reject option is applied."
        ),
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Also compute a descriptive threshold sweep from 0.00 to 0.95.",
    )
    parser.add_argument(
        "--menu-size",
        type=int,
        default=9,
        help="Number of positions in the simple 1D replay interface.",
    )
    parser.add_argument(
        "--start-position",
        type=int,
        default=None,
        help="Initial position in the 1D replay interface. Default: center.",
    )
    parser.add_argument(
        "--max-plot-trials",
        type=int,
        default=250,
        help="Maximum number of trials shown in the trajectory replay plot.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional model name used in summaries. Default: inferred from predictions path.",
    )
    return parser.parse_args()


def normalize_colname(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def find_first_column(columns: Iterable[str], candidates: Iterable[str]) -> Optional[str]:
    normalized = {normalize_colname(c): c for c in columns}
    for cand in candidates:
        key = normalize_colname(cand)
        if key in normalized:
            return normalized[key]
    return None


def find_label_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """Infer true/predicted label columns from common prediction CSV formats."""
    true_candidates = [
        "true_label",
        "true_class",
        "y_true",
        "label",
        "labels",
        "target",
        "target_label",
        "actual",
        "actual_label",
        "ground_truth",
    ]
    pred_candidates = [
        "predicted_label",
        "predicted_class",
        "y_pred",
        "prediction",
        "pred",
        "pred_label",
        "pred_class",
        "estimated_label",
    ]

    true_col = find_first_column(df.columns, true_candidates)
    pred_col = find_first_column(df.columns, pred_candidates)

    if true_col is None or pred_col is None:
        msg = [
            "Could not infer true/predicted label columns from predictions CSV.",
            f"Available columns: {list(df.columns)}",
            "Expected examples: true_label/y_true/label and predicted_label/y_pred/pred.",
        ]
        raise ValueError("\n".join(msg))
    return true_col, pred_col


def find_confidence_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "confidence",
        "max_confidence",
        "max_probability",
        "max_prob",
        "predicted_probability",
        "predicted_prob",
        "probability",
        "prob",
        "score",
    ]
    return find_first_column(df.columns, candidates)


def find_probability_columns(df: pd.DataFrame) -> List[str]:
    """Find class probability columns in common formats and return them ordered 0..3."""
    cols = list(df.columns)
    normalized = {normalize_colname(c): c for c in cols}

    patterns = [
        ["prob_0", "prob_1", "prob_2", "prob_3"],
        ["proba_0", "proba_1", "proba_2", "proba_3"],
        ["p_0", "p_1", "p_2", "p_3"],
        ["class_0_prob", "class_1_prob", "class_2_prob", "class_3_prob"],
        ["prob_left", "prob_right", "prob_stop", "prob_confirm"],
        ["left_prob", "right_prob", "stop_prob", "confirm_prob"],
        ["probability_left", "probability_right", "probability_stop", "probability_confirm"],
    ]

    for pattern in patterns:
        if all(p in normalized for p in pattern):
            return [normalized[p] for p in pattern]

    # Fallback: columns that look like probabilities and end in 0/1/2/3.
    fallback = []
    for c in cols:
        n = normalize_colname(c)
        if ("prob" in n or "proba" in n or n.startswith("p_")) and n[-1:] in {"0", "1", "2", "3"}:
            fallback.append(c)
    if len(fallback) >= 4:
        def key_fn(c: str) -> int:
            digits = [ch for ch in normalize_colname(c) if ch.isdigit()]
            return int(digits[-1]) if digits else 999
        ordered = sorted(fallback, key=key_fn)[:4]
        if {key_fn(c) for c in ordered} == {0, 1, 2, 3}:
            return ordered

    return []


def coerce_label_to_int(series: pd.Series, colname: str) -> pd.Series:
    """Convert labels to 0..3 integers. Supports already numeric labels and command strings."""
    if pd.api.types.is_numeric_dtype(series):
        values = series.astype(int)
    else:
        command_to_class = {v: k for k, v in CLASS_TO_COMMAND.items()}
        cleaned = series.astype(str).str.strip().str.upper()
        mapped = cleaned.map(command_to_class)
        if mapped.isna().any():
            # Try numeric strings.
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.isna().any():
                bad_values = sorted(series[mapped.isna()].astype(str).unique().tolist())[:20]
                raise ValueError(
                    f"Column {colname!r} contains labels that cannot be mapped to 0..3 or commands. "
                    f"Examples: {bad_values}"
                )
            values = numeric.astype(int)
        else:
            values = mapped.astype(int)

    allowed = set(CLASS_TO_COMMAND.keys())
    observed = set(values.dropna().astype(int).unique().tolist())
    if not observed.issubset(allowed):
        raise ValueError(
            f"Column {colname!r} contains labels outside 0..3. Observed: {sorted(observed)}"
        )
    return values.astype(int)


def load_predictions(path: Path) -> Tuple[pd.DataFrame, Dict[str, object]]:
    df = pd.read_csv(path)
    true_col, pred_col = find_label_columns(df)
    confidence_col = find_confidence_column(df)
    prob_cols = find_probability_columns(df)

    y_true = coerce_label_to_int(df[true_col], true_col)
    y_pred = coerce_label_to_int(df[pred_col], pred_col)

    if confidence_col is not None:
        confidence = pd.to_numeric(df[confidence_col], errors="coerce")
    elif prob_cols:
        probs = df[prob_cols].apply(pd.to_numeric, errors="coerce")
        confidence = probs.max(axis=1)
    else:
        confidence = pd.Series(np.ones(len(df)), index=df.index, dtype=float)

    if confidence.isna().any():
        raise ValueError(
            f"Confidence contains NaN values. Column={confidence_col!r}, prob_cols={prob_cols!r}"
        )

    out = df.copy()
    out["true_label_int"] = y_true.values
    out["predicted_label_int"] = y_pred.values
    out["confidence"] = confidence.astype(float).values
    out["true_command"] = out["true_label_int"].map(CLASS_TO_COMMAND)
    out["predicted_command"] = out["predicted_label_int"].map(CLASS_TO_COMMAND)

    meta = {
        "n_rows": int(len(df)),
        "true_col": true_col,
        "pred_col": pred_col,
        "confidence_col": confidence_col,
        "probability_cols": prob_cols,
        "confidence_source": confidence_col if confidence_col is not None else ("probability_columns" if prob_cols else "not_available_assumed_1"),
    }
    return out, meta


def classify_error(true_cmd: str, exec_cmd: str, accepted: bool) -> str:
    if not accepted:
        return "safe_rejection"
    if true_cmd == exec_cmd:
        return "correct"
    if exec_cmd == "CONFIRM" and true_cmd != "CONFIRM":
        return "critical_false_confirm"
    if true_cmd == "STOP" and exec_cmd in {"LEFT", "RIGHT", "CONFIRM"}:
        return "critical_missed_stop"
    if true_cmd == "CONFIRM" and exec_cmd != "CONFIRM":
        return "missed_confirm"
    if {true_cmd, exec_cmd} == {"LEFT", "RIGHT"}:
        return "directional_reversal"
    return "other_wrong_command"


def apply_command_replay(df: pd.DataFrame, threshold: Optional[float]) -> pd.DataFrame:
    out = df.copy()
    if threshold is None:
        out["accepted"] = True
        out["executed_command"] = out["predicted_command"]
    else:
        out["accepted"] = out["confidence"] >= float(threshold)
        out["executed_command"] = np.where(out["accepted"], out["predicted_command"], "NO_COMMAND")

    out["correct_without_reject"] = out["true_command"] == out["predicted_command"]
    out["correct_executed"] = (out["accepted"]) & (out["true_command"] == out["executed_command"])
    out["wrong_executed"] = (out["accepted"]) & (out["true_command"] != out["executed_command"])
    out["rejected"] = ~out["accepted"]
    out["error_type"] = [
        classify_error(t, e, a) for t, e, a in zip(out["true_command"], out["executed_command"], out["accepted"])
    ]
    return out


def summarize_replay(log: pd.DataFrame, threshold: Optional[float]) -> pd.DataFrame:
    n = len(log)
    n_acc = int(log["accepted"].sum())
    n_rej = int((~log["accepted"]).sum())
    n_correct_no_reject = int(log["correct_without_reject"].sum())
    n_correct_executed = int(log["correct_executed"].sum())
    n_wrong_executed = int(log["wrong_executed"].sum())

    rejected_log = log[~log["accepted"]]
    rejected_would_have_been_wrong = int((~rejected_log["correct_without_reject"]).sum()) if n_rej else 0
    rejected_would_have_been_correct = int((rejected_log["correct_without_reject"]).sum()) if n_rej else 0

    accepted_accuracy = float(n_correct_executed / n_acc) if n_acc else np.nan
    coverage = float(n_acc / n) if n else np.nan
    rejection_rate = float(n_rej / n) if n else np.nan
    wrong_command_rate_total = float(n_wrong_executed / n) if n else np.nan
    wrong_command_rate_accepted = float(n_wrong_executed / n_acc) if n_acc else np.nan
    no_reject_accuracy = float(n_correct_no_reject / n) if n else np.nan
    rejected_would_have_been_accuracy = float(rejected_would_have_been_correct / n_rej) if n_rej else np.nan

    error_counts = log["error_type"].value_counts().to_dict()

    rows = [
        ("threshold", threshold if threshold is not None else "none"),
        ("n_trials", n),
        ("n_accepted", n_acc),
        ("n_rejected", n_rej),
        ("coverage", coverage),
        ("rejection_rate", rejection_rate),
        ("no_reject_accuracy", no_reject_accuracy),
        ("accepted_accuracy", accepted_accuracy),
        ("wrong_command_rate_total", wrong_command_rate_total),
        ("wrong_command_rate_accepted", wrong_command_rate_accepted),
        ("rejected_would_have_been_accuracy", rejected_would_have_been_accuracy),
        ("rejected_would_have_been_wrong", rejected_would_have_been_wrong),
        ("rejected_would_have_been_correct", rejected_would_have_been_correct),
        ("critical_false_confirm", int(error_counts.get("critical_false_confirm", 0))),
        ("critical_missed_stop", int(error_counts.get("critical_missed_stop", 0))),
        ("directional_reversal", int(error_counts.get("directional_reversal", 0))),
        ("missed_confirm", int(error_counts.get("missed_confirm", 0))),
        ("other_wrong_command", int(error_counts.get("other_wrong_command", 0))),
        ("safe_rejection", int(error_counts.get("safe_rejection", 0))),
    ]
    return pd.DataFrame(rows, columns=["metric", "value"])


def command_level_metrics(log: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cmd in BASE_COMMANDS:
        sub = log[log["true_command"] == cmd]
        n = len(sub)
        accepted = int(sub["accepted"].sum())
        rejected = int((~sub["accepted"]).sum())
        correct_no_reject = int(sub["correct_without_reject"].sum())
        correct_exec = int(sub["correct_executed"].sum())
        wrong_exec = int(sub["wrong_executed"].sum())
        rows.append(
            {
                "true_command": cmd,
                "n_trials": n,
                "accepted": accepted,
                "rejected": rejected,
                "coverage": accepted / n if n else np.nan,
                "no_reject_accuracy": correct_no_reject / n if n else np.nan,
                "accepted_accuracy": correct_exec / accepted if accepted else np.nan,
                "wrong_accepted_rate": wrong_exec / accepted if accepted else np.nan,
                "rejection_rate": rejected / n if n else np.nan,
                "mean_confidence": sub["confidence"].mean() if n else np.nan,
                "median_confidence": sub["confidence"].median() if n else np.nan,
            }
        )
    return pd.DataFrame(rows)


def make_confusion(log: pd.DataFrame) -> pd.DataFrame:
    cm = pd.crosstab(
        pd.Categorical(log["true_command"], categories=BASE_COMMANDS, ordered=True),
        pd.Categorical(log["executed_command"], categories=COMMAND_ORDER, ordered=True),
        rownames=["intended_command"],
        colnames=["executed_command"],
        dropna=False,
    )
    return cm


def save_confusion_plot(cm: pd.DataFrame, out_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(cm.values)
    ax.set_title(title)
    ax.set_xlabel("Executed command")
    ax.set_ylabel("Intended command")
    ax.set_xticks(np.arange(len(cm.columns)))
    ax.set_yticks(np.arange(len(cm.index)))
    ax.set_xticklabels(cm.columns, rotation=35, ha="right")
    ax.set_yticklabels(cm.index)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(int(cm.values[i, j])), ha="center", va="center")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def action_delta(command: str) -> int:
    if command == "LEFT":
        return -1
    if command == "RIGHT":
        return 1
    return 0


def simulate_trajectory(log: pd.DataFrame, menu_size: int, start_position: Optional[int]) -> pd.DataFrame:
    if menu_size < 3:
        raise ValueError("menu_size must be at least 3.")
    if start_position is None:
        start_position = menu_size // 2
    if not 0 <= start_position < menu_size:
        raise ValueError("start_position must be inside [0, menu_size - 1].")

    intended_pos = start_position
    executed_pos = start_position
    intended_confirm_count = 0
    executed_confirm_count = 0

    rows = []
    for i, row in log.reset_index(drop=True).iterrows():
        true_cmd = row["true_command"]
        exec_cmd = row["executed_command"]

        intended_pos = int(np.clip(intended_pos + action_delta(true_cmd), 0, menu_size - 1))
        executed_pos = int(np.clip(executed_pos + action_delta(exec_cmd), 0, menu_size - 1))

        if true_cmd == "CONFIRM":
            intended_confirm_count += 1
        if exec_cmd == "CONFIRM":
            executed_confirm_count += 1

        rows.append(
            {
                "trial": i,
                "true_command": true_cmd,
                "executed_command": exec_cmd,
                "confidence": row["confidence"],
                "accepted": bool(row["accepted"]),
                "intended_position": intended_pos,
                "executed_position": executed_pos,
                "position_error": executed_pos - intended_pos,
                "abs_position_error": abs(executed_pos - intended_pos),
                "intended_confirm_count": intended_confirm_count,
                "executed_confirm_count": executed_confirm_count,
                "confirm_count_error": executed_confirm_count - intended_confirm_count,
            }
        )

    return pd.DataFrame(rows)


def trajectory_metrics(traj: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    if len(traj) == 0:
        metrics = {}
    else:
        metrics = {
            "final_position_error": float(traj["position_error"].iloc[-1]),
            "mean_abs_position_error": float(traj["abs_position_error"].mean()),
            "max_abs_position_error": float(traj["abs_position_error"].max()),
            "final_confirm_count_error": float(traj["confirm_count_error"].iloc[-1]),
            "intended_confirm_count": int(traj["intended_confirm_count"].iloc[-1]),
            "executed_confirm_count": int(traj["executed_confirm_count"].iloc[-1]),
        }

    false_confirms = int(((log["executed_command"] == "CONFIRM") & (log["true_command"] != "CONFIRM")).sum())
    missed_confirms = int(((log["true_command"] == "CONFIRM") & (log["executed_command"] != "CONFIRM")).sum())
    stop_to_confirm = int(((log["true_command"] == "STOP") & (log["executed_command"] == "CONFIRM")).sum())
    stop_to_motion = int(((log["true_command"] == "STOP") & (log["executed_command"].isin(["LEFT", "RIGHT"]))).sum())

    metrics.update(
        {
            "false_confirm_count": false_confirms,
            "missed_confirm_count": missed_confirms,
            "stop_to_confirm_count": stop_to_confirm,
            "stop_to_motion_count": stop_to_motion,
        }
    )
    return pd.DataFrame(list(metrics.items()), columns=["metric", "value"])


def save_trajectory_plot(traj: pd.DataFrame, out_path: Path, max_trials: int) -> None:
    plot_df = traj.iloc[:max_trials].copy()
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(plot_df["trial"], plot_df["intended_position"], label="Intended replay")
    ax.plot(plot_df["trial"], plot_df["executed_position"], label="Executed replay")
    ax.set_title("Offline command replay trajectory")
    ax.set_xlabel("Trial")
    ax.set_ylabel("1D interface position")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def threshold_sweep(df: pd.DataFrame, thresholds: np.ndarray) -> pd.DataFrame:
    rows = []
    for thr in thresholds:
        log = apply_command_replay(df, float(thr))
        n = len(log)
        accepted = int(log["accepted"].sum())
        rejected = n - accepted
        correct_acc = int(log["correct_executed"].sum())
        wrong_acc = int(log["wrong_executed"].sum())
        rows.append(
            {
                "threshold": float(thr),
                "n_trials": n,
                "accepted": accepted,
                "rejected": rejected,
                "coverage": accepted / n if n else np.nan,
                "rejection_rate": rejected / n if n else np.nan,
                "accepted_accuracy": correct_acc / accepted if accepted else np.nan,
                "wrong_command_rate_total": wrong_acc / n if n else np.nan,
                "wrong_command_rate_accepted": wrong_acc / accepted if accepted else np.nan,
                "critical_false_confirm": int((log["error_type"] == "critical_false_confirm").sum()),
                "critical_missed_stop": int((log["error_type"] == "critical_missed_stop").sum()),
                "directional_reversal": int((log["error_type"] == "directional_reversal").sum()),
            }
        )
    return pd.DataFrame(rows)


def save_sweep_plot(sweep_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sweep_df["threshold"], sweep_df["coverage"], marker="o", label="Coverage")
    ax.plot(sweep_df["threshold"], sweep_df["accepted_accuracy"], marker="o", label="Accepted accuracy")
    ax.plot(sweep_df["threshold"], sweep_df["wrong_command_rate_total"], marker="o", label="Wrong command rate / total")
    ax.set_title("Confidence threshold sweep")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def infer_model_name(predictions_path: Path, explicit_name: Optional[str]) -> str:
    if explicit_name:
        return explicit_name
    parent = predictions_path.parent.name
    if parent:
        return parent
    return predictions_path.stem


def write_summary(
    out_path: Path,
    model_name: str,
    predictions_path: Path,
    load_meta: Dict[str, object],
    replay_summary: pd.DataFrame,
    command_metrics: pd.DataFrame,
    traj_metrics_df: pd.DataFrame,
    threshold: Optional[float],
) -> None:
    summary_map = {str(k): v for k, v in zip(replay_summary["metric"], replay_summary["value"])}
    traj_map = {str(k): v for k, v in zip(traj_metrics_df["metric"], traj_metrics_df["value"])}

    def fmt_metric(name: str, digits: int = 4) -> str:
        val = summary_map.get(name, "NA")
        try:
            return f"{float(val):.{digits}f}"
        except Exception:
            return str(val)

    lines = []
    lines.append("Offline Assistive Command Replay Simulation")
    lines.append("=" * 52)
    lines.append("")
    lines.append(f"Model/source: {model_name}")
    lines.append(f"Predictions file: {predictions_path}")
    lines.append(f"Threshold: {threshold if threshold is not None else 'none: all predictions accepted'}")
    lines.append("")
    lines.append("Column detection")
    lines.append("-" * 20)
    for k, v in load_meta.items():
        lines.append(f"{k}: {v}")
    lines.append("")
    lines.append("Command mapping")
    lines.append("-" * 20)
    for k, v in CLASS_TO_COMMAND.items():
        lines.append(f"{k} -> {v}")
    if threshold is not None:
        lines.append(f"confidence < {threshold:.3f} -> NO_COMMAND")
    lines.append("")
    lines.append("Global replay metrics")
    lines.append("-" * 20)
    lines.append(f"Trials: {summary_map.get('n_trials')}")
    lines.append(f"Accepted commands: {summary_map.get('n_accepted')}")
    lines.append(f"Rejected / NO_COMMAND: {summary_map.get('n_rejected')}")
    lines.append(f"Coverage: {fmt_metric('coverage')}")
    lines.append(f"Rejection rate: {fmt_metric('rejection_rate')}")
    lines.append(f"No-reject accuracy: {fmt_metric('no_reject_accuracy')}")
    lines.append(f"Accepted accuracy: {fmt_metric('accepted_accuracy')}")
    lines.append(f"Wrong command rate over all trials: {fmt_metric('wrong_command_rate_total')}")
    lines.append(f"Wrong command rate over accepted trials: {fmt_metric('wrong_command_rate_accepted')}")
    lines.append(f"Rejected trials would-have-been accuracy: {fmt_metric('rejected_would_have_been_accuracy')}")
    lines.append("")
    lines.append("Safety-oriented error counts")
    lines.append("-" * 20)
    for key in [
        "critical_false_confirm",
        "critical_missed_stop",
        "directional_reversal",
        "missed_confirm",
        "other_wrong_command",
        "safe_rejection",
    ]:
        lines.append(f"{key}: {summary_map.get(key)}")
    lines.append("")
    lines.append("Trajectory replay metrics")
    lines.append("-" * 20)
    for key, val in traj_map.items():
        lines.append(f"{key}: {val}")
    lines.append("")
    lines.append("Per-command metrics")
    lines.append("-" * 20)
    lines.append(command_metrics.to_string(index=False))
    lines.append("")
    lines.append("Interpretation note")
    lines.append("-" * 20)
    lines.append(
        "This is an offline replay based on recorded EEG trials and model predictions. "
        "It is not a real-time device-control experiment. The objective is to quantify "
        "how decoding errors and confidence-based rejection would affect a high-level "
        "assistive command interface."
    )

    out_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    predictions_path = Path(args.predictions)
    if not predictions_path.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_path}")

    model_name = infer_model_name(predictions_path, args.model_name)
    threshold_tag = "no_reject" if args.threshold is None else f"thr_{args.threshold:.3f}".replace(".", "p")
    out_dir = Path(args.output_dir) / f"{model_name}_{threshold_tag}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("Offline Assistive Command Replay Simulation")
    print("=" * 72)
    print(f"Predictions: {predictions_path}")
    print(f"Output dir : {out_dir}")
    print(f"Threshold  : {args.threshold if args.threshold is not None else 'none'}")

    df, load_meta = load_predictions(predictions_path)
    print("\nDetected columns:")
    for k, v in load_meta.items():
        print(f"  {k}: {v}")

    log = apply_command_replay(df, args.threshold)
    replay_summary = summarize_replay(log, args.threshold)
    cmd_metrics = command_level_metrics(log)
    cm = make_confusion(log)
    traj = simulate_trajectory(log, menu_size=args.menu_size, start_position=args.start_position)
    traj_metrics_df = trajectory_metrics(traj, log)

    log.to_csv(out_dir / "command_replay_trial_log.csv", index=False)
    replay_summary.to_csv(out_dir / "global_replay_metrics.csv", index=False)
    cmd_metrics.to_csv(out_dir / "command_level_metrics.csv", index=False)
    cm.to_csv(out_dir / "command_confusion_matrix.csv")
    traj.to_csv(out_dir / "trajectory_replay.csv", index=False)
    traj_metrics_df.to_csv(out_dir / "trajectory_replay_metrics.csv", index=False)

    save_confusion_plot(
        cm,
        out_dir / "command_confusion_matrix.png",
        title="Command replay confusion matrix",
    )
    save_trajectory_plot(
        traj,
        out_dir / "trajectory_replay.png",
        max_trials=args.max_plot_trials,
    )

    if args.sweep or args.threshold is None:
        thresholds = np.round(np.arange(0.0, 0.951, 0.025), 3)
        sweep_df = threshold_sweep(df, thresholds)
        sweep_df.to_csv(out_dir / "threshold_sweep.csv", index=False)
        save_sweep_plot(sweep_df, out_dir / "threshold_sweep.png")

    metadata = {
        "model_name": model_name,
        "predictions_path": str(predictions_path),
        "output_dir": str(out_dir),
        "threshold": args.threshold,
        "class_to_command": CLASS_TO_COMMAND,
        "load_meta": load_meta,
        "menu_size": args.menu_size,
        "start_position": args.start_position if args.start_position is not None else args.menu_size // 2,
    }
    (out_dir / "simulation_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    write_summary(
        out_dir / "simulation_summary.txt",
        model_name=model_name,
        predictions_path=predictions_path,
        load_meta=load_meta,
        replay_summary=replay_summary,
        command_metrics=cmd_metrics,
        traj_metrics_df=traj_metrics_df,
        threshold=args.threshold,
    )

    print("\nGlobal replay metrics:")
    print(replay_summary.to_string(index=False))

    print("\nPer-command metrics:")
    print(cmd_metrics.to_string(index=False))

    print("\nCommand confusion matrix:")
    print(cm.to_string())

    print("\nTrajectory metrics:")
    print(traj_metrics_df.to_string(index=False))

    print("\nSaved outputs:")
    for path in sorted(out_dir.glob("*")):
        print(f"  - {path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
