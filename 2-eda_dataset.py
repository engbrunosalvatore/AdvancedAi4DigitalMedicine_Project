# ======================================================================
# 2-BASIC EXPLORATORY DATA ANALYSIS FOR BCI COMPETITION IV-2a
# ======================================================================
# Project:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# Questo script esegue una exploratory data analysis di base sul dataset
# BCI Competition IV Dataset 2a, accessibile tramite MOABB come BNCI2014_001.
#
# Obiettivi:
# 1. verificare shape del dataset e metadata principali;
# 2. controllare distribuzione di classi, soggetti, sessioni e comandi;
# 3. salvare tabelle CSV riutilizzabili nel report;
# 4. generare figure base per class balance, session balance e subject balance;
# 5. visualizzare esempi di trial EEG su canali sensorimotori;
# 6. produrre statistiche semplici sul segnale.
#
# Nota metodologica:
# I dati caricati con MOABB MotorImagery sono epoche EEG del paradigma MI,
# non continuous raw EEG. Il paradigma viene esplicitato con n_classes=4,
# fmin=8 Hz e fmax=32 Hz, coerentemente con la pipeline di preprocessing
# principale del progetto.
#
# Output:
#   results/eda_basic/
#
# Uso:
#   python 2-eda_basic.py
# ======================================================================


from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery


# ----------------------------------------------------------------------
# CONFIGURAZIONE
# ----------------------------------------------------------------------

SFREQ = 250.0

# Parametri espliciti del paradigma MOABB usato anche nella pipeline.
MOABB_FMIN = 8.0
MOABB_FMAX = 32.0

OUTPUT_DIR = Path("results") / "eda_basic"

LABEL_TO_INT = {
    "left_hand": 0,
    "right_hand": 1,
    "feet": 2,
    "tongue": 3,
}

INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}

LABEL_TO_COMMAND = {
    "left_hand": "LEFT",
    "right_hand": "RIGHT",
    "feet": "STOP",
    "tongue": "CONFIRM",
}

CHANNEL_NAMES_2A = np.array([
    "Fz",
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
])

SENSORIMOTOR_CHANNELS = ["C3", "Cz", "C4", "CP3", "CP4"]


# ----------------------------------------------------------------------
# UTILITY
# ----------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def channel_name_to_index(channel_name: str) -> int:
    matches = np.where(CHANNEL_NAMES_2A == channel_name)[0]

    if len(matches) == 0:
        raise ValueError(
            f"Channel {channel_name} not found in CHANNEL_NAMES_2A."
        )

    return int(matches[0])


def save_table(df: pd.DataFrame, filename: str) -> None:
    df.to_csv(OUTPUT_DIR / filename, index=True)


# ----------------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------------

def load_data():
    """
    Load BNCI2014_001 through the MOABB MotorImagery paradigm.

    Returns
    -------
    X : np.ndarray
        EEG epochs with shape (n_trials, n_channels, n_samples).
    y : np.ndarray
        Text labels.
    df : pd.DataFrame
        Metadata with added label, label_id, and command columns.
    """

    print("Loading BNCI2014_001 with MOABB MotorImagery paradigm...")

    dataset = BNCI2014_001()

    paradigm = MotorImagery(
        n_classes=4,
        fmin=MOABB_FMIN,
        fmax=MOABB_FMAX,
    )

    X, y, metadata = paradigm.get_data(dataset=dataset)

    df = metadata.copy()
    df["label"] = y
    df["label_id"] = df["label"].map(LABEL_TO_INT)
    df["command"] = df["label"].map(LABEL_TO_COMMAND)

    if df["label_id"].isna().any():
        unknown = sorted(df.loc[df["label_id"].isna(), "label"].unique())
        raise ValueError(f"Unknown labels found: {unknown}")

    df["label_id"] = df["label_id"].astype(int)

    print("Dataset loaded successfully.")

    return X, y, df


# ----------------------------------------------------------------------
# BASIC INFO
# ----------------------------------------------------------------------

def print_basic_info(X: np.ndarray, y: np.ndarray, df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("BASIC DATASET INFORMATION")
    print("=" * 70)

    print("X shape:", X.shape)
    print("Number of trials:", X.shape[0])
    print("Number of channels:", X.shape[1])
    print("Number of samples per trial:", X.shape[2])
    print("Sampling frequency:", SFREQ)
    print("Epoch duration approximately:", X.shape[2] / SFREQ, "s")

    print("\nUnique labels:", sorted(df["label"].unique()))
    print("Unique commands:", sorted(df["command"].unique()))
    print("Subjects:", df["subject"].nunique())
    print("Sessions:", df["session"].nunique())
    print("Runs:", df["run"].nunique())

    print("\nTrials per class:")
    print(df["label"].value_counts().sort_index())

    print("\nTrials per command:")
    print(df["command"].value_counts().sort_index())

    print("\nTrials per session:")
    print(df["session"].value_counts().sort_index())

    print("\nTrials per subject:")
    print(df["subject"].value_counts().sort_index())

    print("\nTrials per subject and session:")
    print(pd.crosstab(df["subject"], df["session"]))

    print("\nTrials per class and session:")
    print(pd.crosstab(df["label"], df["session"]))


def save_basic_tables(df: pd.DataFrame) -> None:
    """
    Save count tables useful for the report.
    """

    class_counts = df["label"].value_counts().sort_index().to_frame("n_trials")
    command_counts = df["command"].value_counts().sort_index().to_frame("n_trials")
    session_counts = df["session"].value_counts().sort_index().to_frame("n_trials")
    subject_counts = df["subject"].value_counts().sort_index().to_frame("n_trials")

    class_session = pd.crosstab(df["label"], df["session"])
    command_session = pd.crosstab(df["command"], df["session"])
    subject_session = pd.crosstab(df["subject"], df["session"])
    class_subject = pd.crosstab(df["label"], df["subject"])

    save_table(class_counts, "class_counts.csv")
    save_table(command_counts, "command_counts.csv")
    save_table(session_counts, "session_counts.csv")
    save_table(subject_counts, "subject_counts.csv")
    save_table(class_session, "class_session_table.csv")
    save_table(command_session, "command_session_table.csv")
    save_table(subject_session, "subject_session_table.csv")
    save_table(class_subject, "class_subject_table.csv")

    overview = pd.DataFrame([{
        "n_trials": len(df),
        "n_subjects": df["subject"].nunique(),
        "n_sessions": df["session"].nunique(),
        "n_runs": df["run"].nunique(),
        "n_classes": df["label"].nunique(),
        "n_commands": df["command"].nunique(),
        "sfreq": SFREQ,
        "moabb_fmin": MOABB_FMIN,
        "moabb_fmax": MOABB_FMAX,
    }])

    overview.to_csv(OUTPUT_DIR / "dataset_overview.csv", index=False)


# ----------------------------------------------------------------------
# SIGNAL STATISTICS
# ----------------------------------------------------------------------

def compute_signal_statistics(X: np.ndarray, y: np.ndarray, df: pd.DataFrame) -> None:
    """
    Compute global and class-wise signal statistics.
    """

    print("\n" + "=" * 70)
    print("SIGNAL STATISTICS")
    print("=" * 70)

    global_stats = {
        "group": "global",
        "label": "all",
        "command": "all",
        "mean": float(X.mean()),
        "std": float(X.std()),
        "min": float(X.min()),
        "max": float(X.max()),
        "median_abs": float(np.median(np.abs(X))),
        "mean_abs": float(np.mean(np.abs(X))),
        "rms": float(np.sqrt(np.mean(X ** 2))),
    }

    print(f"Global mean: {global_stats['mean']:.6f}")
    print(f"Global std:  {global_stats['std']:.6f}")
    print(f"Global min:  {global_stats['min']:.6f}")
    print(f"Global max:  {global_stats['max']:.6f}")

    rows = [global_stats]

    for label in sorted(df["label"].unique()):
        mask = df["label"].values == label
        X_label = X[mask]
        command = LABEL_TO_COMMAND[label]

        stats = {
            "group": "class",
            "label": label,
            "command": command,
            "mean": float(X_label.mean()),
            "std": float(X_label.std()),
            "min": float(X_label.min()),
            "max": float(X_label.max()),
            "median_abs": float(np.median(np.abs(X_label))),
            "mean_abs": float(np.mean(np.abs(X_label))),
            "rms": float(np.sqrt(np.mean(X_label ** 2))),
        }

        rows.append(stats)

        print(f"\nLabel: {label} -> {command}")
        print(f"  Mean:       {stats['mean']:.6f}")
        print(f"  Std:        {stats['std']:.6f}")
        print(f"  Min:        {stats['min']:.6f}")
        print(f"  Max:        {stats['max']:.6f}")
        print(f"  Mean abs:   {stats['mean_abs']:.6f}")
        print(f"  RMS:        {stats['rms']:.6f}")

    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(OUTPUT_DIR / "signal_statistics.csv", index=False)


def compute_trial_amplitude_summary(X: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute simple trial-level amplitude summaries.
    """

    amp_df = pd.DataFrame({
        "subject": df["subject"].values,
        "session": df["session"].astype(str).values,
        "run": df["run"].astype(str).values,
        "label": df["label"].values,
        "command": df["command"].values,
        "mean_abs_amplitude": np.mean(np.abs(X), axis=(1, 2)),
        "rms_amplitude": np.sqrt(np.mean(X ** 2, axis=(1, 2))),
        "std_amplitude": np.std(X, axis=(1, 2)),
    })

    amp_df.to_csv(OUTPUT_DIR / "trial_amplitude_summary.csv", index=False)

    return amp_df


# ----------------------------------------------------------------------
# PLOTS: DISTRIBUTIONS
# ----------------------------------------------------------------------

def plot_distributions(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    # Class distribution.
    plt.figure(figsize=(8, 5))
    order = sorted(df["label"].unique())
    sns.countplot(data=df, x="label", order=order)
    plt.title("Distribution of Motor Imagery Classes")
    plt.xlabel("MI class")
    plt.ylabel("Number of trials")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=300)
    plt.close()

    # Command distribution.
    plt.figure(figsize=(8, 5))
    command_order = ["LEFT", "RIGHT", "STOP", "CONFIRM"]
    sns.countplot(data=df, x="command", order=command_order)
    plt.title("Distribution of Assistive Commands")
    plt.xlabel("Assistive command")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "command_distribution.png", dpi=300)
    plt.close()

    # Session distribution.
    plt.figure(figsize=(6, 4))
    session_order = sorted(df["session"].astype(str).unique())
    sns.countplot(data=df, x="session", order=session_order)
    plt.title("Distribution of Sessions")
    plt.xlabel("Session")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "session_distribution.png", dpi=300)
    plt.close()

    # Subject distribution.
    plt.figure(figsize=(10, 5))
    subject_order = sorted(df["subject"].unique())
    sns.countplot(data=df, x="subject", order=subject_order)
    plt.title("Trials per Subject")
    plt.xlabel("Subject")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "subject_distribution.png", dpi=300)
    plt.close()

    # Class x session.
    class_session = pd.crosstab(df["label"], df["session"])
    plt.figure(figsize=(7, 5))
    sns.heatmap(class_session, annot=True, fmt="d", cmap="Blues")
    plt.title("Class vs Session")
    plt.xlabel("Session")
    plt.ylabel("MI class")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_vs_session_heatmap.png", dpi=300)
    plt.close()

    # Command x session.
    command_session = pd.crosstab(df["command"], df["session"])
    plt.figure(figsize=(7, 5))
    sns.heatmap(command_session, annot=True, fmt="d", cmap="Blues")
    plt.title("Command vs Session")
    plt.xlabel("Session")
    plt.ylabel("Assistive command")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "command_vs_session_heatmap.png", dpi=300)
    plt.close()

    # Subject x session.
    subject_session = pd.crosstab(df["subject"], df["session"])
    plt.figure(figsize=(7, 6))
    sns.heatmap(subject_session, annot=True, fmt="d", cmap="Greens")
    plt.title("Subject vs Session")
    plt.xlabel("Session")
    plt.ylabel("Subject")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "subject_vs_session_heatmap.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# PLOTS: SIGNAL VISUALIZATION
# ----------------------------------------------------------------------

def plot_example_trials(
    X: np.ndarray,
    df: pd.DataFrame,
    channel_names: list[str] | None = None,
    n_examples: int = 1,
) -> None:
    """
    Plot example trials for each class using sensorimotor channels.
    """

    if channel_names is None:
        channel_names = SENSORIMOTOR_CHANNELS

    ch_indices = [channel_name_to_index(ch) for ch in channel_names]
    time = np.arange(X.shape[2]) / SFREQ

    for label in sorted(df["label"].unique()):
        label_indices = np.where(df["label"].values == label)[0][:n_examples]
        command = LABEL_TO_COMMAND[label]

        for example_idx, trial_idx in enumerate(label_indices):
            trial = X[trial_idx]

            selected = trial[ch_indices, :]
            offset = max(float(np.std(selected)) * 6.0, 1e-12)

            plt.figure(figsize=(12, 7))

            for plot_idx, ch_idx in enumerate(ch_indices):
                ch_name = CHANNEL_NAMES_2A[ch_idx]
                plt.plot(
                    time,
                    trial[ch_idx] + plot_idx * offset,
                    label=ch_name,
                )

            plt.title(f"Example EEG Trial - {label} -> {command}")
            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude with vertical offset")
            plt.legend(loc="upper right")
            plt.tight_layout()
            plt.savefig(
                OUTPUT_DIR / f"example_trial_{label}_{command}_{example_idx}.png",
                dpi=300,
            )
            plt.close()


def plot_mean_signal_per_class(
    X: np.ndarray,
    df: pd.DataFrame,
    channel_name: str,
) -> None:
    """
    Plot class-wise average time-domain signal for one channel.
    """

    channel_idx = channel_name_to_index(channel_name)
    time = np.arange(X.shape[2]) / SFREQ

    plt.figure(figsize=(10, 6))

    for label in sorted(df["label"].unique()):
        mask = df["label"].values == label
        mean_signal = X[mask, channel_idx, :].mean(axis=0)
        command = LABEL_TO_COMMAND[label]
        plt.plot(time, mean_signal, label=f"{label} -> {command}")

    plt.title(f"Mean Signal by Class - Channel {channel_name}")
    plt.xlabel("Time (s)")
    plt.ylabel("Mean amplitude")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / f"mean_signal_by_class_{channel_name}.png", dpi=300)
    plt.close()


def plot_trial_amplitude_boxplots(amp_df: pd.DataFrame) -> None:
    """
    Plot trial-level amplitude summaries by class and command.
    """

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=amp_df, x="label", y="mean_abs_amplitude")
    plt.title("Mean Absolute Amplitude per Trial by MI Class")
    plt.xlabel("MI class")
    plt.ylabel("Mean absolute amplitude")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mean_abs_amplitude_boxplot_by_class.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=amp_df, x="command", y="mean_abs_amplitude")
    plt.title("Mean Absolute Amplitude per Trial by Assistive Command")
    plt.xlabel("Assistive command")
    plt.ylabel("Mean absolute amplitude")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mean_abs_amplitude_boxplot_by_command.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=amp_df, x="label", y="rms_amplitude")
    plt.title("RMS Amplitude per Trial by MI Class")
    plt.xlabel("MI class")
    plt.ylabel("RMS amplitude")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "rms_amplitude_boxplot_by_class.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main() -> None:
    ensure_dir(OUTPUT_DIR)

    X, y, df = load_data()

    if X.shape[1] != len(CHANNEL_NAMES_2A):
        raise ValueError(
            f"Expected {len(CHANNEL_NAMES_2A)} EEG channels, "
            f"but got {X.shape[1]}."
        )

    print_basic_info(X, y, df)
    save_basic_tables(df)

    compute_signal_statistics(X, y, df)
    amp_df = compute_trial_amplitude_summary(X, df)

    plot_distributions(df)
    plot_example_trials(X, df, channel_names=SENSORIMOTOR_CHANNELS, n_examples=1)

    for channel_name in ["C3", "Cz", "C4"]:
        plot_mean_signal_per_class(X, df, channel_name=channel_name)

    plot_trial_amplitude_boxplots(amp_df)

    print("\nSaved EDA outputs:")
    print(f"- {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()