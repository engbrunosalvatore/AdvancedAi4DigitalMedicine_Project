# ======================================================================
# 3-ADVANCED EXPLORATORY DATA ANALYSIS FOR BCI COMPETITION IV-2a
# ======================================================================
# Project:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# Questo script esegue una exploratory data analysis avanzata sul dataset
# BCI Competition IV Dataset 2a, accessibile tramite MOABB come BNCI2014_001.
#
# Obiettivi:
# 1. verificare la struttura del dataset;
# 2. calcolare la PSD dei trial EEG con Welch;
# 3. analizzare il contenuto spettrale nelle bande mu e beta;
# 4. confrontare classi, comandi, sessioni e soggetti;
# 5. visualizzare differenze di band-power e variabilità inter-soggetto;
# 6. generare topomap di potenza media per classe e banda;
# 7. salvare figure e tabelle riutilizzabili nel report.
#
# Nota metodologica:
# I dati caricati con MOABB MotorImagery sono epoche EEG del paradigma MI,
# non continuous raw EEG. Il paradigma viene esplicitato con n_classes=4,
# fmin=8 Hz e fmax=32 Hz, coerentemente con la pipeline principale.
#
# Output:
#   results/eda_advanced/
#
# Uso:
#   python 3-eda_advanced.py
# ======================================================================

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mne

from mne.time_frequency import psd_array_welch
from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery


# ----------------------------------------------------------------------
# CONFIGURAZIONE
# ----------------------------------------------------------------------

SFREQ = 250.0

MOABB_FMIN = 8.0
MOABB_FMAX = 32.0

OUTPUT_DIR = Path("results") / "eda_advanced"

EEG_CHANNEL_NAMES = np.array([
    "Fz",
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
])

LABEL_ORDER = ["left_hand", "right_hand", "feet", "tongue"]

LABEL_TO_INT = {
    "left_hand": 0,
    "right_hand": 1,
    "feet": 2,
    "tongue": 3,
}

LABEL_TO_COMMAND = {
    "left_hand": "LEFT",
    "right_hand": "RIGHT",
    "feet": "STOP",
    "tongue": "CONFIRM",
}

COMMAND_ORDER = ["LEFT", "RIGHT", "STOP", "CONFIRM"]

BANDS = {
    "mu": (8.0, 13.0),
    "beta": (13.0, 30.0),
}

SENSORIMOTOR_CHANNELS = [
    "FC3", "FCz", "FC4",
    "C3", "Cz", "C4",
    "CP3", "CPz", "CP4",
]


# ----------------------------------------------------------------------
# UTILITY
# ----------------------------------------------------------------------

def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def channel_name_to_index(channel_name: str) -> int:
    matches = np.where(EEG_CHANNEL_NAMES == channel_name)[0]

    if len(matches) == 0:
        raise ValueError(f"Channel not found: {channel_name}")

    return int(matches[0])


def get_channel_indices(channel_names: list[str]) -> list[int]:
    return [channel_name_to_index(ch) for ch in channel_names]


def save_table(df: pd.DataFrame, filename: str, index: bool = True) -> None:
    df.to_csv(OUTPUT_DIR / filename, index=index)


# ----------------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------------

def load_data():
    """
    Load BNCI2014_001 through MOABB MotorImagery.

    Returns
    -------
    X : np.ndarray
        EEG epochs, shape (n_trials, n_channels, n_samples).
    y : np.ndarray
        Text labels.
    df : pd.DataFrame
        Metadata with label, label_id, and command columns.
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

    return X.astype(np.float32), y, df


# ----------------------------------------------------------------------
# DATASET SUMMARY
# ----------------------------------------------------------------------

def print_dataset_summary(X: np.ndarray, df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("ADVANCED EDA - DATASET SUMMARY")
    print("=" * 70)

    print(f"X shape: {X.shape}")
    print(f"Number of trials: {X.shape[0]}")
    print(f"Number of EEG channels: {X.shape[1]}")
    print(f"Number of samples per trial: {X.shape[2]}")
    print(f"Sampling frequency: {SFREQ} Hz")
    print(f"Approximate trial duration: {X.shape[2] / SFREQ:.3f} s")
    print(f"MOABB MotorImagery band: {MOABB_FMIN}-{MOABB_FMAX} Hz")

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

    print("\nTrials per class and session:")
    print(pd.crosstab(df["label"], df["session"]))

    print("\nTrials per subject and session:")
    print(pd.crosstab(df["subject"], df["session"]))


def save_dataset_tables(X: np.ndarray, df: pd.DataFrame) -> None:
    overview = pd.DataFrame([{
        "n_trials": X.shape[0],
        "n_channels": X.shape[1],
        "n_samples": X.shape[2],
        "sfreq": SFREQ,
        "duration_sec": X.shape[2] / SFREQ,
        "n_subjects": df["subject"].nunique(),
        "n_sessions": df["session"].nunique(),
        "n_runs": df["run"].nunique(),
        "n_classes": df["label"].nunique(),
        "n_commands": df["command"].nunique(),
        "moabb_fmin": MOABB_FMIN,
        "moabb_fmax": MOABB_FMAX,
    }])
    save_table(overview, "dataset_overview.csv", index=False)

    save_table(df["label"].value_counts().sort_index().to_frame("n_trials"), "class_counts.csv")
    save_table(df["command"].value_counts().sort_index().to_frame("n_trials"), "command_counts.csv")
    save_table(df["session"].value_counts().sort_index().to_frame("n_trials"), "session_counts.csv")
    save_table(df["subject"].value_counts().sort_index().to_frame("n_trials"), "subject_counts.csv")

    save_table(pd.crosstab(df["label"], df["session"]), "class_session_table.csv")
    save_table(pd.crosstab(df["command"], df["session"]), "command_session_table.csv")
    save_table(pd.crosstab(df["subject"], df["session"]), "subject_session_table.csv")
    save_table(pd.crosstab(df["label"], df["subject"]), "class_subject_table.csv")


# ----------------------------------------------------------------------
# PSD
# ----------------------------------------------------------------------

def compute_psd(X: np.ndarray):
    """
    Compute PSD with Welch between 4 and 40 Hz.

    Since MOABB MotorImagery already returns band-limited epochs, the
    meaningful spectral content is expected mainly inside the MI range.
    """

    print("\nComputing PSD with Welch...")

    psds, freqs = psd_array_welch(
        X,
        sfreq=SFREQ,
        fmin=4.0,
        fmax=40.0,
        n_fft=256,
        n_per_seg=256,
        n_overlap=128,
        average="mean",
        verbose=False,
    )

    print(f"PSD shape: {psds.shape}")
    print(f"Frequency bins: {len(freqs)}")

    np.save(OUTPUT_DIR / "psd_values.npy", psds.astype(np.float32))
    np.save(OUTPUT_DIR / "psd_freqs.npy", freqs.astype(np.float32))

    return psds, freqs


def plot_mean_psd_by_class(psds: np.ndarray, freqs: np.ndarray, y: np.ndarray) -> None:
    sm_indices = get_channel_indices(SENSORIMOTOR_CHANNELS)

    plt.figure(figsize=(10, 6))

    for label in LABEL_ORDER:
        class_mask = y == label
        class_psd = psds[class_mask][:, sm_indices, :]
        mean_psd = class_psd.mean(axis=(0, 1))
        mean_psd_db = 10 * np.log10(mean_psd + 1e-12)
        command = LABEL_TO_COMMAND[label]
        plt.plot(freqs, mean_psd_db, label=f"{label} -> {command}")

    plt.axvspan(8, 13, alpha=0.12, label="mu band")
    plt.axvspan(13, 30, alpha=0.08, label="beta band")
    plt.title("Mean PSD by Class - Sensorimotor Channels")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density (dB)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mean_psd_by_class_sensorimotor.png", dpi=300)
    plt.close()


def plot_mean_psd_by_command(psds: np.ndarray, freqs: np.ndarray, df: pd.DataFrame) -> None:
    sm_indices = get_channel_indices(SENSORIMOTOR_CHANNELS)

    plt.figure(figsize=(10, 6))

    for command in COMMAND_ORDER:
        mask = df["command"].values == command
        command_psd = psds[mask][:, sm_indices, :]
        mean_psd = command_psd.mean(axis=(0, 1))
        mean_psd_db = 10 * np.log10(mean_psd + 1e-12)
        plt.plot(freqs, mean_psd_db, label=command)

    plt.axvspan(8, 13, alpha=0.12, label="mu band")
    plt.axvspan(13, 30, alpha=0.08, label="beta band")
    plt.title("Mean PSD by Assistive Command - Sensorimotor Channels")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density (dB)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mean_psd_by_command_sensorimotor.png", dpi=300)
    plt.close()


def plot_mean_psd_by_session(psds: np.ndarray, freqs: np.ndarray, df: pd.DataFrame) -> None:
    sm_indices = get_channel_indices(SENSORIMOTOR_CHANNELS)

    plt.figure(figsize=(10, 6))

    for session in sorted(df["session"].astype(str).unique()):
        session_mask = df["session"].astype(str).values == session
        session_psd = psds[session_mask][:, sm_indices, :]
        mean_psd = session_psd.mean(axis=(0, 1))
        mean_psd_db = 10 * np.log10(mean_psd + 1e-12)
        plt.plot(freqs, mean_psd_db, label=session)

    plt.axvspan(8, 13, alpha=0.12, label="mu band")
    plt.axvspan(13, 30, alpha=0.08, label="beta band")
    plt.title("Mean PSD by Session - Sensorimotor Channels")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density (dB)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "mean_psd_by_session_sensorimotor.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# BAND POWER
# ----------------------------------------------------------------------

def build_bandpower_dataframe(
    psds: np.ndarray,
    freqs: np.ndarray,
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build trial-wise band-power dataframe for mu and beta bands.
    """

    sm_indices = get_channel_indices(SENSORIMOTOR_CHANNELS)

    df_band = df.copy()

    for band_name, (f_low, f_high) in BANDS.items():
        band_mask = (freqs >= f_low) & (freqs < f_high)

        band_power = psds[:, sm_indices, :][:, :, band_mask].mean(axis=(1, 2))
        band_power_db = 10 * np.log10(band_power + 1e-12)

        df_band[f"{band_name}_power_db"] = band_power_db

    df_band.to_csv(OUTPUT_DIR / "trial_bandpower_mu_beta.csv", index=False)

    summary_by_label = (
        df_band
        .groupby("label")[["mu_power_db", "beta_power_db"]]
        .agg(["mean", "std", "median", "min", "max"])
    )
    summary_by_label.to_csv(OUTPUT_DIR / "bandpower_summary_by_label.csv")

    summary_by_command = (
        df_band
        .groupby("command")[["mu_power_db", "beta_power_db"]]
        .agg(["mean", "std", "median", "min", "max"])
    )
    summary_by_command.to_csv(OUTPUT_DIR / "bandpower_summary_by_command.csv")

    summary_by_session = (
        df_band
        .groupby("session")[["mu_power_db", "beta_power_db"]]
        .agg(["mean", "std", "median", "min", "max"])
    )
    summary_by_session.to_csv(OUTPUT_DIR / "bandpower_summary_by_session.csv")

    summary_by_subject = (
        df_band
        .groupby("subject")[["mu_power_db", "beta_power_db"]]
        .agg(["mean", "std", "median"])
    )
    summary_by_subject.to_csv(OUTPUT_DIR / "bandpower_summary_by_subject.csv")

    return df_band


def plot_bandpower_by_class(df_band: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    for band_name in BANDS.keys():
        col = f"{band_name}_power_db"

        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df_band, x="label", y=col, order=LABEL_ORDER)
        plt.title(f"{band_name.upper()} Band Power by MI Class")
        plt.xlabel("MI class")
        plt.ylabel("Band power (dB)")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{band_name}_power_by_class.png", dpi=300)
        plt.close()


def plot_bandpower_by_command(df_band: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    for band_name in BANDS.keys():
        col = f"{band_name}_power_db"

        plt.figure(figsize=(8, 5))
        sns.boxplot(data=df_band, x="command", y=col, order=COMMAND_ORDER)
        plt.title(f"{band_name.upper()} Band Power by Assistive Command")
        plt.xlabel("Assistive command")
        plt.ylabel("Band power (dB)")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{band_name}_power_by_command.png", dpi=300)
        plt.close()


def plot_bandpower_by_session_and_class(df_band: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    for band_name in BANDS.keys():
        col = f"{band_name}_power_db"

        plt.figure(figsize=(10, 5))
        sns.boxplot(
            data=df_band,
            x="label",
            y=col,
            hue="session",
            order=LABEL_ORDER,
        )
        plt.title(f"{band_name.upper()} Band Power by Class and Session")
        plt.xlabel("MI class")
        plt.ylabel("Band power (dB)")
        plt.xticks(rotation=20)
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"{band_name}_power_by_class_session.png", dpi=300)
        plt.close()


def plot_subject_variability_heatmaps(df_band: pd.DataFrame) -> None:
    for band_name in BANDS.keys():
        col = f"{band_name}_power_db"

        table = df_band.groupby(["subject", "label"])[col].mean().unstack()
        table = table[LABEL_ORDER]

        plt.figure(figsize=(8, 6))
        sns.heatmap(table, annot=True, fmt=".2f", cmap="coolwarm")
        plt.title(f"Subject Variability - {band_name.upper()} Band Power")
        plt.xlabel("MI class")
        plt.ylabel("Subject")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"subject_variability_{band_name}_power.png", dpi=300)
        plt.close()


def plot_session_variability_heatmaps(df_band: pd.DataFrame) -> None:
    for band_name in BANDS.keys():
        col = f"{band_name}_power_db"

        table = df_band.groupby(["session", "label"])[col].mean().unstack()
        table = table[LABEL_ORDER]

        plt.figure(figsize=(8, 4))
        sns.heatmap(table, annot=True, fmt=".2f", cmap="coolwarm")
        plt.title(f"Session Variability - {band_name.upper()} Band Power")
        plt.xlabel("MI class")
        plt.ylabel("Session")
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / f"session_variability_{band_name}_power.png", dpi=300)
        plt.close()


# ----------------------------------------------------------------------
# BASIC DISTRIBUTIONS
# ----------------------------------------------------------------------

def plot_basic_distributions(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="label", order=LABEL_ORDER)
    plt.title("Class Distribution")
    plt.xlabel("MI class")
    plt.ylabel("Number of trials")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="command", order=COMMAND_ORDER)
    plt.title("Assistive Command Distribution")
    plt.xlabel("Assistive command")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "command_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="session", order=sorted(df["session"].astype(str).unique()))
    plt.title("Session Distribution")
    plt.xlabel("Session")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "session_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x="subject", order=sorted(df["subject"].unique()))
    plt.title("Trials per Subject")
    plt.xlabel("Subject")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "subject_distribution.png", dpi=300)
    plt.close()

    class_session = pd.crosstab(df["label"], df["session"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(class_session, annot=True, fmt="d", cmap="Blues")
    plt.title("Class vs Session")
    plt.xlabel("Session")
    plt.ylabel("MI class")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "class_session_heatmap.png", dpi=300)
    plt.close()

    subject_session = pd.crosstab(df["subject"], df["session"])
    plt.figure(figsize=(7, 6))
    sns.heatmap(subject_session, annot=True, fmt="d", cmap="Greens")
    plt.title("Subject vs Session")
    plt.xlabel("Session")
    plt.ylabel("Subject")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "subject_session_heatmap.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# TOPOGRAPHY
# ----------------------------------------------------------------------

def build_mne_info():
    """
    Build MNE Info object with standard montage for topomap visualization.
    """

    info = mne.create_info(
        ch_names=list(EEG_CHANNEL_NAMES),
        sfreq=SFREQ,
        ch_types=["eeg"] * len(EEG_CHANNEL_NAMES),
    )

    # standard_1005 has better coverage for channels such as C5/C6/P1/P2.
    montage = mne.channels.make_standard_montage("standard_1005")
    info.set_montage(montage, on_missing="warn")

    return info


def plot_topomaps_by_class(psds: np.ndarray, freqs: np.ndarray, y: np.ndarray) -> None:
    info = build_mne_info()

    for band_name, (f_low, f_high) in BANDS.items():
        band_mask = (freqs >= f_low) & (freqs < f_high)

        topomap_values = []

        for label in LABEL_ORDER:
            class_mask = y == label
            class_psd = psds[class_mask]
            topomap_data = class_psd[:, :, band_mask].mean(axis=(0, 2))
            topomap_data_db = 10 * np.log10(topomap_data + 1e-12)
            topomap_values.append(topomap_data_db)

        vmin = min(np.min(v) for v in topomap_values)
        vmax = max(np.max(v) for v in topomap_values)

        fig, axes = plt.subplots(1, len(LABEL_ORDER), figsize=(16, 4))

        for ax, label, topomap_data_db in zip(axes, LABEL_ORDER, topomap_values):
            command = LABEL_TO_COMMAND[label]

            im, _ = mne.viz.plot_topomap(
                topomap_data_db,
                info,
                axes=ax,
                show=False,
                contours=0,
                vlim=(vmin, vmax),
            )

            ax.set_title(f"{label}\n{command}")

        fig.suptitle(f"Topomap of {band_name.upper()} Band Power by Class", fontsize=14)
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.75)
        cbar.set_label("Band power (dB)")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"topomap_{band_name}_power_by_class.png", dpi=300)
        plt.close(fig)


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main() -> None:
    ensure_dir(OUTPUT_DIR)

    X, y, df = load_data()

    if X.shape[1] != len(EEG_CHANNEL_NAMES):
        raise ValueError(
            f"Expected {len(EEG_CHANNEL_NAMES)} channels, got {X.shape[1]}."
        )

    print_dataset_summary(X, df)
    save_dataset_tables(X, df)

    plot_basic_distributions(df)

    psds, freqs = compute_psd(X)

    plot_mean_psd_by_class(psds, freqs, y)
    plot_mean_psd_by_command(psds, freqs, df)
    plot_mean_psd_by_session(psds, freqs, df)

    df_band = build_bandpower_dataframe(psds, freqs, df)

    print("\n" + "=" * 70)
    print("BAND-POWER SUMMARY")
    print("=" * 70)
    print(df_band[["mu_power_db", "beta_power_db"]].describe())

    plot_bandpower_by_class(df_band)
    plot_bandpower_by_command(df_band)
    plot_bandpower_by_session_and_class(df_band)
    plot_subject_variability_heatmaps(df_band)
    plot_session_variability_heatmaps(df_band)
    plot_topomaps_by_class(psds, freqs, y)

    print("\nAdvanced EDA completed successfully.")
    print(f"All outputs saved in: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()