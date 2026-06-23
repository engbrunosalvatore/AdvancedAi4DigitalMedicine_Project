from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def load_data():
    dataset = BNCI2014_001()
    paradigm = MotorImagery()

    X, y, metadata = paradigm.get_data(dataset=dataset)
    df = metadata.copy()
    df["label"] = y

    return X, y, df


def print_basic_info(X, y, df):
    print("\n===== BASIC INFO =====")
    print("X shape:", X.shape)
    print("Number of trials:", X.shape[0])
    print("Number of channels:", X.shape[1])
    print("Number of samples per trial:", X.shape[2])

    print("\nUnique labels:", sorted(df["label"].unique()))
    print("Subjects:", df["subject"].nunique())
    print("Sessions:", df["session"].nunique())
    print("Runs:", df["run"].nunique())

    print("\nTrials per class:")
    print(df["label"].value_counts())

    print("\nTrials per session:")
    print(df["session"].value_counts())

    print("\nTrials per subject:")
    print(df["subject"].value_counts().sort_index())

    print("\nTrials per subject and session:")
    print(pd.crosstab(df["subject"], df["session"]))

    print("\nTrials per class and session:")
    print(pd.crosstab(df["label"], df["session"]))


def plot_distributions(df, save_dir):
    sns.set(style="whitegrid")

    # 1. Class distribution
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="label", order=df["label"].value_counts().index)
    plt.title("Distribution of classes")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(save_dir / "class_distribution.png", dpi=300)
    plt.show()

    # 2. Session distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="session", order=df["session"].value_counts().index)
    plt.title("Distribution of sessions")
    plt.tight_layout()
    plt.savefig(save_dir / "session_distribution.png", dpi=300)
    plt.show()

    # 3. Subject distribution
    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x="subject", order=sorted(df["subject"].unique()))
    plt.title("Trials per subject")
    plt.tight_layout()
    plt.savefig(save_dir / "subject_distribution.png", dpi=300)
    plt.show()

    # 4. Class x Session
    ctab = pd.crosstab(df["label"], df["session"])
    plt.figure(figsize=(7, 5))
    sns.heatmap(ctab, annot=True, fmt="d", cmap="Blues")
    plt.title("Class vs Session")
    plt.tight_layout()
    plt.savefig(save_dir / "class_vs_session_heatmap.png", dpi=300)
    plt.show()

    # 5. Subject x Session
    ctab2 = pd.crosstab(df["subject"], df["session"])
    plt.figure(figsize=(7, 6))
    sns.heatmap(ctab2, annot=True, fmt="d", cmap="Greens")
    plt.title("Subject vs Session")
    plt.tight_layout()
    plt.savefig(save_dir / "subject_vs_session_heatmap.png", dpi=300)
    plt.show()


def signal_statistics(X, y):
    print("\n===== SIGNAL STATISTICS =====")

    global_mean = X.mean()
    global_std = X.std()
    global_min = X.min()
    global_max = X.max()

    print(f"Global mean: {global_mean:.4f}")
    print(f"Global std:  {global_std:.4f}")
    print(f"Global min:  {global_min:.4f}")
    print(f"Global max:  {global_max:.4f}")

    labels = np.unique(y)
    for label in labels:
        X_label = X[y == label]
        print(f"\nLabel: {label}")
        print(f"  Mean: {X_label.mean():.4f}")
        print(f"  Std:  {X_label.std():.4f}")
        print(f"  Min:  {X_label.min():.4f}")
        print(f"  Max:  {X_label.max():.4f}")


def plot_example_trials(X, y, save_dir, n_channels=5, n_examples=1):
    labels = np.unique(y)

    for label in labels:
        idx = np.where(y == label)[0][:n_examples]
        for i, trial_idx in enumerate(idx):
            trial = X[trial_idx]

            plt.figure(figsize=(12, 8))
            for ch in range(min(n_channels, trial.shape[0])):
                plt.plot(trial[ch] + ch * 50, label=f"Ch {ch}")
            plt.title(f"Example trial - Label: {label}")
            plt.xlabel("Time samples")
            plt.ylabel("Amplitude (offset for visualization)")
            plt.tight_layout()
            plt.savefig(save_dir / f"example_trial_{label}_{i}.png", dpi=300)
            plt.show()


def plot_mean_signal_per_class(X, y, save_dir, channel_idx=0):
    labels = np.unique(y)

    plt.figure(figsize=(10, 6))
    for label in labels:
        X_label = X[y == label]
        mean_signal = X_label[:, channel_idx, :].mean(axis=0)
        plt.plot(mean_signal, label=label)

    plt.title(f"Mean signal by class - Channel {channel_idx}")
    plt.xlabel("Time samples")
    plt.ylabel("Mean amplitude")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_dir / f"mean_signal_channel_{channel_idx}.png", dpi=300)
    plt.show()


def plot_trial_amplitude_boxplot(X, y, save_dir):
    # Mean absolute amplitude per trial as a simple summary feature
    amp = np.mean(np.abs(X), axis=(1, 2))
    df_amp = pd.DataFrame({"label": y, "mean_abs_amplitude": amp})

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df_amp, x="label", y="mean_abs_amplitude")
    plt.title("Mean absolute amplitude per trial by class")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(save_dir / "amplitude_boxplot_by_class.png", dpi=300)
    plt.show()


def main():
    save_dir = Path("figures")
    save_dir.mkdir(exist_ok=True)

    X, y, df = load_data()

    print_basic_info(X, y, df)
    signal_statistics(X, y)

    plot_distributions(df, save_dir)
    plot_example_trials(X, y, save_dir, n_channels=5, n_examples=1)
    plot_mean_signal_per_class(X, y, save_dir, channel_idx=0)
    plot_trial_amplitude_boxplot(X, y, save_dir)

    print(f"\nPlots saved in: {save_dir.resolve()}")


if __name__ == "__main__":
    main()