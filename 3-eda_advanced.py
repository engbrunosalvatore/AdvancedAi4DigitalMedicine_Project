# ======================================================================
# ADVANCED EDA FOR BCI COMPETITION IV-2a
# ======================================================================
# Questo script esegue una EDA avanzata sul dataset BNCI2014_001
# (BCI Competition IV-2a) usando MOABB.
#
# Obiettivi principali:
# 1. Caricare il dataset e verificarne la struttura
# 2. Calcolare la PSD (Power Spectral Density) dei trial
# 3. Confrontare le classi nel dominio delle frequenze
# 4. Analizzare le bande mu e beta, cruciali nel Motor Imagery
# 5. Studiare differenze tra sessioni e tra soggetti
# 6. Salvare figure utili per report/presentazione
# ======================================================================


# ----------------------------------------------------------------------
# Import delle librerie principali
# ----------------------------------------------------------------------

# pathlib serve per gestire cartelle e path in modo pulito e portabile
from pathlib import Path

# numpy serve per la gestione degli array numerici
import numpy as np

# pandas serve per lavorare con i metadata in formato tabellare
import pandas as pd

# matplotlib è la libreria base per fare i grafici
import matplotlib.pyplot as plt

# seaborn migliora l'estetica dei grafici statistici
import seaborn as sns

# mne è la libreria di riferimento per EEG/MEG
import mne

# psd_array_welch serve a calcolare la densità spettrale di potenza
from mne.time_frequency import psd_array_welch

# MOABB fornisce l'accesso ai dataset BCI benchmark
from moabb.datasets import BNCI2014_001

# MotorImagery è il paradigma usato per estrarre i trial dal dataset
from moabb.paradigms import MotorImagery


# ----------------------------------------------------------------------
# Parametri globali del dataset
# ----------------------------------------------------------------------

# Frequenza di campionamento del dataset 2a
# Il dataset BNCI2014_001 / BCIC IV-2a è campionato a 250 Hz
SFREQ = 250.0

# Lista dei 22 canali EEG del dataset 2a
# Questi sono i canali EEG e NON includono i 3 canali EOG
EEG_CHANNEL_NAMES = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz"
]

# Ordine esplicito delle classi, utile per avere grafici coerenti
LABEL_ORDER = ["left_hand", "right_hand", "feet", "tongue"]

# Definizione delle bande di interesse
# Mu e beta sono le bande più rilevanti nel Motor Imagery
BANDS = {
    "mu": (8, 13),
    "beta": (13, 30)
}

# Canali sensori-motori su cui concentrarsi nelle analisi band-power
# Sono i canali più ragionevoli per osservare fenomeni legati a MI
SENSORIMOTOR_CHANNELS = ["FC3", "FCz", "FC4", "C3", "Cz", "C4", "CP3", "CPz", "CP4"]


# ----------------------------------------------------------------------
# Funzione: caricare il dataset
# ----------------------------------------------------------------------
def load_data():
    """
    Carica il dataset BNCI2014_001 tramite MOABB e restituisce:
    - X: array dei trial, shape = (n_trials, n_channels, n_samples)
    - y: etichette di classe
    - df: metadata come DataFrame, arricchito con la colonna 'label'
    """

    # Istanzia l'oggetto dataset
    dataset = BNCI2014_001()

    # Istanzia il paradigma Motor Imagery
    # MOABB si occupa di estrarre i trial corretti
    paradigm = MotorImagery()

    # Estrae dati, etichette e metadata
    X, y, metadata = paradigm.get_data(dataset=dataset)

    # Copia i metadata in un DataFrame pandas
    df = metadata.copy()

    # Aggiunge le etichette come nuova colonna tabellare
    df["label"] = y

    # Restituisce tutto
    return X, y, df


# ----------------------------------------------------------------------
# Funzione: creare cartelle di output
# ----------------------------------------------------------------------
def prepare_output_dir():
    """
    Crea la cartella dove salvare tutte le figure della advanced EDA.
    """

    # Definisce il path di output
    output_dir = Path("figures") / "advanced_eda"

    # Crea la cartella se non esiste già
    output_dir.mkdir(parents=True, exist_ok=True)

    # Restituisce il path creato
    return output_dir


# ----------------------------------------------------------------------
# Funzione: stampa informazioni di base sul dataset
# ----------------------------------------------------------------------
def print_dataset_summary(X, y, df):
    """
    Stampa un riepilogo strutturale del dataset.
    """

    print("\n" + "=" * 70)
    print("ADVANCED EDA - DATASET SUMMARY")
    print("=" * 70)

    # Shape generale dell'array dati
    print(f"X shape: {X.shape}")

    # Numero totale di trial
    print(f"Number of trials: {X.shape[0]}")

    # Numero di canali EEG
    print(f"Number of EEG channels: {X.shape[1]}")

    # Numero di campioni temporali per trial
    print(f"Number of samples per trial: {X.shape[2]}")

    # Durata in secondi di ogni trial
    trial_duration_sec = X.shape[2] / SFREQ
    print(f"Approximate trial duration: {trial_duration_sec:.2f} seconds")

    # Classi presenti
    print(f"Unique labels: {sorted(df['label'].unique())}")

    # Numero di soggetti
    print(f"Subjects: {df['subject'].nunique()}")

    # Numero di sessioni
    print(f"Sessions: {df['session'].nunique()}")

    # Numero di run
    print(f"Runs: {df['run'].nunique()}")

    # Distribuzione classi
    print("\nTrials per class:")
    print(df["label"].value_counts())

    # Distribuzione sessioni
    print("\nTrials per session:")
    print(df["session"].value_counts())

    # Distribuzione per soggetto
    print("\nTrials per subject:")
    print(df["subject"].value_counts().sort_index())

    # Tabella incrociata classe-sessione
    print("\nTrials per class and session:")
    print(pd.crosstab(df["label"], df["session"]))

    # Tabella incrociata soggetto-sessione
    print("\nTrials per subject and session:")
    print(pd.crosstab(df["subject"], df["session"]))


# ----------------------------------------------------------------------
# Funzione: calcolo della PSD per tutti i trial
# ----------------------------------------------------------------------
def compute_psd(X):
    """
    Calcola la PSD di tutti i trial usando Welch.
    Restituisce:
    - psds: array shape (n_trials, n_channels, n_freqs)
    - freqs: frequenze corrispondenti
    """

    print("\nComputing PSD with Welch...")

    # Calcolo della PSD tra 4 e 40 Hz
    # n_fft e n_per_seg sono scelti per ottenere una risoluzione sensata
    psds, freqs = psd_array_welch(
        X,
        sfreq=SFREQ,
        fmin=4,
        fmax=40,
        n_fft=256,
        n_per_seg=256,
        n_overlap=128,
        average="mean",
        verbose=False
    )

    # Stampa shape della PSD
    print(f"PSD shape: {psds.shape}")
    print(f"Frequency bins: {len(freqs)}")

    # Restituisce PSD e frequenze
    return psds, freqs


# ----------------------------------------------------------------------
# Funzione: ottiene gli indici di una lista di canali
# ----------------------------------------------------------------------
def get_channel_indices(channel_names):
    """
    Converte una lista di nomi di canali nei relativi indici numerici.
    """

    # Lista vuota da riempire con gli indici
    indices = []

    # Per ogni nome di canale richiesto
    for ch in channel_names:
        # Trova l'indice del canale nella lista globale
        idx = EEG_CHANNEL_NAMES.index(ch)
        indices.append(idx)

    # Restituisce gli indici
    return indices


# ----------------------------------------------------------------------
# Funzione: plot distribuzioni di base
# ----------------------------------------------------------------------
def plot_basic_distributions(df, output_dir):
    """
    Crea grafici di distribuzione base:
    - classi
    - sessioni
    - soggetti
    - heatmap classe-sessione
    - heatmap soggetto-sessione
    """

    # Imposta stile grafico
    sns.set_theme(style="whitegrid")

    # ------------------------------------------------------------------
    # 1. Distribuzione delle classi
    # ------------------------------------------------------------------
    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="label", order=LABEL_ORDER)
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(output_dir / "01_class_distribution.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # 2. Distribuzione delle sessioni
    # ------------------------------------------------------------------
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x="session", order=sorted(df["session"].unique()))
    plt.title("Session Distribution")
    plt.xlabel("Session")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(output_dir / "02_session_distribution.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # 3. Distribuzione dei soggetti
    # ------------------------------------------------------------------
    plt.figure(figsize=(10, 5))
    sns.countplot(data=df, x="subject", order=sorted(df["subject"].unique()))
    plt.title("Trials per Subject")
    plt.xlabel("Subject")
    plt.ylabel("Number of trials")
    plt.tight_layout()
    plt.savefig(output_dir / "03_subject_distribution.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # 4. Heatmap classe-sessione
    # ------------------------------------------------------------------
    class_session = pd.crosstab(df["label"], df["session"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(class_session, annot=True, fmt="d", cmap="Blues")
    plt.title("Class vs Session")
    plt.tight_layout()
    plt.savefig(output_dir / "04_class_session_heatmap.png", dpi=300)
    plt.close()

    # ------------------------------------------------------------------
    # 5. Heatmap soggetto-sessione
    # ------------------------------------------------------------------
    subject_session = pd.crosstab(df["subject"], df["session"])
    plt.figure(figsize=(7, 6))
    sns.heatmap(subject_session, annot=True, fmt="d", cmap="Greens")
    plt.title("Subject vs Session")
    plt.tight_layout()
    plt.savefig(output_dir / "05_subject_session_heatmap.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# Funzione: plot PSD media per classe
# ----------------------------------------------------------------------
def plot_mean_psd_by_class(psds, freqs, y, output_dir):
    """
    Plotta la PSD media per classe sui canali sensori-motori.
    """

    # Trova gli indici dei canali sensori-motori
    sm_indices = get_channel_indices(SENSORIMOTOR_CHANNELS)

    # Crea una figura
    plt.figure(figsize=(10, 6))

    # Per ogni classe nell'ordine definito
    for label in LABEL_ORDER:
        # Seleziona i trial della classe corrente
        class_mask = y == label

        # Seleziona la PSD della classe corrente sui canali sensori-motori
        class_psd = psds[class_mask][:, sm_indices, :]

        # Media su trial e canali
        mean_psd = class_psd.mean(axis=(0, 1))

        # Converte in dB per leggibilità
        mean_psd_db = 10 * np.log10(mean_psd + 1e-12)

        # Plotta la curva
        plt.plot(freqs, mean_psd_db, label=label)

    # Rifinitura grafico
    plt.title("Mean PSD by Class (Sensorimotor Channels)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density (dB)")
    plt.legend()
    plt.tight_layout()

    # Salva figura
    plt.savefig(output_dir / "06_mean_psd_by_class.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# Funzione: plot PSD media per sessione
# ----------------------------------------------------------------------
def plot_mean_psd_by_session(psds, freqs, df, output_dir):
    """
    Plotta la PSD media per sessione, sempre sui canali sensori-motori.
    Questo è utile per osservare eventuali differenze globali train vs test.
    """

    # Indici dei canali sensori-motori
    sm_indices = get_channel_indices(SENSORIMOTOR_CHANNELS)

    # Crea una figura
    plt.figure(figsize=(10, 6))

    # Ordina le sessioni in modo stabile
    for session in sorted(df["session"].unique()):
        # Maschera dei trial della sessione
        session_mask = df["session"] == session

        # Seleziona PSD della sessione
        session_psd = psds[session_mask.values][:, sm_indices, :]

        # Media su trial e canali
        mean_psd = session_psd.mean(axis=(0, 1))

        # Conversione in dB
        mean_psd_db = 10 * np.log10(mean_psd + 1e-12)

        # Plot
        plt.plot(freqs, mean_psd_db, label=session)

    # Rifinitura grafico
    plt.title("Mean PSD by Session (Sensorimotor Channels)")
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("Power Spectral Density (dB)")
    plt.legend()
    plt.tight_layout()

    # Salvataggio
    plt.savefig(output_dir / "07_mean_psd_by_session.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# Funzione: costruisce un DataFrame con le band-power trial-wise
# ----------------------------------------------------------------------
def build_bandpower_dataframe(psds, freqs, df):
    """
    Costruisce un DataFrame con la band-power trial-wise
    per le bande mu e beta sui canali sensori-motori.
    """

    # Indici dei canali sensori-motori
    sm_indices = get_channel_indices(SENSORIMOTOR_CHANNELS)

    # Copia i metadata
    df_band = df.copy()

    # Per ogni banda definita
    for band_name, (f_low, f_high) in BANDS.items():
        # Crea una maschera per selezionare i bin di frequenza della banda
        band_mask = (freqs >= f_low) & (freqs < f_high)

        # Seleziona PSD nei canali sensori-motori e nella banda desiderata
        band_power = psds[:, sm_indices, :][:, :, band_mask].mean(axis=(1, 2))

        # Converte in dB per rendere la distribuzione più leggibile
        band_power_db = 10 * np.log10(band_power + 1e-12)

        # Aggiunge la colonna al DataFrame
        df_band[f"{band_name}_power_db"] = band_power_db

    # Restituisce il DataFrame completo
    return df_band


# ----------------------------------------------------------------------
# Funzione: plot boxplot delle band-power per classe
# ----------------------------------------------------------------------
def plot_bandpower_by_class(df_band, output_dir):
    """
    Boxplot della band-power per classe.
    """

    # Per ogni banda definita
    for band_name in BANDS.keys():
        # Nome della colonna nel DataFrame
        col = f"{band_name}_power_db"

        # Crea figura
        plt.figure(figsize=(8, 5))

        # Boxplot per classe
        sns.boxplot(data=df_band, x="label", y=col, order=LABEL_ORDER)

        # Titolo e assi
        plt.title(f"{band_name.upper()} band power by class")
        plt.xlabel("Class")
        plt.ylabel("Band power (dB)")
        plt.tight_layout()

        # Salva
        plt.savefig(output_dir / f"08_{band_name}_power_by_class.png", dpi=300)
        plt.close()


# ----------------------------------------------------------------------
# Funzione: plot boxplot delle band-power per sessione e classe
# ----------------------------------------------------------------------
def plot_bandpower_by_session_and_class(df_band, output_dir):
    """
    Boxplot della band-power con hue sulla sessione.
    Questo aiuta a vedere differenze train/test per classe.
    """

    # Per ogni banda
    for band_name in BANDS.keys():
        # Colonna del DataFrame
        col = f"{band_name}_power_db"

        # Crea figura
        plt.figure(figsize=(10, 5))

        # Boxplot con hue sulla sessione
        sns.boxplot(data=df_band, x="label", y=col, hue="session", order=LABEL_ORDER)

        # Titolo e assi
        plt.title(f"{band_name.upper()} band power by class and session")
        plt.xlabel("Class")
        plt.ylabel("Band power (dB)")
        plt.tight_layout()

        # Salva
        plt.savefig(output_dir / f"09_{band_name}_power_by_class_session.png", dpi=300)
        plt.close()


# ----------------------------------------------------------------------
# Funzione: variabilità tra soggetti
# ----------------------------------------------------------------------
def plot_subject_variability_heatmaps(df_band, output_dir):
    """
    Heatmap della band-power media per soggetto e classe.
    Questo aiuta a visualizzare la variabilità inter-subject.
    """

    # Per ogni banda
    for band_name in BANDS.keys():
        # Colonna della band-power
        col = f"{band_name}_power_db"

        # Media per soggetto e classe
        table = df_band.groupby(["subject", "label"])[col].mean().unstack()

        # Riordina le colonne nell'ordine voluto
        table = table[LABEL_ORDER]

        # Crea figura
        plt.figure(figsize=(8, 6))

        # Heatmap
        sns.heatmap(table, annot=True, fmt=".2f", cmap="coolwarm")

        # Titolo
        plt.title(f"Subject variability - {band_name.upper()} band power")
        plt.xlabel("Class")
        plt.ylabel("Subject")
        plt.tight_layout()

        # Salva
        plt.savefig(output_dir / f"10_subject_variability_{band_name}.png", dpi=300)
        plt.close()


# ----------------------------------------------------------------------
# Funzione: crea un oggetto MNE Info con montage standard
# ----------------------------------------------------------------------
def build_mne_info():
    """
    Crea l'oggetto MNE Info con i 22 canali EEG e il montage standard_1020.
    Questo serve per le topomap.
    """

    # Crea l'info EEG
    info = mne.create_info(
        ch_names=EEG_CHANNEL_NAMES,
        sfreq=SFREQ,
        ch_types=["eeg"] * len(EEG_CHANNEL_NAMES)
    )

    # Carica un montage standard
    montage = mne.channels.make_standard_montage("standard_1020")

    # Applica il montage ai canali
    info.set_montage(montage, on_missing="warn")

    # Restituisce l'info completa
    return info


# ----------------------------------------------------------------------
# Funzione: topomap per classe e banda
# ----------------------------------------------------------------------
def plot_topomaps_by_class(psds, freqs, y, output_dir):
    """
    Costruisce topomap di potenza media per ciascuna classe
    e per le bande mu e beta.
    """

    # Costruisce l'oggetto info con posizioni dei canali
    info = build_mne_info()

    # Per ogni banda
    for band_name, (f_low, f_high) in BANDS.items():
        # Maschera di frequenza per la banda
        band_mask = (freqs >= f_low) & (freqs < f_high)

        # Crea una figura con 4 pannelli, uno per classe
        fig, axes = plt.subplots(1, len(LABEL_ORDER), figsize=(16, 4))

        # Se c'è un solo asse, lo trasformiamo in lista
        if len(LABEL_ORDER) == 1:
            axes = [axes]

        # Per ogni classe
        for ax, label in zip(axes, LABEL_ORDER):
            # Seleziona i trial della classe corrente
            class_mask = y == label

            # Prende la PSD della classe
            class_psd = psds[class_mask]

            # Media su trial e frequenze della banda -> resta un valore per canale
            topomap_data = class_psd[:, :, band_mask].mean(axis=(0, 2))

            # Conversione in dB
            topomap_data_db = 10 * np.log10(topomap_data + 1e-12)

            # Disegna la topomap
            mne.viz.plot_topomap(
                topomap_data_db,
                info,
                axes=ax,
                show=False,
                contours=0
            )

            # Titolo del pannello
            ax.set_title(label)

        # Titolo globale
        fig.suptitle(f"Topomap of {band_name.upper()} band power by class", fontsize=14)

        # Layout
        plt.tight_layout()

        # Salva figura
        plt.savefig(output_dir / f"11_topomap_{band_name}_by_class.png", dpi=300)
        plt.close()


# ----------------------------------------------------------------------
# Funzione principale
# ----------------------------------------------------------------------
def main():
    """
    Esegue tutta la advanced EDA.
    """

    # Prepara cartella di output
    output_dir = prepare_output_dir()

    # Carica dati e metadata
    X, y, df = load_data()

    # Stampa riepilogo del dataset
    print_dataset_summary(X, y, df)

    # Produce grafici di distribuzione base
    plot_basic_distributions(df, output_dir)

    # Calcola PSD su tutti i trial
    psds, freqs = compute_psd(X)

    # Grafico PSD media per classe
    plot_mean_psd_by_class(psds, freqs, y, output_dir)

    # Grafico PSD media per sessione
    plot_mean_psd_by_session(psds, freqs, df, output_dir)

    # Costruisce il DataFrame con la band-power trial-wise
    df_band = build_bandpower_dataframe(psds, freqs, df)

    # Stampa statistiche descrittive delle bande
    print("\n" + "=" * 70)
    print("BAND-POWER SUMMARY")
    print("=" * 70)
    print(df_band[["mu_power_db", "beta_power_db"]].describe())

    # Plot boxplot banda per classe
    plot_bandpower_by_class(df_band, output_dir)

    # Plot boxplot banda per sessione e classe
    plot_bandpower_by_session_and_class(df_band, output_dir)

    # Heatmap variabilità tra soggetti
    plot_subject_variability_heatmaps(df_band, output_dir)

    # Topomap per classe e banda
    plot_topomaps_by_class(psds, freqs, y, output_dir)

    # Messaggio finale
    print("\nAdvanced EDA completed successfully.")
    print(f"All figures saved in: {output_dir.resolve()}")


# ----------------------------------------------------------------------
# Entry point dello script
# ----------------------------------------------------------------------
if __name__ == "__main__":
    main()