# ======================================================================
# 4-SPLIT AND PREPROCESS FOR BCI COMPETITION IV-2a
# ======================================================================
# Questo script:
# 1. carica il dataset BNCI2014_001 tramite MOABB
# 2. costruisce il DataFrame dei metadata
# 3. separa i trial in TRAIN e TEST usando la colonna "session"
# 4. codifica le classi con una mappatura fissa
# 5. associa le classi a comandi discreti ad alto livello
# 6. salva una versione RAW dello split cross-session
# 7. salva una versione CSP-friendly senza standardizzazione sample-wise
# 8. salva una versione preprocessata standardizzata per baseline raw/deep
# 9. salva i metadata sia come CSV sia dentro i file .npz
#
# Obiettivo:
# creare una base pulita e riproducibile per i modelli successivi:
# - 5-baseline_simple.py usa processed/bciciv2a_preprocessed.npz
# - 6-baseline_fbcsp.py / riemannian possono usare processed/bciciv2a_csp_ready.npz
# ======================================================================

from pathlib import Path

import numpy as np
import pandas as pd

from moabb.datasets import BNCI2014_001
from moabb.paradigms import MotorImagery

from mne.filter import filter_data


# ----------------------------------------------------------------------
# PARAMETRI GLOBALI
# ----------------------------------------------------------------------

# Frequenza di campionamento del dataset BCI Competition IV Dataset 2a.
SFREQ = 250.0

# Ordine fisso delle classi.
# Mantenerlo fisso è essenziale per avere risultati riproducibili.
LABEL_TO_INT = {
    "left_hand": 0,
    "right_hand": 1,
    "feet": 2,
    "tongue": 3,
}

INT_TO_LABEL = {v: k for k, v in LABEL_TO_INT.items()}

# Mapping semantico per il framing di command selection assistiva.
# Questi NON sono controlli low-level continui, ma comandi discreti high-level.
LABEL_TO_COMMAND = {
    "left_hand": "LEFT",
    "right_hand": "RIGHT",
    "feet": "STOP",
    "tongue": "CONFIRM",
}

# Nomi canali standard del BCI Competition IV Dataset 2a.
# Servono per interpretability successiva: CSP patterns, topomap, channel reduction.
CHANNEL_NAMES_2A = np.array([
    "Fz",
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
])

CLASS_NAMES = np.array([INT_TO_LABEL[i] for i in range(len(INT_TO_LABEL))])
COMMAND_NAMES = np.array([LABEL_TO_COMMAND[label] for label in CLASS_NAMES])

# Band-pass largo usato come base fisiologica per Motor Imagery.
# Mu e beta sono le bande principali per ERD/ERS in MI.
APPLY_BANDPASS = True
FMIN = 8.0
FMAX = 30.0

# Standardizzazione per la versione usata dalla baseline raw-flatten/deep.
# Non viene applicata alla versione CSP-ready perché CSP/Riemannian lavorano
# sulla struttura di covarianza spaziale dei canali.
APPLY_STANDARDIZATION = True

# Cartella di output.
OUTPUT_DIR = Path("processed")

# File prodotti dallo script.
RAW_SPLIT_FILENAME = "bciciv2a_split_raw.npz"
CSP_READY_FILENAME = "bciciv2a_csp_ready.npz"
PREPROCESSED_FILENAME = "bciciv2a_preprocessed.npz"


# ----------------------------------------------------------------------
# FUNZIONE: CARICAMENTO DEL DATASET
# ----------------------------------------------------------------------
def load_dataset():
    """
    Carica il dataset BNCI2014_001 tramite MOABB.

    Returns
    -------
    X : np.ndarray
        Array dei trial con shape (n_trials, n_channels, n_samples).
    y : np.ndarray
        Array delle etichette testuali.
    df : pd.DataFrame
        Metadata del dataset con colonna aggiuntiva 'label'.
    """

    print("Loading BNCI2014_001 with MOABB...")

    dataset = BNCI2014_001()
    paradigm = MotorImagery()

    X, y, metadata = paradigm.get_data(dataset=dataset)

    df = metadata.copy()
    df["label"] = y

    print("Dataset loaded.")
    print(f"X shape: {X.shape}")
    print(f"Metadata shape: {df.shape}")

    return X, y, df


# ----------------------------------------------------------------------
# FUNZIONE: CODIFICA DELLE LABEL
# ----------------------------------------------------------------------
def encode_labels(df):
    """
    Codifica le classi testuali in interi stabili e aggiunge il comando.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame contenente almeno la colonna 'label'.

    Returns
    -------
    df : pd.DataFrame
        DataFrame arricchito con:
        - label_id
        - command
    """

    df = df.copy()

    df["label_id"] = df["label"].map(LABEL_TO_INT)
    df["command"] = df["label"].map(LABEL_TO_COMMAND)

    if df["label_id"].isna().any():
        unknown = sorted(df.loc[df["label_id"].isna(), "label"].unique())
        raise ValueError(f"Found unknown labels not present in LABEL_TO_INT: {unknown}")

    df["label_id"] = df["label_id"].astype(int)

    return df


# ----------------------------------------------------------------------
# FUNZIONE: SPLIT TRAIN / TEST
# ----------------------------------------------------------------------
def split_train_test(X, df):
    """
    Separa i dati usando la colonna 'session':
    - 0train -> training set
    - 1test  -> test set

    Questo è il protocollo cross-session principale del progetto.
    Non va sostituito con una cross-validation random trial-wise.
    """

    if "session" not in df.columns:
        raise KeyError(
            "Metadata does not contain a 'session' column. "
            f"Available columns: {list(df.columns)}"
        )

    train_mask = df["session"].astype(str) == "0train"
    test_mask = df["session"].astype(str) == "1test"

    if not train_mask.any():
        raise ValueError("No trials found for session == '0train'.")
    if not test_mask.any():
        raise ValueError("No trials found for session == '1test'.")

    X_train = X[train_mask.values]
    y_train = df.loc[train_mask, "label_id"].to_numpy(dtype=int)
    meta_train = df.loc[train_mask].reset_index(drop=True)

    X_test = X[test_mask.values]
    y_test = df.loc[test_mask, "label_id"].to_numpy(dtype=int)
    meta_test = df.loc[test_mask].reset_index(drop=True)

    return X_train, y_train, meta_train, X_test, y_test, meta_test


# ----------------------------------------------------------------------
# FUNZIONE: BAND-PASS OPZIONALE
# ----------------------------------------------------------------------
def apply_bandpass_filter(X, sfreq=SFREQ, fmin=FMIN, fmax=FMAX):
    """
    Applica un filtro band-pass ai trial.

    Parameters
    ----------
    X : np.ndarray
        Array shape (n_trials, n_channels, n_samples).
    sfreq : float
        Frequenza di campionamento.
    fmin : float
        Frequenza minima.
    fmax : float
        Frequenza massima.

    Returns
    -------
    X_filtered : np.ndarray
        Dati filtrati con la stessa shape di X.
    """

    if X.ndim != 3:
        raise ValueError(f"Expected 3D array (trials, channels, samples), got {X.shape}")

    X_filtered = filter_data(
        X,
        sfreq=sfreq,
        l_freq=fmin,
        h_freq=fmax,
        verbose=False,
    )

    return X_filtered


# ----------------------------------------------------------------------
# FUNZIONE: STANDARDIZZAZIONE PER BASELINE RAW/DEEP
# ----------------------------------------------------------------------
def standardize_with_train_stats(X_train, X_test):
    """
    Standardizza train e test usando SOLO media e deviazione standard
    calcolate sul training set.

    Nota metodologica:
    questa versione standardizzata è utile per baseline raw-flatten o modelli
    che lavorano direttamente sul segnale campione-per-campione.

    Per CSP/FBCSP e metodi riemanniani viene salvata anche una versione
    CSP-ready senza questa standardizzazione sample-wise, perché tali metodi
    dipendono dalla struttura di covarianza spaziale dei canali.
    """

    train_mean = X_train.mean(axis=0, keepdims=True)
    train_std = X_train.std(axis=0, keepdims=True) + 1e-8

    X_train_std = (X_train - train_mean) / train_std
    X_test_std = (X_test - train_mean) / train_std

    return X_train_std, X_test_std, train_mean, train_std


# ----------------------------------------------------------------------
# FUNZIONE: METADATA PER FILE .NPZ
# ----------------------------------------------------------------------
def metadata_arrays(meta_train, meta_test):
    """
    Estrae dai metadata le colonne più utili e le prepara per il salvataggio
    dentro i file .npz.

    Questo evita che gli script successivi dipendano obbligatoriamente dai CSV.
    """

    required_columns = ["subject", "session", "run", "label", "command"]
    missing_train = [c for c in required_columns if c not in meta_train.columns]
    missing_test = [c for c in required_columns if c not in meta_test.columns]

    if missing_train or missing_test:
        raise KeyError(
            "Missing required metadata columns. "
            f"Train missing: {missing_train}; test missing: {missing_test}"
        )

    out = {
        "subjects_train": meta_train["subject"].to_numpy(),
        "subjects_test": meta_test["subject"].to_numpy(),
        "sessions_train": meta_train["session"].astype(str).to_numpy(),
        "sessions_test": meta_test["session"].astype(str).to_numpy(),
        "runs_train": meta_train["run"].astype(str).to_numpy(),
        "runs_test": meta_test["run"].astype(str).to_numpy(),
        "labels_train": meta_train["label"].astype(str).to_numpy(),
        "labels_test": meta_test["label"].astype(str).to_numpy(),
        "commands_train": meta_train["command"].astype(str).to_numpy(),
        "commands_test": meta_test["command"].astype(str).to_numpy(),
        "class_names": CLASS_NAMES,
        "command_names": COMMAND_NAMES,
        "channel_names": CHANNEL_NAMES_2A,
        "sfreq": np.array(SFREQ),
    }

    return out


# ----------------------------------------------------------------------
# FUNZIONE: VALIDAZIONE DELLO SPLIT
# ----------------------------------------------------------------------
def validate_split(X_train, y_train, meta_train, X_test, y_test, meta_test):
    """
    Controlla shape, classi e assenza di mismatch evidenti.
    """

    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError(
            "Expected X_train and X_test with shape "
            "(n_trials, n_channels, n_samples). "
            f"Got {X_train.shape} and {X_test.shape}."
        )

    if X_train.shape[1:] != X_test.shape[1:]:
        raise ValueError(
            f"Train and test trial shapes differ: {X_train.shape[1:]} vs {X_test.shape[1:]}"
        )

    if X_train.shape[1] != len(CHANNEL_NAMES_2A):
        raise ValueError(
            f"Expected {len(CHANNEL_NAMES_2A)} EEG channels, "
            f"but found {X_train.shape[1]}."
        )

    if len(y_train) != len(meta_train) or X_train.shape[0] != len(y_train):
        raise ValueError("Train data, labels and metadata have inconsistent lengths.")

    if len(y_test) != len(meta_test) or X_test.shape[0] != len(y_test):
        raise ValueError("Test data, labels and metadata have inconsistent lengths.")

    expected_labels = set(range(len(LABEL_TO_INT)))
    if set(np.unique(y_train)) != expected_labels:
        raise ValueError(f"Unexpected train labels: {sorted(np.unique(y_train))}")
    if set(np.unique(y_test)) != expected_labels:
        raise ValueError(f"Unexpected test labels: {sorted(np.unique(y_test))}")


# ----------------------------------------------------------------------
# FUNZIONE: STAMPA DEL RIASSUNTO
# ----------------------------------------------------------------------
def print_summary(meta_train, meta_test, X_train, y_train, X_test, y_test):
    """
    Stampa un riepilogo utile del dataset già splittato.
    """

    print("\n" + "=" * 70)
    print("TRAIN / TEST SUMMARY")
    print("=" * 70)

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_test shape:  {X_test.shape}")
    print(f"y_test shape:  {y_test.shape}")

    print("\nTrain label distribution:")
    print(pd.Series(y_train).value_counts().sort_index())

    print("\nTest label distribution:")
    print(pd.Series(y_test).value_counts().sort_index())

    print("\nTrain commands:")
    print(meta_train["command"].value_counts())

    print("\nTest commands:")
    print(meta_test["command"].value_counts())

    print("\nTrain subjects:", meta_train["subject"].nunique())
    print("Test subjects:", meta_test["subject"].nunique())

    print("\nClass x session table:")
    combined = pd.concat([meta_train, meta_test], axis=0, ignore_index=True)
    print(pd.crosstab(combined["label"], combined["session"]))


# ----------------------------------------------------------------------
# FUNZIONE: SALVATAGGIO .NPZ
# ----------------------------------------------------------------------
def save_npz_dataset(
    path,
    X_train,
    y_train,
    X_test,
    y_test,
    meta_train,
    meta_test,
    description,
    train_mean=None,
    train_std=None,
):
    """
    Salva un dataset train/test in formato .npz con metadata incorporati.
    """

    meta_npz = metadata_arrays(meta_train, meta_test)

    np.savez_compressed(
        path,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        train_mean=train_mean if train_mean is not None else np.array([]),
        train_std=train_std if train_std is not None else np.array([]),
        description=np.array(description),
        **meta_npz,
    )


# ----------------------------------------------------------------------
# FUNZIONE: SALVATAGGIO DEI DATI
# ----------------------------------------------------------------------
def save_processed_data(
    X_train_raw,
    X_test_raw,
    X_train_csp,
    X_test_csp,
    X_train_std,
    X_test_std,
    y_train,
    y_test,
    meta_train,
    meta_test,
    train_mean=None,
    train_std=None,
):
    """
    Salva tre versioni coerenti dello stesso split:

    1. bciciv2a_split_raw.npz
       Split cross-session prima del preprocessing aggiuntivo dello script.
       Utile per controlli o preprocessing alternativi.

    2. bciciv2a_csp_ready.npz
       Band-pass 8-30 Hz senza standardizzazione sample-wise.
       Versione consigliata per FBCSP e Riemannian methods.

    3. bciciv2a_preprocessed.npz
       Band-pass 8-30 Hz + standardizzazione train-only.
       Versione compatibile con 5-baseline_simple.py già implementato.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_npz_dataset(
        OUTPUT_DIR / RAW_SPLIT_FILENAME,
        X_train=X_train_raw,
        y_train=y_train,
        X_test=X_test_raw,
        y_test=y_test,
        meta_train=meta_train,
        meta_test=meta_test,
        description="Cross-session split before additional preprocessing in 4-split_and_preprocess.py.",
    )

    save_npz_dataset(
        OUTPUT_DIR / CSP_READY_FILENAME,
        X_train=X_train_csp,
        y_train=y_train,
        X_test=X_test_csp,
        y_test=y_test,
        meta_train=meta_train,
        meta_test=meta_test,
        description=(
            "CSP/FBCSP-ready split: 8-30 Hz band-pass, no sample-wise standardization. "
            "Recommended for covariance-based EEG methods."
        ),
    )

    save_npz_dataset(
        OUTPUT_DIR / PREPROCESSED_FILENAME,
        X_train=X_train_std,
        y_train=y_train,
        X_test=X_test_std,
        y_test=y_test,
        meta_train=meta_train,
        meta_test=meta_test,
        description=(
            "Preprocessed split: 8-30 Hz band-pass plus train-only sample-wise standardization. "
            "Used by raw-flatten baseline and compatible with previous project scripts."
        ),
        train_mean=train_mean,
        train_std=train_std,
    )

    meta_train.to_csv(OUTPUT_DIR / "meta_train.csv", index=False)
    meta_test.to_csv(OUTPUT_DIR / "meta_test.csv", index=False)

    print("\nSaved files:")
    print(f"- {OUTPUT_DIR / RAW_SPLIT_FILENAME}")
    print(f"- {OUTPUT_DIR / CSP_READY_FILENAME}")
    print(f"- {OUTPUT_DIR / PREPROCESSED_FILENAME}")
    print(f"- {OUTPUT_DIR / 'meta_train.csv'}")
    print(f"- {OUTPUT_DIR / 'meta_test.csv'}")
    print(f"\nProcessed data saved in: {OUTPUT_DIR.resolve()}")


# ----------------------------------------------------------------------
# FUNZIONE PRINCIPALE
# ----------------------------------------------------------------------
def main():
    """
    Esegue tutta la pipeline:
    load -> encode -> split -> save raw/CSP-ready/preprocessed.
    """

    # --------------------------------------------------------------
    # 1. Caricamento del dataset
    # --------------------------------------------------------------
    X, y, df = load_dataset()

    # --------------------------------------------------------------
    # 2. Codifica delle label e dei comandi
    # --------------------------------------------------------------
    df = encode_labels(df)

    # --------------------------------------------------------------
    # 3. Split train/test basato sulla sessione
    # --------------------------------------------------------------
    X_train, y_train, meta_train, X_test, y_test, meta_test = split_train_test(X, df)

    validate_split(X_train, y_train, meta_train, X_test, y_test, meta_test)

    # Manteniamo una copia dello split prima del preprocessing aggiuntivo.
    # Serve per riproducibilità e per eventuali metodi futuri.
    X_train_raw = X_train.copy()
    X_test_raw = X_test.copy()

    # --------------------------------------------------------------
    # 4. Versione CSP-ready: band-pass 8-30 Hz, senza standardizzazione
    # --------------------------------------------------------------
    if APPLY_BANDPASS:
        print(f"\nApplying band-pass filter for CSP-ready data: {FMIN}-{FMAX} Hz")
        X_train_csp = apply_bandpass_filter(X_train_raw)
        X_test_csp = apply_bandpass_filter(X_test_raw)
    else:
        X_train_csp = X_train_raw.copy()
        X_test_csp = X_test_raw.copy()

    # --------------------------------------------------------------
    # 5. Versione preprocessed standardizzata per baseline raw/deep
    # --------------------------------------------------------------
    train_mean = None
    train_std = None

    if APPLY_STANDARDIZATION:
        print("\nApplying standardization using training statistics only")
        X_train_std, X_test_std, train_mean, train_std = standardize_with_train_stats(
            X_train_csp,
            X_test_csp,
        )
    else:
        X_train_std = X_train_csp.copy()
        X_test_std = X_test_csp.copy()

    # --------------------------------------------------------------
    # 6. Stampa del riepilogo finale
    # --------------------------------------------------------------
    print_summary(meta_train, meta_test, X_train_std, y_train, X_test_std, y_test)

    print("\nDataset variants:")
    print(f"- Raw split:        {X_train_raw.shape}, {X_test_raw.shape}")
    print(f"- CSP-ready split:  {X_train_csp.shape}, {X_test_csp.shape}")
    print(f"- Standardized:     {X_train_std.shape}, {X_test_std.shape}")

    # --------------------------------------------------------------
    # 7. Salvataggio su disco
    # --------------------------------------------------------------
    save_processed_data(
        X_train_raw=X_train_raw,
        X_test_raw=X_test_raw,
        X_train_csp=X_train_csp,
        X_test_csp=X_test_csp,
        X_train_std=X_train_std,
        X_test_std=X_test_std,
        y_train=y_train,
        y_test=y_test,
        meta_train=meta_train,
        meta_test=meta_test,
        train_mean=train_mean,
        train_std=train_std,
    )


# ----------------------------------------------------------------------
# ENTRY POINT DELLO SCRIPT
# ----------------------------------------------------------------------
if __name__ == "__main__":
    main()
