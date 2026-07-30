# ======================================================================
# 4-SPLIT AND PREPROCESS FOR BCI COMPETITION IV-2a
# ======================================================================
# Questo script:
# 1. carica il dataset BNCI2014_001 tramite MOABB
# 2. costruisce il DataFrame dei metadata
# 3. separa i trial in TRAIN e TEST usando la colonna "session"
# 4. codifica le classi con una mappatura fissa
# 5. associa le classi a comandi discreti ad alto livello
# 6. salva una versione base dello split cross-session ottenuta da MOABB
# 7. salva una versione CSP-friendly con filtro project-level 8-30 Hz
#    e senza standardizzazione sample-wise
# 8. salva una versione preprocessata standardizzata per baseline raw/deep
# 9. salva una versione LOSO-ready con tutti i trial filtrati 8-30 Hz,
#    metadata subject/session/run e nessuna standardizzazione appresa
# 10. salva i metadata sia come CSV sia dentro i file .npz
#
# Nota metodologica importante:
# I dati ottenuti da MOABB MotorImagery NON sono continuous raw EEG.
# Sono epoche EEG prodotte dal paradigma MotorImagery di MOABB.
# In questo script viene mantenuto un ulteriore filtro project-level 8-30 Hz
# per ottenere una rappresentazione coerente con le bande mu/beta usate
# nella parte Motor Imagery del progetto.
#
# Obiettivo:
# creare una base pulita e riproducibile per i modelli successivi:
# - 5-baseline_simple.py usa processed/bciciv2a_preprocessed.npz
# - 6-baseline_fbcsp.py / riemannian usano processed/bciciv2a_csp_ready.npz
# - i nuovi script LOSO useranno processed/bciciv2a_loso_ready.npz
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

# Parametri espliciti del paradigma MOABB.
# Questi riflettono il comportamento standard del paradigma MotorImagery:
# epoche MI nella banda 8-32 Hz.
MOABB_FMIN = 8.0
MOABB_FMAX = 32.0

# Filtro project-level usato per restringere ulteriormente le epoche
# alla banda mu/beta principale usata nel progetto.
PROJECT_APPLY_BANDPASS = True
PROJECT_FMIN = 8.0
PROJECT_FMAX = 30.0

# Standardizzazione per la versione usata dalla baseline raw-flatten/deep.
# Non viene applicata alla versione CSP-ready perché CSP/Riemannian lavorano
# sulla struttura di covarianza spaziale dei canali.
APPLY_STANDARDIZATION = True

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

# Cartella di output.
OUTPUT_DIR = Path("processed")

# File prodotti dallo script.
# Nota: non usiamo "raw" perché questi dati sono epoche MOABB, non EEG raw continuo.
BASE_SPLIT_FILENAME = "bciciv2a_moabb_base_split.npz"
CSP_READY_FILENAME = "bciciv2a_csp_ready.npz"
PREPROCESSED_FILENAME = "bciciv2a_preprocessed.npz"
LOSO_READY_FILENAME = "bciciv2a_loso_ready.npz"
LOSO_METADATA_FILENAME = "meta_loso.csv"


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
        Questi dati sono epoche prodotte dal paradigma MOABB MotorImagery,
        non continuous raw EEG.
    y : np.ndarray
        Array delle etichette testuali.
    df : pd.DataFrame
        Metadata del dataset con colonna aggiuntiva 'label'.
    """

    print("Loading BNCI2014_001 with MOABB MotorImagery paradigm...")

    dataset = BNCI2014_001()

    # Parametri espliciti per rendere riproducibile il comportamento.
    # Manteniamo il comportamento standard MOABB 8-32 Hz e poi applichiamo
    # il filtro project-level 8-30 Hz nel nostro script.
    paradigm = MotorImagery(
        n_classes=4,
        fmin=MOABB_FMIN,
        fmax=MOABB_FMAX,
    )

    X, y, metadata = paradigm.get_data(dataset=dataset)

    # Riduce memoria e rende i file .npz più leggeri.
    X = X.astype(np.float32)

    df = metadata.copy()
    df["label"] = y

    print("Dataset loaded.")
    print(f"X shape: {X.shape}")
    print(f"Metadata shape: {df.shape}")
    print(f"Unique labels: {sorted(np.unique(y))}")
    print(f"MOABB MotorImagery band: {MOABB_FMIN}-{MOABB_FMAX} Hz")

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
# FUNZIONE: BAND-PASS PROJECT-LEVEL
# ----------------------------------------------------------------------
def apply_project_bandpass_filter(
    X,
    sfreq=SFREQ,
    fmin=PROJECT_FMIN,
    fmax=PROJECT_FMAX,
):
    """
    Applica il filtro band-pass project-level ai trial.

    Nota:
    i dati in input sono già epoche MOABB MotorImagery. Questo filtro viene
    mantenuto intenzionalmente per restringere la rappresentazione alla banda
    8-30 Hz, coerente con l'analisi mu/beta della Motor Imagery.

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

    # MNE-Python filtering currently requires double-precision input.
    # The dataset is stored as float32 to reduce memory usage, so cast only
    # for the filtering operation and convert the result back to float32.
    X_filter_input = np.ascontiguousarray(X, dtype=np.float64)

    X_filtered = filter_data(
        X_filter_input,
        sfreq=sfreq,
        l_freq=fmin,
        h_freq=fmax,
        verbose=False,
    )

    return X_filtered.astype(np.float32, copy=False)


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

    La standardizzazione qui è channel-by-time-sample:
    train_mean shape = (1, n_channels, n_samples).
    """

    train_mean = X_train.mean(axis=0, keepdims=True).astype(np.float32)
    train_std = (X_train.std(axis=0, keepdims=True) + 1e-8).astype(np.float32)

    X_train_std = ((X_train - train_mean) / train_std).astype(np.float32)
    X_test_std = ((X_test - train_mean) / train_std).astype(np.float32)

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
        "sfreq": np.array(SFREQ, dtype=np.float32),
        "moabb_fmin": np.array(MOABB_FMIN, dtype=np.float32),
        "moabb_fmax": np.array(MOABB_FMAX, dtype=np.float32),
        "project_fmin": np.array(PROJECT_FMIN, dtype=np.float32),
        "project_fmax": np.array(PROJECT_FMAX, dtype=np.float32),
        "label_to_int_keys": np.array(list(LABEL_TO_INT.keys())),
        "label_to_int_values": np.array(list(LABEL_TO_INT.values()), dtype=int),
        "label_to_command_keys": np.array(list(LABEL_TO_COMMAND.keys())),
        "label_to_command_values": np.array(list(LABEL_TO_COMMAND.values())),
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
# FUNZIONE: VALIDAZIONE SUBJECT-WISE
# ----------------------------------------------------------------------
def validate_subject_session_balance(meta_train, meta_test):
    """
    Controlla che train e test contengano gli stessi soggetti e stampa
    la distribuzione subject x label.

    Utile per verificare che il protocollo cross-session sia coerente:
    ogni soggetto deve avere una sessione di training e una sessione di test.
    """

    train_subjects = set(meta_train["subject"].unique())
    test_subjects = set(meta_test["subject"].unique())

    if train_subjects != test_subjects:
        raise ValueError(
            "Train/test subjects differ. "
            f"Train-only: {sorted(train_subjects - test_subjects)}; "
            f"Test-only: {sorted(test_subjects - train_subjects)}"
        )

    print("\nSubject x label distribution in train:")
    print(pd.crosstab(meta_train["subject"], meta_train["label"]))

    print("\nSubject x label distribution in test:")
    print(pd.crosstab(meta_test["subject"], meta_test["label"]))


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
        X_train=X_train.astype(np.float32),
        y_train=y_train.astype(int),
        X_test=X_test.astype(np.float32),
        y_test=y_test.astype(int),
        train_mean=train_mean if train_mean is not None else np.array([], dtype=np.float32),
        train_std=train_std if train_std is not None else np.array([], dtype=np.float32),
        description=np.array(description),
        **meta_npz,
    )


# ----------------------------------------------------------------------
# FUNZIONE: RICOSTRUZIONE DEL DATASET COMPLETO PER LOSO
# ----------------------------------------------------------------------
def reassemble_loso_ready_epochs(X_train_filtered, X_test_filtered, df):
    """
    Ricostruisce l'array completo dei trial filtrati nell'ordine originale
    restituito da MOABB.

    Lo script corrente filtra separatamente le sessioni 0train e 1test per
    produrre gli output cross-session. Per il LOSO, invece, servono tutti i
    trial in un unico array, insieme ai subject ID. Questa funzione riporta i
    due sottoinsiemi nelle posizioni originali usando i metadata di sessione.

    Nessuna standardizzazione viene applicata: media, deviazione standard,
    CSP, selezione delle feature e modelli dovranno essere stimati dentro ogni
    fold LOSO usando soltanto i soggetti di training.
    """

    if "session" not in df.columns:
        raise KeyError("Metadata does not contain the required 'session' column.")

    session_values = df["session"].astype(str).to_numpy()
    train_mask = session_values == "0train"
    test_mask = session_values == "1test"

    if not np.all(train_mask | test_mask):
        unknown_sessions = sorted(set(session_values[~(train_mask | test_mask)]))
        raise ValueError(
            "LOSO reconstruction found unsupported session values: "
            f"{unknown_sessions}"
        )

    if X_train_filtered.shape[0] != int(train_mask.sum()):
        raise ValueError(
            "Training trial count does not match metadata: "
            f"{X_train_filtered.shape[0]} vs {int(train_mask.sum())}."
        )

    if X_test_filtered.shape[0] != int(test_mask.sum()):
        raise ValueError(
            "Test trial count does not match metadata: "
            f"{X_test_filtered.shape[0]} vs {int(test_mask.sum())}."
        )

    if X_train_filtered.shape[1:] != X_test_filtered.shape[1:]:
        raise ValueError(
            "Filtered train/test trial shapes differ: "
            f"{X_train_filtered.shape[1:]} vs {X_test_filtered.shape[1:]}."
        )

    X_loso = np.empty(
        (len(df), *X_train_filtered.shape[1:]),
        dtype=np.float32,
    )
    X_loso[train_mask] = X_train_filtered
    X_loso[test_mask] = X_test_filtered

    return X_loso


# ----------------------------------------------------------------------
# FUNZIONE: VALIDAZIONE DEL DATASET LOSO-READY
# ----------------------------------------------------------------------
def validate_loso_ready_dataset(X_loso, df):
    """
    Verifica struttura, metadata e bilanciamento del dataset completo.

    Le assertion sono specifiche per BNCI2014_001 / BCI Competition IV-2a:
    9 soggetti, 2 sessioni, 4 classi, 576 trial per soggetto.
    """

    required_columns = [
        "subject",
        "session",
        "run",
        "label",
        "label_id",
        "command",
    ]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise KeyError(f"Missing LOSO metadata columns: {missing}")

    if X_loso.ndim != 3:
        raise ValueError(
            "Expected LOSO data with shape (trials, channels, samples), "
            f"got {X_loso.shape}."
        )

    if X_loso.shape[0] != len(df):
        raise ValueError(
            "LOSO EEG and metadata lengths differ: "
            f"{X_loso.shape[0]} vs {len(df)}."
        )

    expected_shape = (5184, len(CHANNEL_NAMES_2A), 1001)
    if X_loso.shape != expected_shape:
        raise ValueError(
            f"Unexpected BNCI2014_001 LOSO shape: {X_loso.shape}; "
            f"expected {expected_shape}."
        )

    if not np.isfinite(X_loso).all():
        raise ValueError("LOSO-ready EEG contains NaN or infinite values.")

    expected_labels = set(range(len(LABEL_TO_INT)))
    found_labels = set(df["label_id"].astype(int).unique())
    if found_labels != expected_labels:
        raise ValueError(
            f"Unexpected LOSO labels: {sorted(found_labels)}; "
            f"expected {sorted(expected_labels)}."
        )

    found_sessions = set(df["session"].astype(str).unique())
    expected_sessions = {"0train", "1test"}
    if found_sessions != expected_sessions:
        raise ValueError(
            f"Unexpected LOSO sessions: {sorted(found_sessions)}; "
            f"expected {sorted(expected_sessions)}."
        )

    subject_counts = df.groupby("subject").size()
    if len(subject_counts) != 9 or not (subject_counts == 576).all():
        raise ValueError(
            "Expected 9 subjects with 576 trials each. Found:\n"
            f"{subject_counts.to_string()}"
        )

    subject_session_counts = df.groupby(["subject", "session"]).size()
    if len(subject_session_counts) != 18 or not (subject_session_counts == 288).all():
        raise ValueError(
            "Expected 288 trials for every subject-session pair. Found:\n"
            f"{subject_session_counts.to_string()}"
        )

    subject_class_counts = df.groupby(["subject", "label_id"]).size()
    if len(subject_class_counts) != 36 or not (subject_class_counts == 144).all():
        raise ValueError(
            "Expected 144 trials for every subject-class pair. Found:\n"
            f"{subject_class_counts.to_string()}"
        )

    subject_session_class_counts = df.groupby(
        ["subject", "session", "label_id"]
    ).size()
    if (
        len(subject_session_class_counts) != 72
        or not (subject_session_class_counts == 72).all()
    ):
        raise ValueError(
            "Expected 72 trials for every subject-session-class combination. "
            "Found:\n"
            f"{subject_session_class_counts.to_string()}"
        )

    print("\n" + "=" * 70)
    print("LOSO-READY DATASET SUMMARY")
    print("=" * 70)
    print(f"X shape: {X_loso.shape}")
    print(f"Subjects: {df['subject'].nunique()}")
    print(f"Sessions: {sorted(df['session'].astype(str).unique())}")
    print(f"Classes: {sorted(df['label_id'].astype(int).unique())}")
    print("Trials per subject:")
    print(subject_counts.to_string())
    print("\nSubject x session table:")
    print(pd.crosstab(df["subject"], df["session"]))
    print("\nSubject x class table:")
    print(pd.crosstab(df["subject"], df["label"]))


# ----------------------------------------------------------------------
# FUNZIONE: SALVATAGGIO DEL DATASET LOSO-READY
# ----------------------------------------------------------------------
def save_loso_ready_dataset(path, X_loso, df):
    """
    Salva tutti i trial MI filtrati 8-30 Hz in un unico file LOSO-ready.

    Il file non contiene statistiche globali di standardizzazione e non
    contiene trasformazioni supervisionate. Le pipeline LOSO dovranno usare
    ``subject_ids`` come gruppi e stimare ogni trasformazione appresa soltanto
    sui soggetti di training della fold corrente.
    """

    metadata = df.copy().reset_index(drop=True)
    metadata.insert(
        0,
        "source_row_index",
        np.arange(len(metadata), dtype=np.int64),
    )

    y_loso = metadata["label_id"].to_numpy(dtype=np.int64)
    subject_ids = metadata["subject"].astype(str).to_numpy(dtype=str)
    session_ids = metadata["session"].astype(str).to_numpy(dtype=str)
    run_ids = metadata["run"].astype(str).to_numpy(dtype=str)
    label_names = metadata["label"].astype(str).to_numpy(dtype=str)
    command_labels = metadata["command"].astype(str).to_numpy(dtype=str)
    source_row_index = metadata["source_row_index"].to_numpy(dtype=np.int64)

    np.savez_compressed(
        path,
        X=X_loso.astype(np.float32),
        y=y_loso,
        subject_ids=subject_ids,
        session_ids=session_ids,
        run_ids=run_ids,
        label_names=label_names,
        command_labels=command_labels,
        source_row_index=source_row_index,
        class_names=CLASS_NAMES,
        command_names=COMMAND_NAMES,
        channel_names=CHANNEL_NAMES_2A,
        sfreq=np.array(SFREQ, dtype=np.float32),
        moabb_fmin=np.array(MOABB_FMIN, dtype=np.float32),
        moabb_fmax=np.array(MOABB_FMAX, dtype=np.float32),
        project_fmin=np.array(PROJECT_FMIN, dtype=np.float32),
        project_fmax=np.array(PROJECT_FMAX, dtype=np.float32),
        is_standardized=np.array(False),
        grouping_variable=np.array("subject_ids"),
        recommended_splitter=np.array("LeaveOneGroupOut"),
        label_to_int_keys=np.array(list(LABEL_TO_INT.keys())),
        label_to_int_values=np.array(list(LABEL_TO_INT.values()), dtype=np.int64),
        label_to_command_keys=np.array(list(LABEL_TO_COMMAND.keys())),
        label_to_command_values=np.array(list(LABEL_TO_COMMAND.values())),
        description=np.array(
            "LOSO-ready BNCI2014_001 Motor Imagery epochs. All 5184 trials are "
            f"included in original MOABB metadata order and restricted to the "
            f"{PROJECT_FMIN}-{PROJECT_FMAX} Hz project band. No global or "
            "sample-wise standardization, CSP, feature selection, calibration, "
            "or model fitting has been applied. Use subject_ids as groups and "
            "fit every learned transformation inside each LOSO fold."
        ),
    )

    metadata.to_csv(OUTPUT_DIR / LOSO_METADATA_FILENAME, index=False)

    print("\nSaved LOSO-ready files:")
    print(f"- {path}")
    print(f"- {OUTPUT_DIR / LOSO_METADATA_FILENAME}")


# ----------------------------------------------------------------------
# FUNZIONE: SALVATAGGIO DEI DATI
# ----------------------------------------------------------------------
def save_processed_data(
    X_train_base,
    X_test_base,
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

    1. bciciv2a_moabb_base_split.npz
       Split cross-session ottenuto dal paradigma MOABB MotorImagery.
       Non è continuous raw EEG, ma epoched paradigm-level EEG.

    2. bciciv2a_csp_ready.npz
       Epoche MOABB ulteriormente ristrette alla banda 8-30 Hz.
       Nessuna standardizzazione sample-wise.
       Versione consigliata per FBCSP e Riemannian methods.

    3. bciciv2a_preprocessed.npz
       Epoche MOABB ulteriormente ristrette alla banda 8-30 Hz
       e standardizzate usando solo statistiche del training set.
       Versione compatibile con baseline raw-flatten/deep.
    """

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    save_npz_dataset(
        OUTPUT_DIR / BASE_SPLIT_FILENAME,
        X_train=X_train_base,
        y_train=y_train,
        X_test=X_test_base,
        y_test=y_test,
        meta_train=meta_train,
        meta_test=meta_test,
        description=(
            "Cross-session split obtained from the MOABB MotorImagery paradigm "
            "before project-level preprocessing. These data should be interpreted "
            "as MOABB-paradigm epoched EEG, not as continuous raw EEG recordings. "
            f"MOABB MotorImagery band: {MOABB_FMIN}-{MOABB_FMAX} Hz."
        ),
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
            "CSP/FBCSP-ready split: MOABB MotorImagery epochs further restricted "
            f"to the {PROJECT_FMIN}-{PROJECT_FMAX} Hz mu/beta range using a "
            "project-level band-pass filter. No sample-wise standardization is "
            "applied, preserving covariance structure for CSP, FBCSP and "
            "Riemannian methods."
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
            "Preprocessed split: MOABB MotorImagery epochs further restricted "
            f"to the {PROJECT_FMIN}-{PROJECT_FMAX} Hz mu/beta range and "
            "standardized using training-session statistics only. This "
            "representation is used by the flattened time-domain baseline "
            "and deep learning-compatible pipelines."
        ),
        train_mean=train_mean,
        train_std=train_std,
    )

    meta_train.to_csv(OUTPUT_DIR / "meta_train.csv", index=False)
    meta_test.to_csv(OUTPUT_DIR / "meta_test.csv", index=False)

    print("\nSaved files:")
    print(f"- {OUTPUT_DIR / BASE_SPLIT_FILENAME}")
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
    load -> encode -> cross-session split -> project-level filter ->
    standardize cross-session output -> save -> build LOSO-ready output.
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
    validate_subject_session_balance(meta_train, meta_test)

    # Manteniamo una copia dello split MOABB di base prima del preprocessing
    # project-level. Non è raw continuous EEG: è MOABB-paradigm epoched EEG.
    X_train_base = X_train.copy().astype(np.float32)
    X_test_base = X_test.copy().astype(np.float32)

    # --------------------------------------------------------------
    # 4. Versione CSP-ready:
    #    project-level band-pass 8-30 Hz, senza standardizzazione
    # --------------------------------------------------------------
    if PROJECT_APPLY_BANDPASS:
        print(
            f"\nApplying project-level band-pass filter: "
            f"{PROJECT_FMIN}-{PROJECT_FMAX} Hz"
        )
        X_train_csp = apply_project_bandpass_filter(X_train_base)
        X_test_csp = apply_project_bandpass_filter(X_test_base)
    else:
        X_train_csp = X_train_base.copy()
        X_test_csp = X_test_base.copy()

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
    print(f"- MOABB base split: {X_train_base.shape}, {X_test_base.shape}")
    print(f"- CSP-ready split:  {X_train_csp.shape}, {X_test_csp.shape}")
    print(f"- Standardized:     {X_train_std.shape}, {X_test_std.shape}")

    # --------------------------------------------------------------
    # 7. Salvataggio su disco
    # --------------------------------------------------------------
    save_processed_data(
        X_train_base=X_train_base,
        X_test_base=X_test_base,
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

    # --------------------------------------------------------------
    # 8. Ricostruzione e salvataggio del dataset completo LOSO-ready
    # --------------------------------------------------------------
    # Gli output cross-session sono già stati scritti su disco. Liberiamo le
    # copie che non servono più prima di allocare l'array completo da 5184 trial.
    del X, y, X_train, X_test, X_train_base, X_test_base
    del X_train_std, X_test_std, train_mean, train_std
    del y_train, y_test, meta_train, meta_test

    X_loso = reassemble_loso_ready_epochs(
        X_train_filtered=X_train_csp,
        X_test_filtered=X_test_csp,
        df=df,
    )
    del X_train_csp, X_test_csp

    validate_loso_ready_dataset(X_loso, df)
    save_loso_ready_dataset(
        OUTPUT_DIR / LOSO_READY_FILENAME,
        X_loso=X_loso,
        df=df,
    )


# ----------------------------------------------------------------------
# ENTRY POINT DELLO SCRIPT
# ----------------------------------------------------------------------
if __name__ == "__main__":
    main()