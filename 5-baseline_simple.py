# ======================================================================
# SIMPLE BASELINE FOR BCIC IV-2a
# ======================================================================
# Questo script implementa una baseline molto semplice per il task
# di classificazione 4-class Motor Imagery.
#
# Pipeline:
# 1. Carica i dati preprocessati salvati in precedenza
# 2. Converte ogni trial EEG (channels x samples) in un vettore 1D
# 3. Allena una Logistic Regression multiclass
# 4. Valuta le performance su test set
#
# Obiettivo:
# ottenere una baseline iniziale da usare come riferimento metodologico
# prima di passare a FBCSP, Riemannian methods ed EEGNet
# ======================================================================


# ----------------------------------------------------------------------
# IMPORT DELLE LIBRERIE
# ----------------------------------------------------------------------

# pathlib serve per gestire i path dei file
from pathlib import Path

# numpy serve per lavorare con gli array salvati in formato .npz
import numpy as np

# pandas serve per salvare e organizzare alcuni risultati
import pandas as pd

# matplotlib e seaborn servono per la confusion matrix
import matplotlib.pyplot as plt
import seaborn as sns

# sklearn: modello e metriche
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
)


# ----------------------------------------------------------------------
# PATH DI INPUT E OUTPUT
# ----------------------------------------------------------------------

# File dei dati preprocessati creato nello step precedente
DATA_PATH = Path("processed") / "bciciv2a_preprocessed.npz"

# Cartella dove salvare risultati e figure
OUTPUT_DIR = Path("results") / "baseline_simple"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Nomi delle classi nell'ordine coerente con LABEL_TO_INT
CLASS_NAMES = ["left_hand", "right_hand", "feet", "tongue"]


# ----------------------------------------------------------------------
# FUNZIONE: CARICAMENTO DATI
# ----------------------------------------------------------------------
def load_processed_data():
    """
    Carica i dati preprocessati dal file .npz.

    Returns
    -------
    X_train : np.ndarray
        Training data, shape (n_train, n_channels, n_samples)
    y_train : np.ndarray
        Training labels
    X_test : np.ndarray
        Test data, shape (n_test, n_channels, n_samples)
    y_test : np.ndarray
        Test labels
    """

    # Carica il file compresso .npz
    data = np.load(DATA_PATH)

    # Estrae i quattro array principali
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    return X_train, y_train, X_test, y_test


# ----------------------------------------------------------------------
# FUNZIONE: RESHAPE DEI TRIAL
# ----------------------------------------------------------------------
def flatten_trials(X):
    """
    Converte ogni trial EEG da matrice (channels x samples)
    a vettore 1D.

    Parameters
    ----------
    X : np.ndarray
        Array shape (n_trials, n_channels, n_samples)

    Returns
    -------
    X_flat : np.ndarray
        Array shape (n_trials, n_channels * n_samples)
    """

    # Numero di trial
    n_trials = X.shape[0]

    # Flatten completo dei trial
    X_flat = X.reshape(n_trials, -1)

    return X_flat


# ----------------------------------------------------------------------
# FUNZIONE: TRAIN DEL MODELLO
# ----------------------------------------------------------------------
def train_logistic_regression(X_train, y_train):
    """
    Allena una Logistic Regression multiclass.
    """

    model = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    return model


# ----------------------------------------------------------------------
# FUNZIONE: VALUTAZIONE
# ----------------------------------------------------------------------
def evaluate_model(model, X_test, y_test):
    """
    Calcola metriche di valutazione sul test set.

    Parameters
    ----------
    model : fitted sklearn model
        Modello già addestrato
    X_test : np.ndarray
        Test features
    y_test : np.ndarray
        Test labels

    Returns
    -------
    results : dict
        Dizionario con metriche e output utili
    """

    # Predizioni discrete
    y_pred = model.predict(X_test)

    # Probabilità di classe
    y_prob = model.predict_proba(X_test)

    # Metriche principali
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    kappa = cohen_kappa_score(y_test, y_pred)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # Classification report testuale
    report = classification_report(
        y_test,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4
    )

    results = {
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "kappa": kappa,
        "confusion_matrix": cm,
        "classification_report": report,
    }

    return results


# ----------------------------------------------------------------------
# FUNZIONE: STAMPA RISULTATI
# ----------------------------------------------------------------------
def print_results(results):
    """
    Stampa le metriche in modo leggibile.
    """

    print("\n" + "=" * 70)
    print("SIMPLE BASELINE RESULTS")
    print("=" * 70)

    print(f"Accuracy:           {results['accuracy']:.4f}")
    print(f"Balanced Accuracy:  {results['balanced_accuracy']:.4f}")
    print(f"Macro F1-score:     {results['macro_f1']:.4f}")
    print(f"Cohen's Kappa:      {results['kappa']:.4f}")

    print("\nClassification Report:")
    print(results["classification_report"])


# ----------------------------------------------------------------------
# FUNZIONE: CONFUSION MATRIX PLOT
# ----------------------------------------------------------------------
def plot_confusion_matrix(cm):
    """
    Salva la confusion matrix come immagine.
    """

    plt.figure(figsize=(7, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )
    plt.title("Confusion Matrix - Simple Baseline")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# FUNZIONE: SALVATAGGIO RISULTATI
# ----------------------------------------------------------------------
def save_results(results):
    """
    Salva metriche e report su file.
    """

    # Salvataggio metriche in CSV
    metrics_df = pd.DataFrame([{
        "accuracy": results["accuracy"],
        "balanced_accuracy": results["balanced_accuracy"],
        "macro_f1": results["macro_f1"],
        "kappa": results["kappa"],
    }])
    metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    # Salvataggio report testuale
    with open(OUTPUT_DIR / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(results["classification_report"])

    # Salvataggio confusion matrix numerica
    cm_df = pd.DataFrame(
        results["confusion_matrix"],
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    )
    cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")


# ----------------------------------------------------------------------
# FUNZIONE PRINCIPALE
# ----------------------------------------------------------------------
def main():
    """
    Esegue l'intera pipeline della baseline semplice.
    """

    # --------------------------------------------------------------
    # 1. Caricamento dati preprocessati
    # --------------------------------------------------------------
    X_train, y_train, X_test, y_test = load_processed_data()

    print("Loaded preprocessed data successfully.")
    print("Original X_train shape:", X_train.shape)
    print("Original X_test shape: ", X_test.shape)

    # --------------------------------------------------------------
    # 2. Flatten dei trial
    # --------------------------------------------------------------
    X_train_flat = flatten_trials(X_train)
    X_test_flat = flatten_trials(X_test)

    print("Flattened X_train shape:", X_train_flat.shape)
    print("Flattened X_test shape: ", X_test_flat.shape)

    # --------------------------------------------------------------
    # 3. Training del modello
    # --------------------------------------------------------------
    print("\nTraining Logistic Regression baseline...")
    model = train_logistic_regression(X_train_flat, y_train)

    # --------------------------------------------------------------
    # 4. Valutazione
    # --------------------------------------------------------------
    results = evaluate_model(model, X_test_flat, y_test)

    # --------------------------------------------------------------
    # 5. Stampa risultati
    # --------------------------------------------------------------
    print_results(results)

    # --------------------------------------------------------------
    # 6. Salvataggio risultati
    # --------------------------------------------------------------
    plot_confusion_matrix(results["confusion_matrix"])
    save_results(results)

    print(f"\nResults saved in: {OUTPUT_DIR.resolve()}")


# ----------------------------------------------------------------------
# ENTRY POINT
# ----------------------------------------------------------------------
if __name__ == "__main__":
    main()