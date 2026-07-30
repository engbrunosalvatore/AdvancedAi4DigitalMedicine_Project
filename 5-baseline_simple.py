# ======================================================================
# 5-SIMPLE TIME-DOMAIN BASELINES FOR BCI COMPETITION IV-2a
# ======================================================================
# Project:
# EEG-Based Assistive Command Selection in Digital Medicine
#
# Questo script implementa due baseline per il task 4-class Motor Imagery:
#
# 1. Logistic Regression
#    Baseline lineare su trial EEG flatten.
#
# 2. XGBoost
#    Baseline non-lineare tree-based sullo stesso input flatten.
#
# Pipeline:
# 1. Carica processed/bciciv2a_preprocessed.npz
# 2. Usa la versione 8-30 Hz + standardizzazione train-only
# 3. Converte ogni trial EEG (channels x samples) in un vettore 1D
# 4. Allena Logistic Regression e XGBoost
# 5. Valuta entrambi sul test set cross-session
# 6. Salva metriche, confusion matrix, report e predizioni
#
# Nota metodologica:
# Queste baseline non usano feature extraction EEG-specifica come CSP,
# FBCSP, covariance features o tangent space projection.
# Servono come riferimento iniziale per valutare il beneficio di
# rappresentazioni più strutturate.
#
# Uso:
#   python 5-baseline_simple.py
# ======================================================================


from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    cohen_kappa_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)
from sklearn.preprocessing import label_binarize

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


# ----------------------------------------------------------------------
# PATH
# ----------------------------------------------------------------------

DATA_PATH = Path("processed") / "bciciv2a_preprocessed.npz"

OUTPUT_DIR = Path("results") / "baseline_simple"


# ----------------------------------------------------------------------
# PARAMETRI
# ----------------------------------------------------------------------

RANDOM_STATE = 42

LOGREG_PARAMS = {
    "penalty": "l2",
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 2000,
    "n_jobs": -1,
}

XGBOOST_PARAMS = {
    "objective": "multi:softprob",
    "eval_metric": "mlogloss",
    "n_estimators": 300,
    "max_depth": 3,
    "learning_rate": 0.03,
    "subsample": 0.8,
    "colsample_bytree": 0.5,
    "reg_lambda": 5.0,
    "reg_alpha": 0.0,
    "tree_method": "hist",
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "verbosity": 1,
}


# ----------------------------------------------------------------------
# PRINT UTILITIES
# ----------------------------------------------------------------------

def print_header(title: str) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def print_subheader(title: str) -> None:
    print("\n" + "-" * 80)
    print(title)
    print("-" * 80)


def print_kv(key: str, value) -> None:
    print(f"{key:<35}: {value}")


def describe_array(name: str, arr: np.ndarray) -> None:
    print_subheader(f"Array summary: {name}")
    print_kv("shape", arr.shape)
    print_kv("dtype", arr.dtype)
    print_kv("min", f"{np.min(arr):.6f}")
    print_kv("max", f"{np.max(arr):.6f}")
    print_kv("mean", f"{np.mean(arr):.6f}")
    print_kv("std", f"{np.std(arr):.6f}")


def describe_labels(name: str, labels: np.ndarray, class_names, command_names) -> None:
    print_subheader(f"Label distribution: {name}")

    values, counts = np.unique(labels, return_counts=True)

    for value, count in zip(values, counts):
        value_int = int(value)
        class_name = class_names[value_int]
        command_name = command_names[value_int]
        print(
            f"label {value_int} | {class_name:<10} -> "
            f"{command_name:<8} : {count} trials"
        )

    print_kv("total labels", len(labels))


def elapsed(start_time: float) -> str:
    return f"{time.time() - start_time:.2f} s"


# ----------------------------------------------------------------------
# UTILITY
# ----------------------------------------------------------------------

def npz_string(value):
    """
    Converte stringhe salvate in .npz in stringhe Python leggibili.
    """

    if isinstance(value, np.ndarray):
        if value.shape == ():
            return str(value.item())
        return str(value)

    return str(value)


def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print_kv("Output directory", OUTPUT_DIR.resolve())


# ----------------------------------------------------------------------
# LOAD DATA
# ----------------------------------------------------------------------

def load_processed_data():
    """
    Carica i dati preprocessati dal file .npz.
    """

    print_header("STEP 1 - LOADING PREPROCESSED DATA")

    print_kv("Expected input file", DATA_PATH)
    print_kv("Absolute input path", DATA_PATH.resolve())

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Could not find {DATA_PATH}. "
            "Run 4-split_and_preprocess.py before this script."
        )

    print("Input file found. Loading .npz file...")

    data = np.load(DATA_PATH, allow_pickle=True)

    print("\nKeys available in the .npz file:")
    for key in data.files:
        print(f"  - {key}")

    X_train = data["X_train"]
    y_train = data["y_train"].astype(int)
    X_test = data["X_test"]
    y_test = data["y_test"].astype(int)

    if "class_names" in data:
        class_names = [str(x) for x in data["class_names"]]
    else:
        class_names = ["left_hand", "right_hand", "feet", "tongue"]

    if "command_names" in data:
        command_names = [str(x) for x in data["command_names"]]
    else:
        command_names = ["LEFT", "RIGHT", "STOP", "CONFIRM"]

    description = npz_string(data["description"]) if "description" in data else ""

    print_subheader("Loaded metadata")
    print_kv("description", description)
    print_kv("class_names", class_names)
    print_kv("command_names", command_names)

    describe_array("X_train", X_train)
    describe_array("X_test", X_test)
    describe_labels("y_train", y_train, class_names, command_names)
    describe_labels("y_test", y_test, class_names, command_names)

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "class_names": class_names,
        "command_names": command_names,
        "description": description,
    }


# ----------------------------------------------------------------------
# VALIDATION
# ----------------------------------------------------------------------

def validate_data(X_train, y_train, X_test, y_test, class_names):
    """
    Controlla consistenza di shape e label.
    """

    print_header("STEP 2 - VALIDATING DATA CONSISTENCY")

    print("Checking that train/test arrays are 3D...")
    if X_train.ndim != 3 or X_test.ndim != 3:
        raise ValueError(
            f"Expected 3D arrays, got {X_train.shape} and {X_test.shape}."
        )
    print("OK: X_train and X_test are 3D arrays.")

    print("Checking that train/test trial shapes match...")
    if X_train.shape[1:] != X_test.shape[1:]:
        raise ValueError(
            f"Train/test trial shape mismatch: "
            f"{X_train.shape[1:]} vs {X_test.shape[1:]}"
        )
    print(f"OK: trial shape is {X_train.shape[1:]} for both train and test.")

    print("Checking X/y lengths...")
    if X_train.shape[0] != len(y_train):
        raise ValueError("X_train and y_train have inconsistent lengths.")

    if X_test.shape[0] != len(y_test):
        raise ValueError("X_test and y_test have inconsistent lengths.")
    print("OK: X/y lengths are consistent.")

    n_classes = len(class_names)
    expected_labels = set(range(n_classes))

    print("Checking train labels...")
    train_labels = set(np.unique(y_train))
    if train_labels != expected_labels:
        raise ValueError(
            f"Unexpected train labels: {sorted(train_labels)}. "
            f"Expected: {sorted(expected_labels)}."
        )
    print(f"OK: train labels are {sorted(train_labels)}.")

    print("Checking test labels...")
    test_labels = set(np.unique(y_test))
    if test_labels != expected_labels:
        raise ValueError(
            f"Unexpected test labels: {sorted(test_labels)}. "
            f"Expected: {sorted(expected_labels)}."
        )
    print(f"OK: test labels are {sorted(test_labels)}.")

    print("\nValidation completed successfully.")


# ----------------------------------------------------------------------
# FLATTEN
# ----------------------------------------------------------------------

def flatten_trials(X):
    """
    Converte ogni trial EEG da channels x samples a vettore 1D.
    """

    if X.ndim != 3:
        raise ValueError(f"Expected 3D array, got shape {X.shape}")

    n_trials, n_channels, n_samples = X.shape

    print_kv("n_trials", n_trials)
    print_kv("n_channels", n_channels)
    print_kv("n_samples", n_samples)
    print_kv("flattened features", n_channels * n_samples)

    return X.reshape(n_trials, -1)


# ----------------------------------------------------------------------
# MODELS
# ----------------------------------------------------------------------

def build_models(n_classes):
    """
    Costruisce i modelli baseline.
    """

    print_header("STEP 4 - BUILDING BASELINE MODELS")

    print_kv("Number of classes", n_classes)
    print_kv("XGBoost available", XGBOOST_AVAILABLE)

    models = {}

    models["logistic_regression"] = {
        "display_name": "Flattened Time-Domain Logistic Regression",
        "model": LogisticRegression(**LOGREG_PARAMS),
        "params": LOGREG_PARAMS,
    }

    print("\nAdded model: logistic_regression")
    print("Parameters:")
    print(json.dumps(LOGREG_PARAMS, indent=4))

    if XGBOOST_AVAILABLE:
        xgb_params = XGBOOST_PARAMS.copy()
        xgb_params["num_class"] = n_classes

        models["xgboost"] = {
            "display_name": "Flattened Time-Domain XGBoost",
            "model": XGBClassifier(**xgb_params),
            "params": xgb_params,
        }

        print("\nAdded model: xgboost")
        print("Parameters:")
        print(json.dumps(xgb_params, indent=4))
    else:
        print(
            "\nWARNING: xgboost is not installed. "
            "Only Logistic Regression will be executed."
        )
        print("To install XGBoost:")
        print("  pip install xgboost")

    return models


# ----------------------------------------------------------------------
# METRICS
# ----------------------------------------------------------------------

def compute_multiclass_auc(y_true, y_prob, n_classes):
    """
    Calcola ROC-AUC multiclass macro One-vs-Rest.
    """

    y_true_bin = label_binarize(y_true, classes=np.arange(n_classes))

    auc = roc_auc_score(
        y_true_bin,
        y_prob,
        average="macro",
        multi_class="ovr",
    )

    return auc


def evaluate_model(model, X_test, y_test, class_names):
    """
    Valuta un modello sul test set.
    """

    n_classes = len(class_names)

    print("Generating hard predictions with model.predict(...)")
    y_pred = model.predict(X_test).astype(int)

    print("Generating class probabilities with model.predict_proba(...)")
    y_prob = model.predict_proba(X_test)

    print_kv("y_pred shape", y_pred.shape)
    print_kv("y_prob shape", y_prob.shape)

    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    kappa = cohen_kappa_score(y_test, y_pred)
    auc = compute_multiclass_auc(y_test, y_prob, n_classes)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(n_classes),
    )

    cm_norm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(n_classes),
        normalize="true",
    )

    report_text = classification_report(
        y_test,
        y_pred,
        labels=np.arange(n_classes),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=np.arange(n_classes),
        target_names=class_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    return {
        "y_pred": y_pred,
        "y_prob": y_prob,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "kappa": kappa,
        "auc": auc,
        "confusion_matrix": cm,
        "confusion_matrix_normalized": cm_norm,
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
    }


# ----------------------------------------------------------------------
# PRINT RESULTS
# ----------------------------------------------------------------------

def print_results(model_name, results):
    """
    Stampa i risultati di un modello.
    """

    print("\n" + "=" * 80)
    print(f"RESULTS - {model_name}")
    print("=" * 80)

    print(f"Accuracy:           {results['accuracy']:.4f}")
    print(f"Balanced Accuracy:  {results['balanced_accuracy']:.4f}")
    print(f"Macro F1-score:     {results['macro_f1']:.4f}")
    print(f"Cohen's Kappa:      {results['kappa']:.4f}")
    print(f"ROC-AUC macro OvR:  {results['auc']:.4f}")

    print("\nConfusion matrix:")
    print(results["confusion_matrix"])

    print("\nNormalized confusion matrix:")
    print(np.round(results["confusion_matrix_normalized"], 4))

    print("\nClassification Report:")
    print(results["classification_report_text"])


# ----------------------------------------------------------------------
# PLOTS
# ----------------------------------------------------------------------

def plot_confusion_matrix(cm, class_names, output_path, title, normalized=False):
    """
    Salva la confusion matrix come immagine.
    """

    print(f"Saving confusion matrix plot: {output_path}")

    plt.figure(figsize=(7, 6))

    fmt = ".2f" if normalized else "d"

    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True,
    )

    plt.title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_metric_comparison(comparison_df):
    """
    Salva un barplot semplice per confrontare i modelli.
    """

    print(f"Saving global metric comparison plot: {OUTPUT_DIR / 'model_comparison.png'}")

    metrics = ["accuracy", "balanced_accuracy", "macro_f1", "kappa", "auc"]

    plot_df = comparison_df.melt(
        id_vars="model_key",
        value_vars=metrics,
        var_name="metric",
        value_name="value",
    )

    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=plot_df,
        x="metric",
        y="value",
        hue="model_key",
    )

    plt.ylim(0, 1)
    plt.title("Baseline Model Comparison")
    plt.xlabel("Metric")
    plt.ylabel("Score")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "model_comparison.png", dpi=300)
    plt.close()


# ----------------------------------------------------------------------
# SAVE RESULTS
# ----------------------------------------------------------------------

def save_single_model_results(
    model_key,
    display_name,
    params,
    results,
    y_test,
    class_names,
    command_names,
    dataset_description,
):
    """
    Salva risultati specifici per un singolo modello.
    """

    print_header(f"STEP 7 - SAVING RESULTS FOR {model_key}")

    model_dir = OUTPUT_DIR / model_key
    model_dir.mkdir(parents=True, exist_ok=True)

    print_kv("Model output directory", model_dir.resolve())

    metrics = {
        "model_key": model_key,
        "model": display_name,
        "accuracy": results["accuracy"],
        "balanced_accuracy": results["balanced_accuracy"],
        "macro_f1": results["macro_f1"],
        "kappa": results["kappa"],
        "auc": results["auc"],
        "n_classes": len(class_names),
        "dataset_path": str(DATA_PATH),
    }

    metrics_csv = model_dir / "metrics.csv"
    metrics_json = model_dir / "metrics.json"

    print(f"Saving metrics CSV: {metrics_csv}")
    pd.DataFrame([metrics]).to_csv(metrics_csv, index=False)

    print(f"Saving metrics JSON: {metrics_json}")
    with open(metrics_json, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    report_txt = model_dir / "classification_report.txt"
    report_csv = model_dir / "classification_report.csv"

    print(f"Saving classification report TXT: {report_txt}")
    with open(report_txt, "w", encoding="utf-8") as f:
        f.write(results["classification_report_text"])

    print(f"Saving classification report CSV: {report_csv}")
    report_df = pd.DataFrame(results["classification_report_dict"]).transpose()
    report_df.to_csv(report_csv)

    cm_csv = model_dir / "confusion_matrix.csv"
    cm_norm_csv = model_dir / "confusion_matrix_normalized.csv"

    print(f"Saving confusion matrix CSV: {cm_csv}")
    cm_df = pd.DataFrame(
        results["confusion_matrix"],
        index=class_names,
        columns=class_names,
    )
    cm_df.to_csv(cm_csv)

    print(f"Saving normalized confusion matrix CSV: {cm_norm_csv}")
    cm_norm_df = pd.DataFrame(
        results["confusion_matrix_normalized"],
        index=class_names,
        columns=class_names,
    )
    cm_norm_df.to_csv(cm_norm_csv)

    plot_confusion_matrix(
        cm=results["confusion_matrix"],
        class_names=class_names,
        output_path=model_dir / "confusion_matrix.png",
        title=f"Confusion Matrix - {display_name}",
        normalized=False,
    )

    plot_confusion_matrix(
        cm=results["confusion_matrix_normalized"],
        class_names=class_names,
        output_path=model_dir / "confusion_matrix_normalized.png",
        title=f"Normalized Confusion Matrix - {display_name}",
        normalized=True,
    )

    print("Building predictions dataframe...")

    predictions_df = pd.DataFrame({
        "y_true": y_test,
        "y_pred": results["y_pred"],
        "true_label": [class_names[int(i)] for i in y_test],
        "pred_label": [class_names[int(i)] for i in results["y_pred"]],
        "true_command": [command_names[int(i)] for i in y_test],
        "pred_command": [command_names[int(i)] for i in results["y_pred"]],
    })

    for class_idx, class_name in enumerate(class_names):
        predictions_df[f"prob_{class_name}"] = results["y_prob"][:, class_idx]

    predictions_path = model_dir / "predictions.csv"
    print(f"Saving predictions CSV: {predictions_path}")
    predictions_df.to_csv(predictions_path, index=False)

    config = {
        "model_key": model_key,
        "model_name": display_name,
        "model_params": params,
        "input_file": str(DATA_PATH),
        "dataset_description": dataset_description,
        "class_names": class_names,
        "command_names": command_names,
        "representation": (
            "Flattened time-domain EEG epochs from "
            "bciciv2a_preprocessed.npz."
        ),
    }

    config_path = model_dir / "config.json"
    print(f"Saving config JSON: {config_path}")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    print("Model-specific outputs saved successfully.")


def save_comparison(all_metrics):
    """
    Salva tabella comparativa complessiva.
    """

    print_header("STEP 8 - SAVING GLOBAL MODEL COMPARISON")

    comparison_df = pd.DataFrame(all_metrics)

    comparison_csv = OUTPUT_DIR / "model_comparison.csv"
    comparison_json = OUTPUT_DIR / "model_comparison.json"

    print("Global comparison table:")
    print(comparison_df)

    print(f"\nSaving comparison CSV: {comparison_csv}")
    comparison_df.to_csv(comparison_csv, index=False)

    print(f"Saving comparison JSON: {comparison_json}")
    with open(comparison_json, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=4)

    plot_metric_comparison(comparison_df)

    print("Global comparison outputs saved successfully.")


# ----------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------

def main():
    """
    Esegue l'intera pipeline delle baseline semplici.
    """

    script_start = time.time()

    print_header("5-SIMPLE TIME-DOMAIN BASELINES")
    print("This script trains Logistic Regression and XGBoost on flattened EEG epochs.")
    print("Input representation: preprocessed EEG trial -> flattened 1D vector.")
    print("No CSP/FBCSP/covariance/tangent-space/deep feature extraction is used.")

    print_header("STEP 0 - PREPARING OUTPUT DIRECTORY")
    ensure_output_dir()

    # --------------------------------------------------------------
    # 1. Load data
    # --------------------------------------------------------------
    data = load_processed_data()

    X_train = data["X_train"]
    y_train = data["y_train"]
    X_test = data["X_test"]
    y_test = data["y_test"]
    class_names = data["class_names"]
    command_names = data["command_names"]
    dataset_description = data["description"]

    # --------------------------------------------------------------
    # 2. Validate data
    # --------------------------------------------------------------
    validate_data(X_train, y_train, X_test, y_test, class_names)

    # --------------------------------------------------------------
    # 3. Flatten
    # --------------------------------------------------------------
    print_header("STEP 3 - FLATTENING EEG TRIALS")
    print("Each EEG trial is converted from (channels, samples) to one vector.")

    print_subheader("Flattening X_train")
    X_train_flat = flatten_trials(X_train)

    print_subheader("Flattening X_test")
    X_test_flat = flatten_trials(X_test)

    describe_array("X_train_flat", X_train_flat)
    describe_array("X_test_flat", X_test_flat)

    # --------------------------------------------------------------
    # 4. Build models
    # --------------------------------------------------------------
    n_classes = len(class_names)
    models = build_models(n_classes)

    all_metrics = []

    # --------------------------------------------------------------
    # 5. Train and evaluate each model
    # --------------------------------------------------------------
    for model_key, model_info in models.items():
        display_name = model_info["display_name"]
        model = model_info["model"]
        params = model_info["params"]

        print_header(f"STEP 5 - TRAINING MODEL: {display_name}")
        print_kv("model_key", model_key)
        print_kv("train shape", X_train_flat.shape)
        print_kv("test shape", X_test_flat.shape)

        train_start = time.time()
        model.fit(X_train_flat, y_train)
        print(f"Training completed in {elapsed(train_start)}.")

        print_header(f"STEP 6 - EVALUATING MODEL: {display_name}")
        eval_start = time.time()

        results = evaluate_model(
            model=model,
            X_test=X_test_flat,
            y_test=y_test,
            class_names=class_names,
        )

        print(f"Evaluation completed in {elapsed(eval_start)}.")
        print_results(display_name, results)

        save_single_model_results(
            model_key=model_key,
            display_name=display_name,
            params=params,
            results=results,
            y_test=y_test,
            class_names=class_names,
            command_names=command_names,
            dataset_description=dataset_description,
        )

        all_metrics.append({
            "model_key": model_key,
            "model": display_name,
            "accuracy": results["accuracy"],
            "balanced_accuracy": results["balanced_accuracy"],
            "macro_f1": results["macro_f1"],
            "kappa": results["kappa"],
            "auc": results["auc"],
        })

    # --------------------------------------------------------------
    # 6. Save global comparison
    # --------------------------------------------------------------
    save_comparison(all_metrics)

    print_header("DONE")
    print(f"All results saved in: {OUTPUT_DIR.resolve()}")
    print(f"Total runtime: {elapsed(script_start)}")


# ----------------------------------------------------------------------
# ENTRY POINT
# ----------------------------------------------------------------------

if __name__ == "__main__":
    main()