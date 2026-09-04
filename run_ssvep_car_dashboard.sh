#!/usr/bin/env bash
set -Eeuo pipefail

# ======================================================================
# LAUNCHER X11 — 22c SSVEPFORMER OFFLINE CAR REPLAY
# ======================================================================
# Eseguire dentro un'allocazione Slurm GPU ottenuta da una sessione SSH
# con X11 forwarding. Il launcher usa il fold LOSO del soggetto richiesto
# e l'ensemble dei seed 42, 43 e 44.
#
# Variabili facoltative:
#   SUBJECT_ID=9
#   MAX_TRIALS=72
#   SECONDS_PER_TRIAL=1.5
#   COMMAND_HOLD_SECONDS=0.75
#   START_PAUSED=0
#   DEVICE=cuda
#   THRESHOLD=""
#   THRESHOLD_SOURCE=none
# ======================================================================

PROJECT_DIR="/mnt/beegfs/sbruno/AdvancedAi4DigitalMedicine_Project"
SCRIPT="22c-ssvepformer_car_replay_simulator.py"
DATA_PATH="ssvep_processed_nakanishi2015/ssvep_dataset_raw_trials.npz"
METADATA="ssvep_processed_nakanishi2015/ssvep_trial_metadata.csv"
INVENTORY="results_new/dataset_inventory/ssvep/nakanishi2015/dataset_manifest.json"
MODEL_SCRIPT="21b-ssvepformer_paperlike.py"
MAPPING="ssvep_car_command_mapping_nakanishi12.json"
MODEL_ROOT="${MODEL_ROOT:-results_new/ssvep/ssvepformer/nakanishi2015_loso_seed42_44}"
SUBJECT_ID="${SUBJECT_ID:-9}"
MAX_TRIALS="${MAX_TRIALS:-72}"
SECONDS_PER_TRIAL="${SECONDS_PER_TRIAL:-1.5}"
COMMAND_HOLD_SECONDS="${COMMAND_HOLD_SECONDS:-0.75}"
START_PAUSED="${START_PAUSED:-0}"
DEVICE="${DEVICE:-cuda}"
THRESHOLD="${THRESHOLD:-}"
THRESHOLD_SOURCE="${THRESHOLD_SOURCE:-none}"
OUTPUT_DIR="${OUTPUT_DIR:-results_new/ssvep/simulators/car_subject${SUBJECT_ID}_gui}"

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Errore: eseguire il launcher dentro un job Slurm GPU."
    exit 1
fi

if [[ -z "${DISPLAY:-}" ]]; then
    echo "Errore: DISPLAY non impostato."
    echo "Aprire MobaXterm con X server attivo e collegarsi con X11 forwarding."
    exit 1
fi

module load anaconda/3
source /hpc/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate ssvep-research
cd "$PROJECT_DIR"

unit_candidates=(
  "$MODEL_ROOT"/loso/fold_*_subject_"$SUBJECT_ID"
  "$MODEL_ROOT"/fold_*_subject_"$SUBJECT_ID"
)

UNIT_DIR=""
for candidate in "${unit_candidates[@]}"; do
    if [[ -d "$candidate" ]]; then
        UNIT_DIR="$candidate"
        break
    fi
done

if [[ -z "$UNIT_DIR" ]]; then
    echo "Errore: fold LOSO del soggetto $SUBJECT_ID non trovato sotto $MODEL_ROOT."
    exit 1
fi

required_files=(
  "$SCRIPT"
  "$DATA_PATH"
  "$METADATA"
  "$INVENTORY"
  "$MODEL_SCRIPT"
  "$MAPPING"
  "$UNIT_DIR/seed_42/final_model_checkpoint.pt"
  "$UNIT_DIR/seed_43/final_model_checkpoint.pt"
  "$UNIT_DIR/seed_44/final_model_checkpoint.pt"
  "$UNIT_DIR/seed_42/split_registry.csv"
)

missing=0
for file in "${required_files[@]}"; do
    if [[ -s "$file" ]]; then
        printf 'OK      %s\n' "$file"
    else
        printf 'MISSING %s\n' "$file"
        missing=$((missing + 1))
    fi
done

if (( missing > 0 )); then
    echo "Errore: $missing file richiesti mancanti."
    exit 1
fi

if [[ "$DEVICE" != "cuda" && "$DEVICE" != "cpu" ]]; then
    echo "Errore: DEVICE deve essere cuda oppure cpu."
    exit 1
fi

CAR_DASHBOARD_DEVICE="$DEVICE" python - <<'PY'
import os
import pygame
import torch

device = os.environ["CAR_DASHBOARD_DEVICE"]
if device == "cuda" and not torch.cuda.is_available():
    raise SystemExit("CUDA non disponibile nel job corrente.")

print("PyTorch:", torch.__version__)
print("Build CUDA:", torch.version.cuda)
print("Device richiesto:", device)
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Inferenza: CPU (una GPU non è necessaria per il replay interattivo)")
print("Pygame:", pygame.version.ver)
PY

export SDL_VIDEODRIVER=x11
export SDL_AUDIODRIVER=dummy
export SDL_RENDER_DRIVER=software
export LIBGL_ALWAYS_INDIRECT=1
export LIBGL_ALWAYS_SOFTWARE=1
export __GLX_VENDOR_LIBRARY_NAME=mesa
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

command=(
  python -u "$SCRIPT"
  --data-path "$DATA_PATH"
  --metadata "$METADATA"
  --inventory-manifest "$INVENTORY"
  --model-root "$MODEL_ROOT"
  --model-script "$MODEL_SCRIPT"
  --mapping "$MAPPING"
  --output-dir "$OUTPUT_DIR"
  --protocol loso
  --subject "$SUBJECT_ID"
  --seeds 42 43 44
  --replay-mode scripted-car
  --max-trials "$MAX_TRIALS"
  --seconds-per-trial "$SECONDS_PER_TRIAL"
  --command-hold-seconds "$COMMAND_HOLD_SECONDS"
  --device "$DEVICE"
  --strict
  --overwrite
)

if [[ "$START_PAUSED" == "1" ]]; then
    command+=(--start-paused)
fi

if [[ -n "$THRESHOLD" ]]; then
    if [[ "$THRESHOLD_SOURCE" != "validation" && "$THRESHOLD_SOURCE" != "exploratory" ]]; then
        echo "Errore: con THRESHOLD impostare THRESHOLD_SOURCE=validation o exploratory."
        exit 1
    fi
    command+=(--threshold "$THRESHOLD" --threshold-source "$THRESHOLD_SOURCE")
fi

echo
echo "Avvio dashboard"
echo "  soggetto LOSO: $SUBJECT_ID"
echo "  unit directory: $UNIT_DIR"
echo "  ensemble: seed 42, 43, 44"
echo "  device: $DEVICE"
echo "  output: $OUTPUT_DIR"
echo "  DISPLAY: $DISPLAY"
echo "  threshold: ${THRESHOLD:-disabled}"
echo

exec "${command[@]}"
