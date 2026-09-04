#!/bin/bash
# ======================================================================
# JOB SLURM - CODICE 13: EEGNET CROSS-SESSION + LOSO MULTI-SEED
# ======================================================================
# Il job esegue due comandi in sequenza:
#
# 1. preflight training-only:
#    costruzione del modello, scaler train-only, forward, loss, backward e
#    optimizer step. Non osserva validation né outer test.
#
# 2. esperimento completo:
#    pooled cross-session e LOSO, cinque seed, early stopping interno,
#    refit sull'outer train e valutazione finale dell'outer test.
#
# Grazie a `set -euo pipefail`, il secondo comando parte soltanto se il
# preflight termina correttamente.
# ======================================================================

#SBATCH --job-name=mi_eegnet13_full
#SBATCH --account=did_aid_340
#SBATCH --partition=aiq
#SBATCH --qos=did_aid_340_aiq_qos
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=07:00:00
#SBATCH --output=results_new/logs/eegnet13_full_%j.out
#SBATCH --error=results_new/logs/eegnet13_full_%j.err

set -euo pipefail

module load anaconda/3
source /hpc/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate ssvep-research

cd /mnt/beegfs/sbruno/AdvancedAi4DigitalMedicine_Project
mkdir -p results_new/logs

# Evita oversubscription tra BLAS e i worker del DataLoader.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start: $(date --iso-8601=seconds)"
echo "CPUs: ${SLURM_CPUS_PER_TASK}"

nvidia-smi

python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
print("PyTorch CUDA:", torch.version.cuda)
if not torch.cuda.is_available():
    raise SystemExit("GPU CUDA non visibile nel job Slurm.")
print("GPU:", torch.cuda.get_device_name(0))
PY

# Controllo reale della pipeline computazionale, senza accesso al test.
python 13-eegnet_baseline.py \
  --data-path results_new/preprocessing/bnci2014_001/bciciv2a_canonical_epochs_8_30.npz \
  --loso-dir results_new/preprocessing/bnci2014_001/loso \
  --output-dir results_new/mi/eegnet_training_preflight \
  --protocol cross-session \
  --seeds 42 \
  --device cuda \
  --batch-size 32 \
  --num-workers 0 \
  --amp \
  --preflight-only \
  --strict

echo "Training-only preflight completato: $(date --iso-8601=seconds)"

# Esperimento scientifico completo. Il test non viene usato per early
# stopping e ogni epoca stampa train e inner-validation metrics.
python 13-eegnet_baseline.py \
  --data-path results_new/preprocessing/bnci2014_001/bciciv2a_canonical_epochs_8_30.npz \
  --loso-dir results_new/preprocessing/bnci2014_001/loso \
  --output-dir results_new/mi/eegnet_complete_seed42_46 \
  --protocol both \
  --seeds 42 43 44 45 46 \
  --device cuda \
  --epochs 300 \
  --patience 40 \
  --batch-size 64 \
  --learning-rate 0.001 \
  --dropout 0.5 \
  --num-workers 4 \
  --print-every 1 \
  --amp \
  --save-models \
  --strict \
  --overwrite

echo "EEGNet completed: $(date --iso-8601=seconds)"
