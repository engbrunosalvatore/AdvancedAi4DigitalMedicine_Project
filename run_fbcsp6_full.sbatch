#!/bin/bash
# ======================================================================
# JOB SLURM - CODICE 6: FBCSP COMPLETO
# ======================================================================
# Esperimento Motor Imagery leakage-safe:
#
#   epoche 8-30 Hz
#       -> filter bank
#       -> Common Spatial Patterns (CSP)
#       -> selezione Mutual Information
#       -> LDA / Logistic Regression / XGBoost
#
# Protocolli eseguiti:
#   1. pooled cross-session;
#   2. subject-wise cross-session;
#   3. nested Leave-One-Subject-Out.
#
# CSP, selezione MI, scaler e classificatore vengono appresi nuovamente
# dentro ciascun training fold. Gli outer test non vengono impiegati per
# preprocessing, feature selection o scelta degli iperparametri.
#
# CUDA viene usata soltanto da XGBoost. Filtering, CSP, MI, LDA e Logistic
# Regression rimangono su CPU.
# ======================================================================

#SBATCH --job-name=mi_fbcsp6_full
#SBATCH --account=did_aid_340
#SBATCH --partition=aiq
#SBATCH --qos=did_aid_340_aiq_qos
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=07:00:00
#SBATCH --output=results_new/logs/fbcsp6_full_%j.out
#SBATCH --error=results_new/logs/fbcsp6_full_%j.err

set -euo pipefail

module load anaconda/3
source /hpc/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate ssvep-research

cd /mnt/beegfs/sbruno/AdvancedAi4DigitalMedicine_Project
mkdir -p results_new/logs

# Limita le librerie numeriche alle CPU assegnate da Slurm.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start: $(date --iso-8601=seconds)"
echo "CPUs: ${SLURM_CPUS_PER_TASK}"

nvidia-smi

python 6-baseline_fbcsp.py \
  --data-path results_new/preprocessing/bnci2014_001/bciciv2a_canonical_epochs_8_30.npz \
  --loso-dir results_new/preprocessing/bnci2014_001/loso \
  --output-dir results_new/mi/fbcsp_complete_seed42 \
  --protocol all \
  --classifiers all \
  --device cuda \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --save-models \
  --strict \
  --overwrite

echo "Completed: $(date --iso-8601=seconds)"
