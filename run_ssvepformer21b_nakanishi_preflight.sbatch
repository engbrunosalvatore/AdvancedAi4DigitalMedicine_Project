#!/bin/bash
# ======================================================================
# PREFLIGHT GPU — SSVEPFORMER 21b / NAKANISHI2015
# ======================================================================
# Valida dataset, hash, FFT complessa, architettura, forward, backward e
# optimizer usando soltanto dati di outer training. Non produce una stima
# di performance e non accede a validation o outer test.
# ======================================================================

#SBATCH --job-name=ssvf21b_preflight
#SBATCH --account=did_aid_340
#SBATCH --partition=aiq
#SBATCH --qos=did_aid_340_aiq_qos
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=results_new/logs/ssvf21b_preflight_%j.out
#SBATCH --error=results_new/logs/ssvf21b_preflight_%j.err

set -Eeuo pipefail

module load anaconda/3
source /hpc/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate ssvep-research
cd /mnt/beegfs/sbruno/AdvancedAi4DigitalMedicine_Project

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python -u 21b-ssvepformer_paperlike.py \
  --dataset nakanishi2015 \
  --output-dir results_new/ssvep/ssvepformer/nakanishi2015_preflight \
  --protocol mixed-subject \
  --seeds 42 \
  --device cuda \
  --amp \
  --batch-size 128 \
  --num-workers 0 \
  --preflight-only \
  --strict \
  --overwrite

