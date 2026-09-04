#!/bin/bash
# ======================================================================
# TRAINING GPU — SSVEPFORMER 21b / NAKANISHI / LOSO COMPLETA
# ======================================================================
# Esegue tutti i nove outer fold LOSO locali con tre seed prespecificati.
# Ogni fold usa inner validation subject-disjoint e refit su tutto l'outer
# training prima di valutare il soggetto mai osservato.
# ======================================================================

#SBATCH --job-name=ssvf21b_nak_loso
#SBATCH --account=did_aid_340
#SBATCH --partition=aiq
#SBATCH --qos=did_aid_340_aiq_qos
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:45:00
#SBATCH --output=results_new/logs/ssvf21b_nak_loso_%j.out
#SBATCH --error=results_new/logs/ssvf21b_nak_loso_%j.err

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
  --output-dir results_new/ssvep/ssvepformer/nakanishi2015_loso_seed42_44 \
  --protocol loso \
  --seeds 42 43 44 \
  --split-seed 2026 \
  --device cuda \
  --amp \
  --epochs 150 \
  --patience 30 \
  --batch-size 128 \
  --optimizer sgd \
  --learning-rate 0.001 \
  --momentum 0.9 \
  --weight-decay 0.001 \
  --dropout 0.5 \
  --n-subencoders 2 \
  --kernel-size 31 \
  --hidden-multiplier 6 \
  --fft-fmin 5 \
  --fft-fmax 45 \
  --spectrum-mode complex \
  --num-workers 0 \
  --print-every 1 \
  --bootstrap-iterations 2000 \
  --figure-dpi 300 \
  --save-models \
  --strict \
  --overwrite

