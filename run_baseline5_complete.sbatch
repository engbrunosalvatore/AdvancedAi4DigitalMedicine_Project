#!/bin/bash
#SBATCH --job-name=mi_baseline5_full
#SBATCH --account=did_aid_340
#SBATCH --partition=aiq
#SBATCH --qos=did_aid_340_aiq_qos
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=07:00:00
#SBATCH --output=results_new/logs/baseline5_full_%j.out
#SBATCH --error=results_new/logs/baseline5_full_%j.err

set -euo pipefail

module load anaconda/3
source /hpc/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate ssvep-research

cd /mnt/beegfs/sbruno/AdvancedAi4DigitalMedicine_Project

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start: $(date)"
nvidia-smi

python 5-baseline_simple.py \
  --data-path results_new/preprocessing/bnci2014_001/bciciv2a_canonical_epochs_8_30.npz \
  --loso-dir results_new/preprocessing/bnci2014_001/loso \
  --output-dir results_new/mi/baseline_simple_complete_seed42 \
  --protocol both \
  --models logistic_regression xgboost \
  --device cuda \
  --max-epochs 500 \
  --save-models \
  --strict

echo "Completed: $(date)"
