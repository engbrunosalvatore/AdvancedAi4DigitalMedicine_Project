#!/bin/bash
# ======================================================================
# JOB SLURM - CODICE 8: BASELINE RIEMANNIANE COMPLETE
# ======================================================================
# La dipendenza dal job precedente NON è fissata in questo file.
# Viene dichiarata al momento della submission:
#
#   sbatch --dependency=afterok:<JOB6_ID> run_riemannian8_full.sbatch
#
# Il job parte soltanto se il codice 6 termina con exit code 0.
# ======================================================================

#SBATCH --job-name=mi_riemann8_full
#SBATCH --account=did_aid_340
#SBATCH --partition=aiq
#SBATCH --qos=did_aid_340_aiq_qos
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=07:00:00
#SBATCH --output=results_new/logs/riemann8_full_%j.out
#SBATCH --error=results_new/logs/riemann8_full_%j.err

set -euo pipefail

module load anaconda/3
source /hpc/apps/anaconda/anaconda3/etc/profile.d/conda.sh
conda activate ssvep-research

cd /mnt/beegfs/sbruno/AdvancedAi4DigitalMedicine_Project
mkdir -p results_new/logs

# Impedisce oversubscription delle librerie BLAS sul compute node.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: $(hostname)"
echo "Start: $(date --iso-8601=seconds)"
echo "CPUs: ${SLURM_CPUS_PER_TASK}"

nvidia-smi

python 8-baseline_riemannian.py \
  --data-path results_new/preprocessing/bnci2014_001/bciciv2a_canonical_epochs_8_30.npz \
  --loso-dir results_new/preprocessing/bnci2014_001/loso \
  --output-dir results_new/mi/riemannian_complete_seed42 \
  --protocol all \
  --models all \
  --device cuda \
  --n-jobs "${SLURM_CPUS_PER_TASK}" \
  --save-models \
  --strict

echo "Completed: $(date --iso-8601=seconds)"
