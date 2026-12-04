#!/bin/bash
#SBATCH --job-name=sweep
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=normal
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL

# one sweep worker (sweep.py run); submit as a job array so several workers share one sweep, from the repo root:
#   MODEL=b SWEEP_NAME=b_sweep sbatch --array=0-11 slurm/sweep.sbatch
# tunes on the Ukunda July 2022 fold's splits, as in the report; set SITE to tune on another fold
# every worker trains trials until the sweep has N_TRIALS of them (default 40), and stops early rather than start a trial
# that wouldn't finish before this job's 2-day limit. Resubmitting with the same names adds workers to the same sweep
# afterwards, from a login node:  python sweep.py summarize $SCRATCH/glassbox-ml/sweeps/$SITE/$SWEEP_NAME
# optional: N_TRIALS, EPOCHS (per trial, default 10), TRAIN_TILES (per epoch, default 2400)

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12.1
source .venv/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

DATA_DIR=${DATA_DIR:-/path/to/data} # folder with images/ and masks/
SITE=${SITE:-Ukunda_July2022} # the held-out site whose splits (train and dev from the other three sites) to tune on
MODEL=${MODEL:?set MODEL to a or b}
SWEEP_NAME=${SWEEP_NAME:?set SWEEP_NAME, e.g. SWEEP_NAME=b_sweep}
PREP_DIR=$SCRATCH/glassbox-ml/prep/$SITE

echo "job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname): sweep $SWEEP_NAME, model $MODEL, splits of $SITE"
python -u sweep.py run "$DATA_DIR" --splits "$PREP_DIR/splits.npz" --model "$MODEL" \
    --sweep-dir "$SCRATCH/glassbox-ml/sweeps/$SITE/$SWEEP_NAME" \
    --n-trials "${N_TRIALS:-40}" --epochs "${EPOCHS:-10}" --train-tiles "${TRAIN_TILES:-2400}" --hours 47 "$@"
