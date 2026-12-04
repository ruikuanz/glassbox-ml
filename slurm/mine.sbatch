#!/bin/bash
#SBATCH --job-name=mine
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=normal
#SBATCH --time=0-12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL

# mines vegetation hard negatives from the training sites' background with a trained model A (mine_negatives.py)
#   SITE=Kisumu_Jan2023 RUN_A=a_v2 sbatch slurm/mine.sbatch
# writes $SCRATCH/glassbox-ml/runs/$SITE/$RUN_A/hard_negatives_veg.{npz,json,png}; extra arguments go to mine_negatives.py

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12.1
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

DATA_DIR=${DATA_DIR:-/path/to/data} # folder with images/ and masks/
SITE=${SITE:?set SITE to the held-out site, e.g. SITE=Kisumu_Jan2023}
RUN_A=${RUN_A:?set RUN_A to the model A run to mine with}
PREP_DIR=$SCRATCH/glassbox-ml/prep/$SITE
RUNS_DIR=$SCRATCH/glassbox-ml/runs/$SITE

echo "job $SLURM_JOB_ID on $(hostname): site $SITE held out, mining with $RUN_A"
MPLBACKEND=Agg python -u mine_negatives.py "$DATA_DIR" --splits "$PREP_DIR/splits.npz" --run-a "$RUNS_DIR/$RUN_A" "$@"
