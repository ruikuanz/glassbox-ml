#!/bin/bash
#SBATCH --job-name=evaluate
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=normal
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL

# scores model A, model B and the pipeline with each run's best checkpoint on every pixel of the held-out site (the headline,
# comparable with the baseline) and on the test split from the training sites
#   SITE=Kisumu_Jan2023 RUN_A=a_v2 RUN_B=b_v2 sbatch slurm/evaluate.sbatch
# writes $SCRATCH/glassbox-ml/runs/$SITE/report_$RUN_B/: report.md with every table, metrics.json, and all the figures
# a whole site is tens of thousands of tiles (Makassar over 300,000), hence the long time limit

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12.1 # check available versions with: module spider python
source .venv/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

DATA_DIR=${DATA_DIR:-/path/to/data} # folder with images/ and masks/
SITE=${SITE:?set SITE to the held-out site, e.g. SITE=Kisumu_Jan2023}
RUN_A=${RUN_A:?set RUN_A to the model A run}
RUN_B=${RUN_B:?set RUN_B to the model B run}
PREP_DIR=$SCRATCH/glassbox-ml/prep/$SITE
RUNS_DIR=$SCRATCH/glassbox-ml/runs/$SITE

echo "job $SLURM_JOB_ID on $(hostname): site $SITE held out, model A $RUN_A, model B $RUN_B"
MPLBACKEND=Agg python -u evaluate.py "$DATA_DIR" --splits "$PREP_DIR/splits.npz" --run-a "$RUNS_DIR/$RUN_A" --run-b "$RUNS_DIR/$RUN_B" "$@"
