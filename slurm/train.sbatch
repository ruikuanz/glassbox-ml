#!/bin/bash
#SBATCH --job-name=train
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=normal
#SBATCH --time=2-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL

# submit from the repo root; everything after the script name is passed to train.py
#   SITE=Kisumu_Jan2023 RUN_NAME=a_v2 sbatch slurm/train.sbatch --model a
#   SITE=Kisumu_Jan2023 RUN_NAME=b_v2 sbatch slurm/train.sbatch --model b
#   SITE=Kisumu_Jan2023 RUN_NAME=bproto_v2 sbatch slurm/train.sbatch --model b --head proto
# reads $SCRATCH/glassbox-ml/prep/$SITE/splits.npz (from preprocess.sbatch with that site held out)
# writes $SCRATCH/glassbox-ml/runs/$SITE/$RUN_NAME/; resubmitting with the same SITE and RUN_NAME resumes from last.npz there,
# so a job that hits the time limit loses at most one epoch
# the code is numpy on the cpu and mostly uses one core (more threads measured no faster), so 2 cores is enough

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12.1 # check available versions with: module spider python
source .venv/bin/activate

# numpy's matrix multiplies are the only parallel part; let them use exactly the cores slurm gave us
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

DATA_DIR=${DATA_DIR:-/path/to/data} # folder with images/ and masks/
SITE=${SITE:?set SITE to the held-out site, e.g. SITE=Kisumu_Jan2023}
RUN_NAME=${RUN_NAME:?set RUN_NAME, e.g. RUN_NAME=a_v2}
PREP_DIR=$SCRATCH/glassbox-ml/prep/$SITE

echo "job $SLURM_JOB_ID on $(hostname): site $SITE held out, run $RUN_NAME, args: $*"
python -u train.py "$DATA_DIR" --splits "$PREP_DIR/splits.npz" --run-dir "$SCRATCH/glassbox-ml/runs/$SITE/$RUN_NAME" "$@"
