#!/bin/bash
#SBATCH --job-name=preprocess
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=normal
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL

# builds the shared dev/test split, the train sets for A and B and the normalization stats from every orthomosaic except
# the held-out one; one held-out site per job, so each site gets its own folder:
#   HOLDOUT=Kisumu_Jan2023_image.tif sbatch slurm/preprocess.sbatch
# writes $SCRATCH/glassbox-ml/prep/<site>/: splits.npz, splits_summary.txt, class_distribution.png, histogram.png
# the code is numpy on the cpu and mostly uses one core (more threads measured no faster), so 2 cores is enough

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12.1 # check available versions with: module spider python
source .venv/bin/activate

DATA_DIR=${DATA_DIR:-/path/to/data} # folder with images/ and masks/
HOLDOUT=${HOLDOUT:?set HOLDOUT to the filename of the held-out orthomosaic}
SITE=${HOLDOUT%.tif}
SITE=${SITE%_image}
PREP_DIR=$SCRATCH/glassbox-ml/prep/$SITE

echo "job $SLURM_JOB_ID on $(hostname): data $DATA_DIR, holdout $HOLDOUT, writing to $PREP_DIR"
MPLBACKEND=Agg python -u preprocessing.py "$DATA_DIR" --holdout "$HOLDOUT" --out-dir "$PREP_DIR"
