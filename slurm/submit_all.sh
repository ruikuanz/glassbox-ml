#!/bin/bash
# submits the whole experiment for every held-out site given, each site as its own chain of jobs:
#   preprocessing  ->  model A, model B and the few-shot model B, all three at once  ->  one evaluation per model B
# both evaluations use the same model A, so the two model Bs are compared on exactly the same detections
#   bash slurm/submit_all.sh Kisumu_Jan2023_image.tif Ukunda_July2022_image.tif Ukunda_Jan2023_image.tif Makassar_Tallo_June2024_image.tif
# TAG names this round of runs (default v2): runs are a_TAG, b_TAG and bproto_TAG under $SCRATCH/glassbox-ml/runs/<site>/
# TRAIN_ARGS is added to every train.py command; the defaults (75 epochs, boundary-aware loss with edge weight 0.3 and
# sigma 3) are the settings in the report, so the main run needs none. The ablation without boundary weighting:
#   TAG=noedge TRAIN_ARGS="--edge-weight 1" bash slurm/submit_all.sh Kisumu_Jan2023_image.tif ...
# reusing a TAG whose run folders exist from runs with other settings is refused by train.py (a different epoch count
# only warns, but stretches the learning rate schedule); start this round with a new TAG
# every job's log is logs/<step>-<site>-<job id>.out (logs/ is created here; slurm won't create it)

set -eo pipefail
mkdir -p logs
TAG=${TAG:-v2}
TRAIN_ARGS=${TRAIN_ARGS:-}
if [ $# -eq 0 ]; then
    echo "usage: bash slurm/submit_all.sh HOLDOUT_IMAGE.tif [MORE_HOLDOUT_IMAGES.tif ...]"
    exit 1
fi
for HOLDOUT in "$@"; do
    SITE=${HOLDOUT%.tif}
    SITE=${SITE%_image}
    PREP=$(HOLDOUT=$HOLDOUT sbatch --parsable --job-name=prep-$SITE slurm/preprocess.sbatch)
    A=$(SITE=$SITE RUN_NAME=a_$TAG sbatch --parsable --job-name=a-$SITE --dependency=afterok:$PREP slurm/train.sbatch --model a $TRAIN_ARGS)
    B=$(SITE=$SITE RUN_NAME=b_$TAG sbatch --parsable --job-name=b-$SITE --dependency=afterok:$PREP slurm/train.sbatch --model b $TRAIN_ARGS)
    P=$(SITE=$SITE RUN_NAME=bproto_$TAG sbatch --parsable --job-name=bproto-$SITE --dependency=afterok:$PREP slurm/train.sbatch --model b --head proto $TRAIN_ARGS)
    E1=$(SITE=$SITE RUN_A=a_$TAG RUN_B=b_$TAG sbatch --parsable --job-name=eval-b-$SITE --dependency=afterok:$A:$B slurm/evaluate.sbatch)
    E2=$(SITE=$SITE RUN_A=a_$TAG RUN_B=bproto_$TAG sbatch --parsable --job-name=eval-bproto-$SITE --dependency=afterok:$A:$P slurm/evaluate.sbatch)
    echo "$SITE: preprocess $PREP; train A $A, B $B, few-shot B $P; evaluate B $E1, few-shot B $E2"
done
