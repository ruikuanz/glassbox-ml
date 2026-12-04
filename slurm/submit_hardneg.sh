#!/bin/bash
# vegetation hard-negative mining for every held-out site given, each as its own chain of jobs:
#   mine with model A (a_v2)  ->  fine-tune a copy of it with the hard negatives (a_hn)  ->  score both on a sample of the held-out site
#   bash slurm/submit_hardneg.sh Kisumu_Jan2023 Ukunda_July2022 Ukunda_Jan2023 Makassar_Tallo_June2024
# settings (environment variables, with defaults):
#   EPOCHS=8 LR=3e-4 HARD_FRACTION=0.5 CANDIDATES=8000 FRACTION=0.05 (FRACTION_MAKASSAR=0.01: Makassar has ~5x the tiles)
# check the first epoch's time in logs/train-hn-<site>-*.out and lower EPOCHS if the chain will not finish in time;
# a fine-tune that hits the time limit resumes from last.npz when resubmitted with the same command

set -eo pipefail
mkdir -p logs # slurm won't create the folder for the job logs
EPOCHS=${EPOCHS:-8}
LR=${LR:-3e-4}
HARD_FRACTION=${HARD_FRACTION:-0.5}
CANDIDATES=${CANDIDATES:-8000}
FRACTION=${FRACTION:-0.05}
FRACTION_MAKASSAR=${FRACTION_MAKASSAR:-0.01}
if [ $# -eq 0 ]; then
    echo "usage: bash slurm/submit_hardneg.sh SITE [MORE_SITES ...]   (site names as in \$SCRATCH/glassbox-ml/runs)"
    exit 1
fi
for SITE in "$@"; do
    RUNS_DIR=$SCRATCH/glassbox-ml/runs/$SITE
    SITE_FRACTION=$FRACTION
    if [[ $SITE == Makassar* ]]; then
        SITE_FRACTION=$FRACTION_MAKASSAR
    fi
    M=$(SITE=$SITE RUN_A=a_v2 sbatch --parsable --job-name=mine-$SITE slurm/mine.sbatch --candidates "$CANDIDATES")
    # the fine-tune keeps a_v2's loss settings (edge weight and sigma) so the only change is the hard negatives
    EDGE=$(python3 -c "import json; c = json.load(open('$RUNS_DIR/a_v2/config.json')); print(c.get('edge_weight', 1.0), c.get('edge_sigma', 3.0))")
    read EDGE_WEIGHT EDGE_SIGMA <<< "$EDGE"
    T=$(SITE=$SITE RUN_NAME=a_hn sbatch --parsable --job-name=train-hn-$SITE --dependency=afterok:$M slurm/train.sbatch --model a \
        --init-from "$RUNS_DIR/a_v2/best.npz" --hard-negatives "$RUNS_DIR/a_v2/hard_negatives_veg.npz" --hard-fraction "$HARD_FRACTION" \
        --epochs "$EPOCHS" --lr "$LR" --warmup-epochs 0.5 --edge-weight "$EDGE_WEIGHT" --edge-sigma "$EDGE_SIGMA")
    E=$(SITE=$SITE RUN_A=a_v2 RUN_A2=a_hn RUN_B=b_v2 FRACTION=$SITE_FRACTION sbatch --parsable --job-name=eval-sample-$SITE \
        --dependency=afterok:$T slurm/evaluate_sample.sbatch)
    echo "$SITE: mine $M -> fine-tune $T (edge weight $EDGE_WEIGHT, sigma $EDGE_SIGMA) -> sample evaluation $E ($SITE_FRACTION of tiles)"
done
