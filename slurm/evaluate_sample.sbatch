#!/bin/bash
#SBATCH --job-name=eval-sample
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --partition=normal
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-user=YOUR_EMAIL
#SBATCH --mail-type=END,FAIL

# scores two model A runs and the pipeline on the same random sample of the held-out site's tiles (evaluate_sample.py)
#   SITE=Kisumu_Jan2023 RUN_A=a_v2 RUN_A2=a_hn RUN_B=b_v2 FRACTION=0.05 sbatch slurm/evaluate_sample.sbatch
# writes $SCRATCH/glassbox-ml/runs/$SITE/sample_$FRACTION/; the first run's full-site metrics.json (report_$RUN_B) is used
# to check that the sample is representative

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

module load python/3.12.1
source .venv/bin/activate
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK

DATA_DIR=${DATA_DIR:-/path/to/data} # folder with images/ and masks/
SITE=${SITE:?set SITE to the held-out site, e.g. SITE=Kisumu_Jan2023}
RUN_A=${RUN_A:?set RUN_A to the reference model A run}
RUN_A2=${RUN_A2:?set RUN_A2 to the model A run to compare}
RUN_B=${RUN_B:?set RUN_B to the model B run}
FRACTION=${FRACTION:-0.05}
PREP_DIR=$SCRATCH/glassbox-ml/prep/$SITE
RUNS_DIR=$SCRATCH/glassbox-ml/runs/$SITE
FULL=()
if [ -f "$RUNS_DIR/report_$RUN_B/metrics.json" ]; then
    FULL=(--full-metrics "$RUNS_DIR/report_$RUN_B/metrics.json")
fi

echo "job $SLURM_JOB_ID on $(hostname): site $SITE, $RUN_A vs $RUN_A2 with $RUN_B on a $FRACTION sample"
python -u evaluate_sample.py "$DATA_DIR" --splits "$PREP_DIR/splits.npz" --run-a "$RUNS_DIR/$RUN_A" "$RUNS_DIR/$RUN_A2" \
    --run-b "$RUNS_DIR/$RUN_B" --fraction "$FRACTION" --out-dir "$RUNS_DIR/sample_$FRACTION" "${FULL[@]}" "$@"
