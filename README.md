# Lost in Transfer: Hierarchical Segmentation for Drone-Based Dengue Surveillance Across Continents

Finds and classifies trash-based breeding sites for dengue mosquitoes in drone orthomosaics. It labels every pixel as background or one of 9 classes.

Everything is written from scratch in NumPy: convolutions, batch norm, the U-Net, the losses, Adam, a few-shot head, and a Bayesian hyperparameter search.
No deep learning framework is used. Every hand-written gradient is checked against finite differences (`tests/test_grad.py`).

## The approach

The task is hard for three reasons:
- **extreme imbalance**: about 99.7% of a whole orthomosaic is background, and some trash classes are a fraction of a percent of the trash pixels
- **geographic shift**: three sites in Kenya and one in Indonesia, flown on different dates with different cameras
- **fuzzy labels**: trash piles and scatter have no sharp outline, so where a label edge falls is partly the annotator's choice

Instead of one network that labels every pixel at once, the problem is split into two stages:

```
RGB tile (256 x 256) ──> Model A: trash or background? ──> background
                                     │
                                     └── trash ──> Model B: which of the 9 trash classes?
```

- **Model A** trains on balanced tiles: every trash tile, plus as many background tiles drawn fresh each epoch from all the background of the training sites.
- **Model B** trains and predicts only on trash pixels, so the background never swamps its class weights.
- Scoring Model B on the true trash pixels ("B oracle") shows how much the pipeline would gain from a perfect Model A, which separates *finding* trash from *naming* it.

Both models are a U-Net (width 16, depth 4, 1.23M weights each). The loss mixes class-weighted cross-entropy and soft Dice, and a boundary-aware weighting makes pixels near a label edge count less (`losses.boundary_weights`).

Seven hyperparameters were tuned with a from-scratch Bayesian sweep (TPE, `tpe.py` and `sweep.py`): learning rate, weight decay, batch size, the Dice vs cross-entropy mix, the class-weight exponent, and the edge weight and width of the boundary weighting.
The sweep ran 40 trials on the Ukunda July 2022 fold and scored them on the training sites' dev split only, never on a held-out site.
The best trial's settings are the defaults in `train.py`, and every reported run used them.

## Evaluation

The evaluation is **leave one site out**: each of the four orthomosaics is held out in turn, and the models never see it during training or model selection.
Every pixel of the held-out site is scored, which is how the baseline is scored, so the numbers compare directly:
- **macro F1** over the trash classes present in the held-out site (background excluded)
- **trash vs background F1**, with all trash classes merged

Tire pixels are trained as background and left out of scoring, as in the baseline.

The baseline is the Rosser Lab's leak-free leave-one-site-out result: a UNet++ with an ImageNet-pretrained EfficientNet-B4 encoder.

| mean over the 4 held-out sites | this project (A then B) | baseline |
|---|---:|---:|
| trash vs background F1 | 0.328 | 0.387 |
| recall / precision | 0.682 / 0.223 | 0.551 / 0.316 |
| macro F1 | 0.075 | 0.152 |
| macro F1 with a perfect Model A (ablated Model B) | 0.207 | — |

## Data

The orthomosaics and masks are unpublished data from the Rosser Lab at Stanford Medicine and are not included in this repository.
The code expects one folder laid out like this:

```
DATA_DIR/
  images/<site>_image.tif   RGB orthomosaic (uint8, with a nodata mask)
  masks/<site>_mask.tif     one uint8 class value per pixel, same size as the image
```

Mask values: 0 background, 1 Bin, 2 Dump Lg, 3 Dump Med, 4 Mix, 5 Pile Canal, 6 Pile Sm, 7 Recy, 8 Scat g, 9 Scat r, 10 Tire (`preprocessing.CLASS_NAMES`).

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.12 or newer. The only dependencies are NumPy, rasterio, and matplotlib.
On a cluster with an old Linux, `requirements.txt` explains the `--only-binary` install.

## Tests

The tests use small fake orthomosaics, so they need no data:

```bash
python -m tests.test_grad
```

```bash
python -m tests.test_sweep
```

```bash
python -m tests.test_pipeline
```

- `test_grad` checks every layer, loss, and the whole U-Net against numerical gradients.
- `test_sweep` checks the TPE optimizer.
- `test_pipeline` runs preprocessing, training, evaluation, hard-negative mining, and the leave-one-site-out summary end to end.

## Running

The steps for one held-out site, here Kisumu:

```bash
python preprocessing.py DATA_DIR --holdout Kisumu_Jan2023_image.tif --out-dir prep/Kisumu_Jan2023
```

```bash
python train.py DATA_DIR --splits prep/Kisumu_Jan2023/splits.npz --model a --run-dir runs/Kisumu_Jan2023/a
```

```bash
python train.py DATA_DIR --splits prep/Kisumu_Jan2023/splits.npz --model b --run-dir runs/Kisumu_Jan2023/b
```

```bash
python evaluate.py DATA_DIR --splits prep/Kisumu_Jan2023/splits.npz --run-a runs/Kisumu_Jan2023/a --run-b runs/Kisumu_Jan2023/b
```

After all four sites are done, average them:

```bash
python summarize_loso.py runs --report report_b
```

`python train.py --help` lists every setting; the defaults are the best settings from the sweep, used for every reported run.
Training resumes from `last.npz` when the same command is run again, so a job that hits a time limit loses at most one epoch.

The code runs on CPUs and a full run takes days, so the experiments were run on a Slurm cluster:
1. Edit the `--account` and `--mail-user` lines at the top of each `slurm/*.sbatch` file.
2. Set `DATA_DIR`.
3. Submit the whole chain (preprocessing → Model A and Model B → evaluation) for every site at once. It also trains and evaluates the few-shot Model B from the next steps below.

```bash
DATA_DIR=/path/to/data bash slurm/submit_all.sh Kisumu_Jan2023_image.tif Ukunda_July2022_image.tif Ukunda_Jan2023_image.tif Makassar_Tallo_June2024_image.tif
```

Outputs go to `$SCRATCH/glassbox-ml/prep/<site>/` and `$SCRATCH/glassbox-ml/runs/<site>/`.
Job logs go to `logs/`, which `submit_all.sh` creates; Slurm won't create it, so run `mkdir -p logs` first if you call `sbatch` directly.

To run a sweep, here for Model B with 12 workers sharing 40 trials on the Ukunda July 2022 fold (`MODEL=a` for Model A):

```bash
MODEL=b SWEEP_NAME=b_sweep sbatch --array=0-11 slurm/sweep.sbatch
```

## Next steps (continuing work, not evaluated in the report)

Both are implemented and covered by the tests, but neither is part of the reported results.
- **Few-shot Model B** (`fewshot.py`): a prototypical network (Snell et al. 2017). Each class is represented by the average embedding of its pixels in a few example tiles, so every training step teaches the rare classes too. Train it with `--head proto` on the Model B command.
- **Hard-negative mining for Model A** (`mine_negatives.py`): a manual review of held-out false positives found vegetation to be the largest single cause. This finds training-site background tiles where Model A calls vegetation trash and fine-tunes Model A with more of them (`train.py --hard-negatives`). `evaluate_sample.py` compares the runs on a sample of the held-out site, and `slurm/submit_hardneg.sh` runs the whole chain.

## Files

**Data**
- `preprocessing.py`: tiles every orthomosaic except the held-out one (256 px, 64 px overlap). Builds the train/dev/test split, rarest class first, with no dev or test tile overlapping a training tile. Writes `splits.npz`, the normalization stats, and the class pixel counts.
- `data.py`: reads tiles straight from the orthomosaics, augments them (8 orientations, mild colour changes), turns masks into each model's labels, and reads a whole site for evaluation.

**Network, from scratch**
- `cnn.py`: vectorized convolution and pooling, forward and backward.
- `cnn_reference.py`: the slow loop version, kept only so the tests can check `cnn.py` against it.
- `layers.py`: Conv, ReLU, MaxPool, Upsample, BatchNorm.
- `model.py`: the U-Net, a small baseline network, and `build_model`.
- `fewshot.py`: the prototypical-network version of Model B (next step).
- `losses.py`: class-weighted cross-entropy, soft Dice, and the boundary-aware pixel weights.
- `optim.py`: Adam and SGD, warmup plus cosine learning-rate schedule, gradient clipping.

**Training and evaluation**
- `train.py`: trains Model A, Model B, or the few-shot Model B. Keeps the epoch with the best dev score and writes training curves and dev tables.
- `evaluate.py`: scores Model A, Model B, and the pipeline on every pixel of the held-out site and on the test split. Writes `report.md`, `metrics.json`, and figures.
- `evaluate_sample.py`: scores several runs on the same random sample of the held-out site, with block-bootstrap intervals; much faster than a full evaluation for comparing runs (used for the hard-negative next step).
- `summarize_loso.py`: averages the held-out-site results over all sites, next to the baseline.
- `mine_negatives.py`: finds background tiles of the training sites where Model A calls vegetation trash, for hard-negative fine-tuning (`train.py --hard-negatives`; next step).
- `tpe.py`: a Tree-structured Parzen Estimator (Bergstra et al. 2011), the Bayesian optimizer behind Optuna's default sampler.
- `sweep.py`: the hyperparameter sweep over `train.py` using `tpe.py`. Trials are scored on the training sites' dev split only, never on the held-out site.
- `metrics.py`: confusion matrices, per-class and macro F1, trash vs background F1, error breakdowns.
- `plots.py`: training curves, confusion matrices, per-class scores, example tiles.
- `progress.py`: timestamped log lines.

**Cluster jobs** (`slurm/`)
- `preprocess.sbatch`, `train.sbatch`, `evaluate.sbatch`, `sweep.sbatch`: one job per step of the reported experiments.
- `mine.sbatch`, `evaluate_sample.sbatch`: jobs for the hard-negative next step.
- `submit_all.sh`: the full chain for each held-out site.
- `submit_hardneg.sh`: mining, fine-tuning, and comparison for each held-out site (next step).

**Tests** (`tests/`): `test_grad.py`, `test_sweep.py`, `test_pipeline.py`, described above.

## Acknowledgements

The data, the class definitions, and the baseline comparison come from the Rosser Lab at Stanford Medicine.
