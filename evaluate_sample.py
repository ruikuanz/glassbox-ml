import argparse
import json
import math
import pathlib
import time
import numpy as np
import rasterio
from data import read_tile, normalize, make_labels, mask_path_for, vegetation_mask
from evaluate import load_run, site_name
from metrics import confusion_matrix, macro_f1
from progress import log, format_duration

# scores one or more model A runs (and the pipeline with a model B) on the SAME random sample of the held-out site's tiles:
#   python evaluate_sample.py DATA_DIR --splits PREP/splits.npz --run-a RUNS/a_v2 RUNS/a_hn --run-b RUNS/b_v2
# evaluate.py scores every tile of the held-out site, which takes up to two days; a uniform random sample of tile positions
# gives unbiased estimates of the same pixel counts in a fraction of the time, and because every run sees exactly the same
# tiles, the differences between runs are measured much more precisely than either run on its own
# uncertainty: a block bootstrap. Tiles are grouped into blocks of BLOCK x BLOCK tile positions (neighbouring tiles overlap
# and look alike, so they are not independent), blocks are resampled with replacement, and every score and every difference
# from the first run gets a 95% interval
# --full-metrics: the metrics.json evaluate.py wrote for the first runs on the whole site; the sample's estimate for the first
# run is printed next to it, which shows whether the sample is representative
# writes OUT_DIR/metrics_sample.json and OUT_DIR/sample_report.md (default: sample_<fraction> next to the first model A run)

BLOCK = 8 # tile positions per block side for the bootstrap: 8 x 192 px = about 1,500 px, well beyond one object
NUM_BOOTSTRAP = 1000

parser = argparse.ArgumentParser()
parser.add_argument('data_dir', type=pathlib.Path) # directory with images/ and masks/
parser.add_argument('--splits', type=pathlib.Path, required=True) # splits.npz of the held-out site
parser.add_argument('--run-a', type=pathlib.Path, nargs='+', required=True) # model A runs; the first is the reference
parser.add_argument('--run-b', type=pathlib.Path) # optional model B run, for the pipeline's macro F1
parser.add_argument('--ckpt', default='best.npz')
parser.add_argument('--fraction', type=float, default=0.05) # share of tile positions to score
parser.add_argument('--veg-threshold', type=float, default=0.1) # same as mine_negatives.py
parser.add_argument('--full-metrics', type=pathlib.Path) # evaluate.py's metrics.json for the first run, to check the sample against
parser.add_argument('--batch-size', type=int, default=8)
parser.add_argument('--seed', type=int, default=0)
parser.add_argument('--out-dir', type=pathlib.Path)
args = parser.parse_args()
if args.out_dir is None:
    args.out_dir = args.run_a[0].parent / f"sample_{args.fraction:g}"
args.out_dir.mkdir(parents=True, exist_ok=True)

splits = np.load(args.splits)
holdout = str(splits['holdout'])
site = site_name(holdout)
tile_size = int(splits['tile_size'])
stride = int(splits['stride'])
mean = splits['mean'].astype(np.float32)
std = splits['std'].astype(np.float32)
num_b = len(splits['b_names'])
run_names = [run.name for run in args.run_a]
assert len(set(run_names)) == len(run_names), f"model A runs need different names: {run_names}"
models_a = []
for run in args.run_a:
    model, config = load_run(run, args.ckpt)
    assert config['model'] == 'a', f"{run} is not a model A run"
    models_a.append(model)
model_b = None
if args.run_b is not None:
    model_b, config_b = load_run(args.run_b, args.ckpt)
    assert config_b['model'] == 'b', f"{args.run_b} is not a model B run"

# per sampled tile and per run: model A's tp, fp, fn, tn and false alarms on vegetation; the pipeline's confusion matrix
tile_blocks = []
a_counts = [] # one (num_runs, 5) array per tile
pipeline_counts = [] # one (num_runs, num_b + 1, num_b + 1) array per tile

def score_batch(rgbs, mask_tiles, valids, positions):
    X = normalize(np.stack(rgbs), np.stack(valids), mean, std)
    mask = np.stack(mask_tiles)
    valid = np.stack(valids)
    y_a, scored = make_labels(mask, valid, 'a', splits, score=True) # tire and nodata not scored, as in evaluate.py
    y_pipeline, scored_pipeline = make_labels(mask, valid, 'pipeline', splits, score=True)
    veg = vegetation_mask(np.stack(rgbs), scored, args.veg_threshold)
    pred_b = None
    if model_b is not None:
        pred_b = model_b.forward(X).argmax(axis=-1)
    preds_a = []
    for model in models_a:
        preds_a.append(model.forward(X).argmax(axis=-1))
    for n in range(len(rgbs)):
        counts = np.zeros((len(models_a), 5), dtype=np.int64)
        confusions = np.zeros((len(models_a), num_b + 1, num_b + 1), dtype=np.int64)
        for r in range(len(models_a)):
            pred = preds_a[r][n]
            truth = y_a[n]
            s = scored[n]
            counts[r, 0] = (s & (truth == 1) & (pred == 1)).sum() # tp
            counts[r, 1] = (s & (truth == 0) & (pred == 1)).sum() # fp
            counts[r, 2] = (s & (truth == 1) & (pred == 0)).sum() # fn
            counts[r, 3] = (s & (truth == 0) & (pred == 0)).sum() # tn
            counts[r, 4] = (s & (truth == 0) & (pred == 1) & veg[n]).sum() # false alarms on vegetation
            if pred_b is not None:
                pred_pipeline = np.where(pred == 1, pred_b[n] + 1, 0) # background wherever A says so, otherwise B's class
                confusions[r] = confusion_matrix(pred_pipeline, y_pipeline[n], scored_pipeline[n], num_b + 1)
        a_counts.append(counts)
        pipeline_counts.append(confusions)
        j, k = positions[n]
        tile_blocks.append((j // BLOCK, k // BLOCK))

# draw the sample: every tile position of the held-out site is in it with probability --fraction
rng = np.random.default_rng(args.seed)
start_time = time.time()
with rasterio.open(args.data_dir / 'images' / holdout) as image:
    with rasterio.open(mask_path_for(args.data_dir, holdout)) as mask_file:
        num_rows = math.ceil((image.height - tile_size) / stride + 1)
        num_cols = math.ceil((image.width - tile_size) / stride + 1)
        chosen = rng.random((num_rows, num_cols)) < args.fraction
        num_chosen = int(chosen.sum())
        log(f"{site}: scoring {num_chosen:,} of {num_rows * num_cols:,} tile positions ({100 * args.fraction:g}%) with "
            f"{len(models_a)} model A run(s)" + (" and model B" if model_b is not None else ""))
        rgbs, mask_tiles, valids, positions = [], [], [], []
        done = 0
        for j in range(num_rows):
            for k in range(num_cols):
                if not chosen[j, k]:
                    continue
                done += 1
                rgb, mask_tile, valid = read_tile(image, mask_file, (0, j, k), tile_size, stride)
                if not valid.any(): # evaluate.py skips these too
                    continue
                rgbs.append(rgb)
                mask_tiles.append(mask_tile)
                valids.append(valid)
                positions.append((j, k))
                if len(rgbs) == args.batch_size:
                    score_batch(rgbs, mask_tiles, valids, positions)
                    rgbs, mask_tiles, valids, positions = [], [], [], []
                if done % 1000 == 0:
                    seconds_per_tile = (time.time() - start_time) / done
                    log(f"  {done:,}/{num_chosen:,} positions ({format_duration(seconds_per_tile * (num_chosen - done))} left)")
        if len(rgbs) > 0:
            score_batch(rgbs, mask_tiles, valids, positions)
log(f"scored {len(a_counts):,} tiles with valid pixels in {format_duration(time.time() - start_time)}")

a_counts = np.array(a_counts) # (tiles, runs, 5)
pipeline_counts = np.array(pipeline_counts) # (tiles, runs, K, K)
blocks = {}
block_of_tile = np.zeros(len(tile_blocks), dtype=np.int64)
for t in range(len(tile_blocks)):
    if tile_blocks[t] not in blocks:
        blocks[tile_blocks[t]] = len(blocks)
    block_of_tile[t] = blocks[tile_blocks[t]]
num_blocks = len(blocks)

def scores_from(a, pipeline):
    # a: (runs, 5) summed counts; pipeline: (runs, K, K) summed confusion; returns one dict of scores per run
    result = []
    for r in range(a.shape[0]):
        tp, fp, fn, tn, fp_veg = [float(x) for x in a[r]]
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        scores = {'precision': precision, 'recall': recall,
                  'f1': 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0,
                  'false_alarm_rate': fp / (fp + tn) if fp + tn > 0 else 0.0,
                  'veg_share_of_false_alarms': fp_veg / fp if fp > 0 else 0.0,
                  'false_alarms_per_trash_pixel': fp / (tp + fn) if tp + fn > 0 else 0.0}
        if model_b is not None:
            scores['pipeline_macro_f1'] = float(macro_f1(pipeline[r], skip_background=True))
        result.append(scores)
    return result

point = scores_from(a_counts.sum(axis=0), pipeline_counts.sum(axis=0))
# block bootstrap: a resample is a multiset of blocks; a tile's weight is how many times its block was drawn
block_rng = np.random.default_rng(args.seed + 1)
boot = [] # per resample, the list of per-run score dicts
for b in range(NUM_BOOTSTRAP):
    block_weights = np.bincount(block_rng.integers(num_blocks, size=num_blocks), minlength=num_blocks)
    tile_weights = block_weights[block_of_tile]
    a = np.tensordot(tile_weights, a_counts, axes=1)
    pipeline = np.tensordot(tile_weights, pipeline_counts, axes=1)
    boot.append(scores_from(a, pipeline))

def interval(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]

metric_names = list(point[0].keys())
results = {'site': site, 'fraction': args.fraction, 'seed': args.seed, 'tiles': int(len(a_counts)), 'blocks': num_blocks,
           'veg_threshold': args.veg_threshold, 'runs': {}}
for r in range(len(run_names)):
    entry = {}
    for name in metric_names:
        values = [boot[b][r][name] for b in range(NUM_BOOTSTRAP)]
        entry[name] = {'estimate': point[r][name], 'ci95': interval(values)}
        if r > 0: # difference from the reference run, on the same resampled blocks, so the shared sampling noise cancels
            differences = [boot[b][r][name] - boot[b][0][name] for b in range(NUM_BOOTSTRAP)]
            entry[name]['minus_reference'] = {'estimate': point[r][name] - point[0][name], 'ci95': interval(differences)}
    results['runs'][run_names[r]] = entry
if args.full_metrics is not None:
    full = json.loads(args.full_metrics.read_text())['holdout']
    results['reference_full_site'] = {'precision': full['model_a']['binary']['precision'], 'recall': full['model_a']['binary']['recall'],
                                      'f1': full['model_a']['binary']['f1'], 'pipeline_macro_f1': full['pipeline']['macro_f1']}
(args.out_dir / 'metrics_sample.json').write_text(json.dumps(results, indent=2))

lines = [f"# {site}: {100 * args.fraction:g}% sample of the held-out site", "",
         f"{len(a_counts):,} tiles in {num_blocks} blocks of {BLOCK}x{BLOCK} tile positions; 95% block-bootstrap intervals in brackets", ""]
header = "| run | " + " | ".join(metric_names) + " |"
lines += [header, "|---|" + "---:|" * len(metric_names)]
for r in range(len(run_names)):
    cells = []
    for name in metric_names:
        e = results['runs'][run_names[r]][name]
        cells.append(f"{e['estimate']:.3f} [{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]")
    lines.append(f"| {run_names[r]} | " + " | ".join(cells) + " |")
for r in range(1, len(run_names)):
    cells = []
    for name in metric_names:
        e = results['runs'][run_names[r]][name]['minus_reference']
        cells.append(f"{e['estimate']:+.3f} [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]")
    lines.append(f"| {run_names[r]} - {run_names[0]} | " + " | ".join(cells) + " |")
if args.full_metrics is not None:
    ref = results['reference_full_site']
    lines += ["", f"whole site, {run_names[0]} (evaluate.py): precision {ref['precision']:.3f}, recall {ref['recall']:.3f}, "
              f"F1 {ref['f1']:.3f}, pipeline macro F1 {ref['pipeline_macro_f1']:.3f}; the sample's estimates above should be close"]
text = "\n".join(lines) + "\n"
(args.out_dir / 'sample_report.md').write_text(text)
print(text)
log(f"wrote {args.out_dir / 'metrics_sample.json'} and sample_report.md")
