import argparse
import json
import math
import pathlib
import time
import numpy as np
import matplotlib.pyplot as plt
from data import TileReader, make_labels, vegetation_mask
from evaluate import load_run
from progress import log, format_duration

# finds the background tiles of the TRAINING sites on which a trained model A raises false alarms on vegetation, so a
# second round of training can show it more of them (hard-negative mining):
#   python mine_negatives.py DATA_DIR --splits PREP/splits.npz --run-a RUNS/a_v2
# why vegetation: a manual audit of held-out false positives found ~40% of them on vegetation, the largest single cause
# only the background pool model A already trains on (train_bg + spare_bg) is searched: those tiles are away from every dev
# and test tile (preprocessing.py) and never come from the held-out site, so nothing about the held-out site leaks into training
# scoring every background tile would take as long as a full evaluation, so a random sample of --candidates tiles is scored
# writes, next to the model A run unless --out says otherwise:
#   hard_negatives_veg.npz   tiles: the hard tiles, worst first; plus per-candidate counts, for the report
#   hard_negatives_veg.json  summary numbers
#   hard_negatives_veg.png   the worst tiles with their vegetation false alarms marked, to check the vegetation index by eye

parser = argparse.ArgumentParser()
parser.add_argument('data_dir', type=pathlib.Path) # directory with images/ and masks/
parser.add_argument('--splits', type=pathlib.Path, required=True) # splits.npz of the same held-out site the model was trained for
parser.add_argument('--run-a', type=pathlib.Path, required=True) # the model A run to mine with
parser.add_argument('--ckpt', default='best.npz')
parser.add_argument('--candidates', type=int, default=8000) # background tiles to score; at ~4 tiles/s for model A alone, 8,000 is ~35 min
parser.add_argument('--veg-threshold', type=float, default=0.1) # excess green above this counts as vegetation (data.vegetation_mask)
parser.add_argument('--min-pixels', type=int, default=200) # a tile is hard if model A calls at least this many vegetation pixels trash
parser.add_argument('--batch-size', type=int, default=8)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--out', type=pathlib.Path) # default RUN_A/hard_negatives_veg.npz
args = parser.parse_args()
if args.out is None:
    args.out = args.run_a / 'hard_negatives_veg.npz'

splits = np.load(args.splits)
model_a, config_a = load_run(args.run_a, args.ckpt)
assert config_a['model'] == 'a', f"{args.run_a} is not a model A run"
mean = splits['mean'].astype(np.float32)
std = splits['std'].astype(np.float32)

background_pool = np.concatenate([splits['train_bg'], splits['spare_bg']])
rng = np.random.default_rng(args.seed)
num_candidates = min(args.candidates, len(background_pool))
candidates = background_pool[rng.choice(len(background_pool), size=num_candidates, replace=False)]
log(f"scoring {num_candidates:,} of the {len(background_pool):,} background tiles of the training sites with {args.run_a}/{args.ckpt}")

# per candidate tile: scored pixels, vegetation pixels, false alarms, false alarms on vegetation
valid_pixels = np.zeros(num_candidates, dtype=np.int64)
veg_pixels = np.zeros(num_candidates, dtype=np.int64)
fp_pixels = np.zeros(num_candidates, dtype=np.int64)
fp_veg_pixels = np.zeros(num_candidates, dtype=np.int64)
reader = TileReader(args.data_dir, splits)
num_batches = math.ceil(num_candidates / args.batch_size)
start_time = time.time()
for step in range(num_batches):
    first = step * args.batch_size
    batch_tiles = []
    for t in range(first, min(first + args.batch_size, num_candidates)):
        batch_tiles.append(candidates[t])
    X, mask, valid = reader.batch(batch_tiles) # no augmentation
    y, scored = make_labels(mask, valid, 'a', splits, score=True) # tire is not scored, as in evaluation
    pred = model_a.forward(X).argmax(axis=-1)
    rgb = X * std + mean # back to the 0-255 scale for the vegetation index
    veg = vegetation_mask(rgb, scored, args.veg_threshold)
    false_alarm = scored & (y == 0) & (pred == 1)
    for n in range(len(batch_tiles)):
        t = first + n
        valid_pixels[t] = scored[n].sum()
        veg_pixels[t] = veg[n].sum()
        fp_pixels[t] = false_alarm[n].sum()
        fp_veg_pixels[t] = (false_alarm[n] & veg[n]).sum()
    if (step + 1) % 100 == 0 or step + 1 == num_batches:
        seconds_per_batch = (time.time() - start_time) / (step + 1)
        log(f"  {step + 1}/{num_batches} batches ({format_duration(seconds_per_batch * (num_batches - step - 1))} left)")
reader.close()

# hard tiles, worst first
hard = []
for t in range(num_candidates):
    if fp_veg_pixels[t] >= args.min_pixels:
        hard.append(t)
hard.sort(key=lambda t: -fp_veg_pixels[t])
hard_tiles = candidates[hard] if hard else np.zeros((0, 3), dtype=np.int64)

summary = {
    'run_a': str(args.run_a), 'ckpt': args.ckpt, 'candidates': int(num_candidates), 'background_pool': int(len(background_pool)),
    'veg_threshold': args.veg_threshold, 'min_pixels': args.min_pixels,
    'hard_tiles': len(hard),
    'hard_share_of_candidates': len(hard) / num_candidates,
    # pixel-level counterpart of the audit, but on training-site background: how much of model A's false alarms are vegetation
    'false_alarm_rate': float(fp_pixels.sum() / max(valid_pixels.sum(), 1)),
    'veg_share_of_false_alarms': float(fp_veg_pixels.sum() / max(fp_pixels.sum(), 1)),
    'veg_share_of_pixels': float(veg_pixels.sum() / max(valid_pixels.sum(), 1)),
    'hard_tiles_share_of_false_alarms': float(fp_pixels[hard].sum() / max(fp_pixels.sum(), 1)) if hard else 0.0,
}
args.out.parent.mkdir(parents=True, exist_ok=True)
np.savez(args.out, tiles=hard_tiles, candidates=candidates, valid_pixels=valid_pixels, veg_pixels=veg_pixels,
         fp_pixels=fp_pixels, fp_veg_pixels=fp_veg_pixels, veg_threshold=args.veg_threshold, min_pixels=args.min_pixels)
args.out.with_suffix('.json').write_text(json.dumps(summary, indent=2))
log(f"{len(hard):,} hard tiles ({100 * summary['hard_share_of_candidates']:.1f}% of candidates); vegetation is "
    f"{100 * summary['veg_share_of_false_alarms']:.1f}% of model A's false alarms on training-site background "
    f"(and {100 * summary['veg_share_of_pixels']:.1f}% of its pixels); wrote {args.out} and {args.out.with_suffix('.json').name}")

# the worst tiles, to check by eye that the vegetation index picks out vegetation and not, say, green roofs or tarps
num_shown = min(8, len(hard))
if num_shown > 0:
    preview_reader = TileReader(args.data_dir, splits)
    fig, axes = plt.subplots(2, num_shown, figsize=(2.2 * num_shown, 4.6), layout='constrained', squeeze=False)
    for n in range(num_shown):
        t = hard[n]
        X, mask, valid = preview_reader.batch([candidates[t]])
        y, scored = make_labels(mask, valid, 'a', splits, score=True)
        pred = model_a.forward(X).argmax(axis=-1)
        rgb = np.clip(X[0] * std + mean, 0, 255).astype(np.uint8)
        veg = vegetation_mask(rgb, scored[0], args.veg_threshold)
        false_alarm = scored[0] & (y[0] == 0) & (pred[0] == 1)
        overlay = np.zeros(rgb.shape[:2] + (4,), dtype=np.float32)
        overlay[veg] = [0.1, 0.69, 0.48, 0.35] # vegetation, translucent
        overlay[false_alarm] = [0.92, 0.41, 0.2, 0.6] # false alarms
        overlay[false_alarm & veg] = [0.92, 0.41, 0.2, 0.95] # false alarms on vegetation, the ones mining is after
        axes[0, n].imshow(rgb)
        axes[0, n].set_title(f"{fp_veg_pixels[t]:,} px", fontsize=9)
        axes[1, n].imshow(rgb)
        axes[1, n].imshow(overlay)
        for ax in axes[:, n]:
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel('tile')
    axes[1, 0].set_ylabel('green: vegetation\norange: false alarm')
    fig.savefig(args.out.with_suffix('.png'), dpi=110)
    plt.close(fig)
    preview_reader.close()
    log(f"wrote {args.out.with_suffix('.png')}")
