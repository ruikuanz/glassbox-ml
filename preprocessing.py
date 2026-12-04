import argparse
import pathlib
import rasterio
import math
import time
import numpy as np
import matplotlib.pyplot as plt
from progress import log, format_duration
from data import clipped_window, pad_tile # reads tiles that hang over the image edge without rasterio's slow boundless reads

TILE_SIZE = 256
OVERLAP = 64
STRIDE = TILE_SIZE-OVERLAP
MIN_VALID_FRACTION = 0.6 # discard tiles with 40% or more nodata pixels
MIN_CLASS_FRACTION = 0.005 # used for data split stratification only; say tile contains a class iff 0.5% or more of that tile is of the class
NUM_BINS = 256 # orthomosaics all have dtype=uint8
TEST_PCT = 0.1
DEV_PCT = 0.2
SEED = 42
CLASS_NAMES = {1: 'Bin', 2: 'Dump Lg', 3: 'Dump Med', 4: 'Mix', 5: 'Pile Canal', 6: 'Pile Sm', 7: 'Recy', 8: 'Scat g', 9: 'Scat r', 10: 'Tire'} # mask pixel value -> class name; check against the per-value pixel counts printed at the end
BACKGROUND_VALUES = [10] # Tire is not a class: model A learns tires are background, and model B never has to classify them
B_VALUES = [value for value in CLASS_NAMES if value not in BACKGROUND_VALUES] # model B's classes, in the order of its outputs

def neighbors(tile):
    i, j, k = tile
    return {(i, j+dj, k+dk) for dj in (-1, 0, 1) for dk in (-1, 0, 1)} # the 9 tiles centered at the sampled test tile all overlap the sampled test tile; remove to prevent leakage

def count_intraclass_nonoverlap(list):
    num_kept, unusable = 0, set()
    for tile in list:
        if tile not in unusable:
            num_kept += 1
            unusable |= neighbors(tile)
    return num_kept / len(list) # proportion of tiles that don't have overlap; this is closer to the true number of examples we have

def sample(to_sample_from, num_to_sample):
    result = []
    for list in to_sample_from:
        sampled = rng.choice(len(list), size=num_to_sample, replace=False)
        for s in sampled:
            result.append(list[s])
    return result

def remove_overlapping(to_modify, sampled):
    unusable = set().union(*(neighbors(tile) for tile in sampled))
    return [[tile for tile in list if tile not in unusable] for list in to_modify]

def as_tile_array(tiles):
    return np.array(tiles, dtype=np.int64).reshape(-1, 3) # keeps shape (0, 3) when a split is empty

parser = argparse.ArgumentParser()
parser.add_argument('DATA_DIR', type=pathlib.Path) # expect this directory to contain images/ and masks/
parser.add_argument('--holdout', required=True) # filename, not full path
parser.add_argument('--out-dir', type=pathlib.Path) # where splits.npz, plots and the summary go; default DATA_DIR
args = parser.parse_args()
out_dir = args.out_dir if args.out_dir is not None else args.DATA_DIR
out_dir.mkdir(parents=True, exist_ok=True)
images_dir = args.DATA_DIR / 'images' # expect only .tif files
all_paths = sorted(images_dir.glob('*.tif'))
assert args.holdout in [path.name for path in all_paths], f"--holdout {args.holdout} is not in {images_dir}"
paths = [path for path in all_paths if path.name != args.holdout]
log(f"found {len(all_paths)} orthomosaics in {images_dir}; holding out {args.holdout}, tiling the other {len(paths)}")
start_time = time.time()

all_usable = []
tile_pxs = {} # tile -> (valid pixels, foreground pixels); tire pixels count as background
tile_class_pxs = {} # tile -> pixel count of each of model B's classes
value_pxs = np.zeros(256, dtype=np.int64) # pixel count of every mask value; used to check CLASS_NAMES
value_tiles = np.zeros(256, dtype=np.int64) # number of tiles each mask value appears in at all
rng = np.random.default_rng(seed=SEED)

for i in range(len(paths)):
    image_path = paths[i]
    mask_path = args.DATA_DIR / 'masks'/ (image_path.stem.removesuffix('image') + 'mask.tif')
    assert mask_path.exists(), f"no mask for {image_path}"
    with rasterio.open(image_path) as image:
        with rasterio.open(mask_path) as mask:
            assert mask.dtypes[0] == 'uint8', f"{mask_path} is {mask.dtypes[0]}, expected uint8 class values"
            num_rows = math.ceil((image.height - TILE_SIZE) / STRIDE + 1)
            num_cols = math.ceil((image.width - TILE_SIZE) / STRIDE + 1)
            num_usable_before = len(all_usable)
            for j in range(num_rows):
                for k in range(num_cols):
                    row, col = j*STRIDE, k*STRIDE # top left corner of one tile (input to model)
                    valid = pad_tile(image.dataset_mask(window=clipped_window(image, row, col, TILE_SIZE)) > 0, TILE_SIZE) # (256, 256) boolean ndarray; False where nodata
                    if (valid.mean() <= MIN_VALID_FRACTION):
                        continue
                    mask_tile = pad_tile(mask.read(1, window=clipped_window(mask, row, col, TILE_SIZE)), TILE_SIZE) # (256, 256)
                    value_counts = np.bincount(mask_tile[valid], minlength=256) # pixels of each mask value in this tile
                    num_pxs_valid = int(valid.sum())
                    tile = (i, j, k) # uniquely identifying
                    all_usable.append(tile)
                    class_pxs = value_counts[B_VALUES]
                    tile_pxs[tile] = (num_pxs_valid, int(class_pxs.sum()))
                    tile_class_pxs[tile] = class_pxs
                    value_pxs += value_counts
                    value_tiles += value_counts > 0
    log(f"  image {i + 1}/{len(paths)} {image_path.name}: {num_rows * num_cols} tiles, {len(all_usable) - num_usable_before} usable "
        f"({format_duration(time.time() - start_time)} so far)")

unknown_values = [value for value in range(1, 256) if value_pxs[value] > 0 and value not in CLASS_NAMES]
assert len(unknown_values) == 0, f"mask values {unknown_values} are not in CLASS_NAMES"

log(f"tiling done: {len(all_usable)} usable tiles; splitting into test, dev and train")
# each tile gets one category: the rarest class it contains, or background if it contains none
class_tile_counts = np.zeros(len(B_VALUES), dtype=np.int64) # how many tiles contain each class
for tile in all_usable:
    class_tile_counts += tile_class_pxs[tile] / tile_pxs[tile][0] >= MIN_CLASS_FRACTION
rarest_first = np.argsort(class_tile_counts, kind='stable')
categories = [[] for _ in range(len(B_VALUES))]
bg = []
for tile in all_usable:
    contains = tile_class_pxs[tile] / tile_pxs[tile][0] >= MIN_CLASS_FRACTION
    category = None
    for c in rarest_first:
        if contains[c]:
            category = c
            break
    if category is None:
        bg.append(tile)
    else:
        categories[category].append(tile)
fg_tiles = set(all_usable) - set(bg)

# split data; one dev set and one test set shared by model A, model B and the full pipeline
# sample rarest categories first, so overlap removal around common-class tiles can't eat the few rare tiles first
lists = [categories[c] for c in rarest_first] + [bg]
num_test, num_dev = [], []
for list in lists[:-1]:
    if len(list) == 0:
        num_test.append(0)
        num_dev.append(0)
        continue
    adjustment = count_intraclass_nonoverlap(list)
    num_test.append(max(1, round(TEST_PCT * adjustment * len(list)))) # at least one tile of every class in test and in dev
    num_dev.append(max(1, round(DEV_PCT * adjustment * len(list))))
num_test.append(sum(num_test)) # as many background tiles as foreground tiles
num_dev.append(sum(num_dev))

test = []
for c in range(len(lists)):
    sampled = sample([lists[c]], min(num_test[c], len(lists[c])))
    test.extend(sampled)
    lists = remove_overlapping(lists, sampled)
dev = []
for c in range(len(lists)):
    sampled = sample([lists[c]], min(num_dev[c], len(lists[c])))
    dev.extend(sampled)
    lists = remove_overlapping(lists, sampled)

# training sets come from whatever is left; nothing left overlaps a dev or test tile
train_b = [] # every remaining foreground tile, no oversampling
for list in lists[:-1]:
    train_b.extend(list)
bg = lists[-1]
train_bg = sample([bg], min(len(train_b), len(bg))) # model A gets a balanced train set, as many background tiles as foreground
train_bg_set = set(train_bg)
spare_bg = [tile for tile in bg if tile not in train_bg_set]
train_a = train_b + train_bg

log(f"split done: train_a {len(train_a)}, train_b {len(train_b)}, dev {len(dev)}, test {len(test)} tiles; "
    f"computing normalization stats from the train_a tiles")
start_time = time.time()
# normalization stats from model A's train tiles (model B's train tiles are a subset of them)
histogram = np.zeros((3, NUM_BINS), dtype=np.int64) # track per-channel counts for normalization; np.int64 needed for billions of pixels
for i in range(len(paths)):
    with rasterio.open(paths[i]) as image:
        for tile in train_a:
            if tile[0] != i:
                continue
            row, col = tile[1]*STRIDE, tile[2]*STRIDE
            valid = pad_tile(image.dataset_mask(window=clipped_window(image, row, col, TILE_SIZE)) > 0, TILE_SIZE)
            rgb_tile = pad_tile(image.read([1, 2, 3], window=clipped_window(image, row, col, TILE_SIZE)), TILE_SIZE)
            for channel in range(3):
                histogram[channel] += np.bincount(rgb_tile[channel][valid], minlength=NUM_BINS)
    log(f"  image {i + 1}/{len(paths)} {paths[i].name} done ({format_duration(time.time() - start_time)} so far)")

v = np.arange(NUM_BINS)
n = histogram.sum(axis=1)
mean = (histogram * v).sum(axis=1) / n
std = np.sqrt((histogram * v**2).sum(axis=1) / n - mean**2)

# training pixel counts per class, for the class weights in the loss
train_a_pxs = np.zeros(2, dtype=np.int64) # background, foreground
for tile in train_a:
    num_pxs_valid, num_pxs_fg = tile_pxs[tile]
    train_a_pxs += [num_pxs_valid - num_pxs_fg, num_pxs_fg]
train_b_pxs = np.zeros(len(B_VALUES), dtype=np.int64)
for tile in train_b:
    train_b_pxs += tile_class_pxs[tile]

# pixels of each model B class and valid pixels in every train_b tile; the few-shot model B (fewshot.py) uses these
# to pick support tiles that contain a given class
train_b_class_pxs = np.zeros((len(train_b), len(B_VALUES)), dtype=np.int64)
train_b_valid_pxs = np.zeros(len(train_b), dtype=np.int64)
for t in range(len(train_b)):
    train_b_class_pxs[t] = tile_class_pxs[train_b[t]]
    train_b_valid_pxs[t] = tile_pxs[train_b[t]][0]

np.savez(out_dir/'splits.npz', paths=[path.name for path in paths], holdout=args.holdout, tile_size=TILE_SIZE, stride=STRIDE,
         train_a=as_tile_array(train_a), train_b=as_tile_array(train_b), train_bg=as_tile_array(train_bg),
         dev=as_tile_array(dev), test=as_tile_array(test), spare_bg=as_tile_array(spare_bg),
         mean=mean, std=std, train_a_pxs=train_a_pxs, train_b_pxs=train_b_pxs,
         train_b_class_pxs=train_b_class_pxs, train_b_valid_pxs=train_b_valid_pxs, min_class_fraction=MIN_CLASS_FRACTION,
         b_values=B_VALUES, b_names=[CLASS_NAMES[value] for value in B_VALUES], # any mask value not in b_values is background
         void_values=BACKGROUND_VALUES) # background for training, but not scored (the baseline voids tire the same way)
log(f"saved {out_dir/'splits.npz'}")



# summary statistics; printed and saved to splits_summary.txt for the report
summary = []
summary.append(f"{'split':<10}{'tiles':>8}{'fg':>8}{'bg':>8}{'valid px':>15}{'fg px':>12}{'fg px %':>10}")
for name, tiles in [('train_a', train_a), ('train_b', train_b), ('dev', dev), ('test', test), ('spare_bg', spare_bg)]:
    n_fg = sum(t in fg_tiles for t in tiles)
    px_valid, px_fg = np.array([tile_pxs[t] for t in tiles], dtype=np.int64).reshape(-1, 2).sum(axis=0)
    pct = 100 * px_fg / px_valid if px_valid else float('nan')
    summary.append(f"{name:<10}{len(tiles):>8}{n_fg:>8}{len(tiles) - n_fg:>8}{px_valid:>15,}{px_fg:>12,}{pct:>9.4f}%")
summary.append("")
for c, ch in enumerate('RGB'):
    summary.append(f"{ch}: mean {mean[c]:.2f}, std {std[c]:.2f}")
# per-class counts; compare the pixel counts with the labeling summary to check CLASS_NAMES
# tile columns count tiles where the class is at least MIN_CLASS_FRACTION of the tile
summary.append("")
summary.append(f"{'value':<7}{'class':<12}{'pixels':>14}{'any tiles':>11}{'train':>8}{'dev':>6}{'test':>6}")
split_tile_counts = {} # class name -> tiles containing it in train_b, dev, test; used for the plot below
for value in CLASS_NAMES:
    if value in BACKGROUND_VALUES:
        summary.append(f"{value:<7}{CLASS_NAMES[value]:<12}{value_pxs[value]:>14,}{value_tiles[value]:>11}   (background)")
        continue
    c = B_VALUES.index(value)
    split_counts = []
    for tiles in [train_b, dev, test]:
        split_counts.append(sum(tile_class_pxs[t][c] / tile_pxs[t][0] >= MIN_CLASS_FRACTION for t in tiles))
    split_tile_counts[CLASS_NAMES[value]] = split_counts
    summary.append(f"{value:<7}{CLASS_NAMES[value]:<12}{value_pxs[value]:>14,}{value_tiles[value]:>11}{split_counts[0]:>8}{split_counts[1]:>6}{split_counts[2]:>6}")
summary.append("")
summary.append("class weights are computed in train.py from these training pixel counts:")
summary.append("model A: " + ", ".join(f"{name} {count:,}" for name, count in zip(['background', 'foreground'], train_a_pxs)))
summary.append("model B: " + ", ".join(f"{CLASS_NAMES[value]} {count:,}" for value, count in zip(B_VALUES, train_b_pxs)))
print()
print("\n".join(summary))
print()
(out_dir / 'splits_summary.txt').write_text("\n".join(summary) + "\n")
# per-channel histograms of train pixels
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(7, 6), layout='constrained')
for c, (ax, ch) in enumerate(zip(axes, ['Red', 'Green', 'Blue'])):
    ax.plot(v, histogram[c] / n[c], color='0.25', lw=1.5)
    ax.axvline(mean[c], color='0.25', lw=1, ls='--')
    ax.set_title(f"{ch}  (mean {mean[c]:.1f}, std {std[c]:.1f})", loc='left', fontsize=10)
    ax.grid(alpha=0.3)
    ax.spines[['top', 'right']].set_visible(False)
axes[1].set_ylabel('fraction of train pixels')
axes[-1].set_xlabel('pixel value')
axes[-1].set_xlim(0, 255)
fig.savefig(out_dir / 'histogram.png', dpi=150)
# class imbalance: pixels per class over all images (log scale), and tiles per class in each split
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout='constrained')
names = ['background (0)']
counts = [value_pxs[0]]
for value in CLASS_NAMES:
    label = CLASS_NAMES[value]
    if value in BACKGROUND_VALUES:
        label += ' (background)'
    names.append(label)
    counts.append(value_pxs[value])
axes[0].barh(names, counts, color='0.35')
axes[0].set_xscale('log')
axes[0].invert_yaxis()
axes[0].set_xlabel('pixels (log scale)')
axes[0].set_title('pixels per mask value, all images except holdout', loc='left', fontsize=10)
b_names = [CLASS_NAMES[value] for value in B_VALUES] # not list(...): "list" is used as a variable name above
y = np.arange(len(b_names))
for s_index, (split_name, color) in enumerate(zip(['train', 'dev', 'test'], ['0.25', '0.55', '0.8'])):
    axes[1].barh(y + (s_index - 1) * 0.27, [split_tile_counts[name][s_index] for name in b_names], height=0.27, color=color, label=split_name)
axes[1].set_yticks(y, b_names)
axes[1].invert_yaxis()
axes[1].set_xscale('log')
axes[1].set_xlim(left=0.5) # so a class with a single tile in a split still shows a bar
axes[1].set_xlabel('tiles containing the class (log scale)')
axes[1].set_title('model B classes per split', loc='left', fontsize=10)
axes[1].legend(frameon=False, loc='upper left', bbox_to_anchor=(1, 1))
for ax in axes:
    ax.grid(alpha=0.3, axis='x')
    ax.spines[['top', 'right']].set_visible(False)
fig.savefig(out_dir / 'class_distribution.png', dpi=150)
log(f"done; wrote splits.npz, splits_summary.txt, histogram.png and class_distribution.png to {out_dir}")
