import math
import pathlib
import numpy as np
import rasterio
from rasterio.windows import Window

# reads the tiles listed in splits.npz (written by preprocessing.py) straight from the orthomosaics
# a tile is (image index into splits['paths'], row, column); its top left pixel is (row * stride, column * stride)

def mask_path_for(data_dir, image_name):
    return data_dir / 'masks' / (pathlib.Path(image_name).stem.removesuffix('image') + 'mask.tif') # same naming rule as preprocessing.py

# tiles on the right and bottom edges hang over the edge of the orthomosaic
# rasterio can read those with boundless=True, but that was 10-50x slower than a plain read on every tile, edge or not
# (it builds a virtual dataset per read), so instead read the part inside the image and pad the rest with zeros

def clipped_window(dataset, row, col, tile_size):
    height = min(tile_size, dataset.height - row)
    width = min(tile_size, dataset.width - col)
    return Window(col_off=col, row_off=row, width=width, height=height)

def pad_tile(array, tile_size):
    # pads the last two axes (rows, columns) up to tile_size with zeros: nodata, black pixels and mask value 0
    pad_rows = tile_size - array.shape[-2]
    pad_cols = tile_size - array.shape[-1]
    padding = [(0, 0)] * (array.ndim - 2) + [(0, pad_rows), (0, pad_cols)]
    return np.pad(array, padding)

def read_tile(image, mask, tile, tile_size, stride):
    i, j, k = tile
    row, col = j*stride, k*stride
    valid = pad_tile(image.dataset_mask(window=clipped_window(image, row, col, tile_size)) > 0, tile_size) # False where nodata
    rgb = pad_tile(image.read([1, 2, 3], window=clipped_window(image, row, col, tile_size)), tile_size) # (3, 256, 256)
    mask_tile = pad_tile(mask.read(1, window=clipped_window(mask, row, col, tile_size)), tile_size) # (256, 256) raw mask values
    rgb = np.transpose(rgb, (1, 2, 0)) # cnn.py expects channels last
    return rgb, mask_tile, valid

def random_orientation(rgb, mask_tile, valid, rng):
    # drone images look straight down, so every rotation and mirror image of a tile is just as realistic
    # 4 rotations x (flipped or not) = all 8 orientations of a square
    turns = rng.integers(4)
    rgb = np.rot90(rgb, turns)
    mask_tile = np.rot90(mask_tile, turns)
    valid = np.rot90(valid, turns)
    if rng.random() < 0.5:
        rgb = rgb[:, ::-1]
        mask_tile = mask_tile[:, ::-1]
        valid = valid[:, ::-1]
    return rgb, mask_tile, valid

def random_color(rgb, valid, rng):
    # the sites were flown on different days, in different light, with different cameras; small random changes of
    # brightness, contrast and color balance teach the model that these don't change what an object is
    # kept mild on purpose: the baseline lost ~0.1 macro F1 to a noise augmentation that was 10x stronger than intended
    rgb = rgb.astype(np.float32)
    brightness = rng.uniform(-20, 20) # added to every channel, on the 0-255 scale
    contrast = rng.uniform(0.8, 1.2) # stretches values away from (or toward) the tile's mean
    channel_gain = rng.uniform(0.9, 1.1, size=3).astype(np.float32) # shifts the color balance
    mean = float(rgb[valid].mean()) if valid.any() else 0.0
    rgb = (rgb - mean) * contrast + mean + brightness
    rgb = rgb * channel_gain
    return np.clip(rgb, 0, 255)

class TileReader:
    # reads tiles by index, keeping every orthomosaic it has opened open until close(); used for batches and for model B's support tiles
    def __init__(self, data_dir, splits):
        self.data_dir = data_dir
        self.paths = [str(path) for path in splits['paths']]
        self.tile_size = int(splits['tile_size'])
        self.stride = int(splits['stride'])
        self.mean = splits['mean'].astype(np.float32)
        self.std = splits['std'].astype(np.float32)
        self.images = {} # image index -> open dataset
        self.masks = {}

    def read(self, tile, rng=None, augment=False):
        i = int(tile[0])
        if i not in self.images:
            self.images[i] = rasterio.open(self.data_dir / 'images' / self.paths[i])
            self.masks[i] = rasterio.open(mask_path_for(self.data_dir, self.paths[i]))
        rgb, mask_tile, valid = read_tile(self.images[i], self.masks[i], tile, self.tile_size, self.stride)
        if augment:
            rgb, mask_tile, valid = random_orientation(rgb, mask_tile, valid, rng)
            rgb = random_color(rgb, valid, rng)
        return rgb, mask_tile, valid

    def batch(self, tiles, rng=None, augment=False):
        # X (m, H, W, 3) float32 normalized, mask (m, H, W) raw mask values, valid (m, H, W) bool
        rgbs, mask_tiles, valids = [], [], []
        for tile in tiles:
            rgb, mask_tile, valid = self.read(tile, rng, augment)
            rgbs.append(rgb)
            mask_tiles.append(mask_tile)
            valids.append(valid)
        return normalize(np.stack(rgbs), np.stack(valids), self.mean, self.std), np.stack(mask_tiles), np.stack(valids)

    def close(self):
        for dataset in self.images.values():
            dataset.close()
        for dataset in self.masks.values():
            dataset.close()

def vegetation_mask(rgb, valid, threshold=0.1):
    # pixels that look like green vegetation, by the excess green index ExG = 2g - r - b (Woebbecke et al. 1995), where
    # r, g, b are each channel's share of R + G + B, so the index ignores brightness and only looks at how green a pixel is:
    # gray, soil and roofs sit near 0, leaves around 0.2-0.4; rgb is (..., 3) on the 0-255 scale (undo normalize first)
    # used by mine_negatives.py and evaluate_sample.py; there is no vegetation label in the masks, so this is the only way to
    # tell which false alarms land on vegetation without looking at every tile
    rgb = rgb.astype(np.float32)
    total = rgb.sum(axis=-1) + 1e-6
    r = rgb[..., 0] / total
    g = rgb[..., 1] / total
    b = rgb[..., 2] / total
    exg = 2 * g - r - b
    return (exg > threshold) & valid

def normalize(rgb, valid, mean, std):
    X = (rgb.astype(np.float32) - mean) / std
    X[~valid] = 0 # nodata pixels become the mean color instead of a large negative value
    return X

def iterate_batches(data_dir, splits, tiles, batch_size, rng=None, shuffle=False, augment=False):
    # yields X, mask, valid (see TileReader.batch) for every tile in tiles, e.g. splits['dev']
    # use make_labels to turn mask into the labels of one model
    order = np.arange(len(tiles))
    if shuffle:
        order = rng.permutation(len(tiles))
    reader = TileReader(data_dir, splits)
    try:
        for start in range(0, len(order), batch_size):
            batch_tiles = []
            for t in order[start:start+batch_size]:
                batch_tiles.append(tiles[t])
            yield reader.batch(batch_tiles, rng, augment)
    finally:
        reader.close()

def count_image_tiles(data_dir, image_name, tile_size, stride):
    with rasterio.open(data_dir / 'images' / image_name) as image:
        num_rows = math.ceil((image.height - tile_size) / stride + 1)
        num_cols = math.ceil((image.width - tile_size) / stride + 1)
    return num_rows * num_cols

def iterate_image_tiles(data_dir, image_name, splits, batch_size):
    # every tile of one whole orthomosaic that has at least one valid pixel, in the tiling preprocessing.py uses
    # this is how the baseline scores a held-out site: every pixel of it, nothing sampled or balanced
    # (pixels in the overlap between neighbouring tiles are scored once per tile, as there)
    # yields X, mask, valid like iterate_batches, plus the (row, column) of each tile
    tile_size = int(splits['tile_size'])
    stride = int(splits['stride'])
    mean = splits['mean'].astype(np.float32)
    std = splits['std'].astype(np.float32)
    with rasterio.open(data_dir / 'images' / image_name) as image:
        with rasterio.open(mask_path_for(data_dir, image_name)) as mask:
            num_rows = math.ceil((image.height - tile_size) / stride + 1)
            num_cols = math.ceil((image.width - tile_size) / stride + 1)
            rgbs, mask_tiles, valids, positions = [], [], [], []
            for j in range(num_rows):
                for k in range(num_cols):
                    row, col = j*stride, k*stride
                    valid = pad_tile(image.dataset_mask(window=clipped_window(image, row, col, tile_size)) > 0, tile_size)
                    if not valid.any():
                        continue
                    rgb = pad_tile(image.read([1, 2, 3], window=clipped_window(image, row, col, tile_size)), tile_size)
                    mask_tile = pad_tile(mask.read(1, window=clipped_window(mask, row, col, tile_size)), tile_size)
                    rgbs.append(np.transpose(rgb, (1, 2, 0)))
                    mask_tiles.append(mask_tile)
                    valids.append(valid)
                    positions.append((j, k))
                    if len(rgbs) == batch_size:
                        yield normalize(np.stack(rgbs), np.stack(valids), mean, std), np.stack(mask_tiles), np.stack(valids), positions
                        rgbs, mask_tiles, valids, positions = [], [], [], []
            if len(rgbs) > 0:
                yield normalize(np.stack(rgbs), np.stack(valids), mean, std), np.stack(mask_tiles), np.stack(valids), positions

def make_labels(mask, valid, task, splits, score=False):
    # turns raw mask values into class indices for one task, and narrows valid to the pixels that task is scored on
    #   'a':        0 = background, 1 = foreground; every valid pixel counts
    #   'b':        index into splits['b_names']; only foreground pixels count
    #   'pipeline': 0 = background, 1 + index into splits['b_names'] for foreground
    # mask values that aren't one of model B's classes (0 and Tire) are background
    # score=True applies the baseline's scoring rule on top: Tire pixels (splits['void_values']) are not scored at all;
    # training keeps them as background, so model A learns not to call tires trash
    b_index = np.full(256, -1) # mask value -> model B class index; -1 for background
    for c in range(len(splits['b_values'])):
        b_index[splits['b_values'][c]] = c
    b_class = b_index[mask]
    if score:
        void = np.isin(mask, splits['void_values'])
        valid = valid & ~void
    if task == 'a':
        y = b_class >= 0
    elif task == 'b':
        valid = valid & (b_class >= 0)
        y = np.maximum(b_class, 0) # background pixels are not valid here, so their label doesn't matter
    elif task == 'pipeline':
        y = b_class + 1
    else:
        raise ValueError(f"unknown task {task}")
    return y.astype(np.intp), valid
