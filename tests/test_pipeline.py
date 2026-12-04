import json
import os
import pathlib
import subprocess
import sys
import tempfile
import warnings
import numpy as np
import rasterio
from data import iterate_batches, make_labels

warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning) # the fake images have no coordinates

# end-to-end run on small fake orthomosaics: preprocessing.py -> train.py for A, B and the few-shot B -> evaluate.py -> summarize_loso.py
# checks the splits for leakage and that every class reaches train, dev and test; run from the repo root:
#   python -m tests.test_pipeline

IMAGE_SIZE = 4032 # 21 x 21 tiles of 256 with stride 192; big enough that dev/test overlap removal leaves training tiles for every class
HOLDOUT_SIZE = 768 # the held-out site is scored tile by tile at the end, so it gets blobs too, but stays small to keep the test fast
NUM_IMAGES = 4 # the last one is the holdout
BLOBS_PER_CLASS = 4 # per image
BLOB_SIZE = 48
REPO = pathlib.Path(__file__).resolve().parent.parent

def write_tif(path, array, nodata=None):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore') # the fake images have no coordinates
        with rasterio.open(path, 'w', driver='GTiff', width=array.shape[2], height=array.shape[1],
                           count=array.shape[0], dtype=array.dtype, nodata=nodata) as dataset:
            dataset.write(array)

def make_fake_dataset(data_dir, rng):
    (data_dir / 'images').mkdir()
    (data_dir / 'masks').mkdir()
    class_colors = rng.integers(1, 256, size=(11, 3)) # each class gets its own color, so the models have something to learn
    for n in range(NUM_IMAGES):
        size = IMAGE_SIZE
        if n == NUM_IMAGES - 1:
            size = HOLDOUT_SIZE
        rgb = rng.integers(1, 256, size=(3, size, size)).astype(np.uint8)
        mask = np.zeros((1, size, size), dtype=np.uint8)
        for value in range(1, 11):
            for _ in range(BLOBS_PER_CLASS):
                row, col = rng.integers(min(300, size // 3), size - BLOB_SIZE, size=2)
                mask[0, row:row+BLOB_SIZE, col:col+BLOB_SIZE] = value
                for channel in range(3):
                    rgb[channel, row:row+BLOB_SIZE, col:col+BLOB_SIZE] = class_colors[value, channel]
        if n == 0:
            rgb[:, :, :300] = 0 # a nodata strip, so some tiles get thrown out and some are partly invalid
        write_tif(data_dir / 'images' / f"site{n}_image.tif", rgb, nodata=0)
        write_tif(data_dir / 'masks' / f"site{n}_mask.tif", mask)

def run(args):
    env = dict(os.environ, MPLBACKEND='Agg', PYTHONWARNINGS='ignore')
    result = subprocess.run([sys.executable] + args, cwd=REPO, env=env, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        raise RuntimeError(f"{' '.join(args)} failed")
    return result.stdout

def neighbors(tile):
    i, j, k = tile
    result = set()
    for dj in (-1, 0, 1):
        for dk in (-1, 0, 1):
            result.add((i, j+dj, k+dk))
    return result

def tile_set(splits, split):
    tiles = set()
    for tile in splits[split]:
        tiles.add(tuple(int(x) for x in tile))
    return tiles

def check_splits(data_dir, splits_path):
    splits = np.load(splits_path)
    assert 'site3_image.tif' not in list(splits['paths']), "holdout image should not be in any split"
    test = tile_set(splits, 'test')
    dev = tile_set(splits, 'dev')
    train_a = tile_set(splits, 'train_a')
    train_b = tile_set(splits, 'train_b')
    assert train_b <= train_a, "model B's train tiles should all be in model A's train set"
    near_test = set()
    for tile in test:
        near_test |= neighbors(tile)
    near_dev = set()
    for tile in dev:
        near_dev |= neighbors(tile)
    assert not (dev & near_test), "a dev tile overlaps a test tile"
    assert not (train_a & near_test), "a train tile overlaps a test tile"
    assert not (train_a & near_dev), "a train tile overlaps a dev tile"
    background_pool = tile_set(splits, 'train_bg') | tile_set(splits, 'spare_bg') # model A draws fresh background from these every epoch
    assert not (background_pool & (near_test | near_dev)), "a background tile model A can train on overlaps a dev or test tile"
    assert tile_set(splits, 'train_bg') <= train_a
    num_classes = len(splits['b_names'])
    assert num_classes == 9 and 'Tire' not in list(splits['b_names'])
    for split in ['train_b', 'dev', 'test']:
        class_pixels = np.zeros(num_classes, dtype=np.int64)
        for X, mask, valid in iterate_batches(data_dir, splits, splits[split], 8):
            y, valid = make_labels(mask, valid, 'b', splits)
            class_pixels += np.bincount(y[valid], minlength=num_classes)
        missing = []
        for c in range(num_classes):
            if class_pixels[c] == 0:
                missing.append(str(splits['b_names'][c]))
        assert not missing, f"{split} has no pixels of {missing}"
    print(f"splits ok: {len(train_a)} train_a, {len(train_b)} train_b, {len(dev)} dev, {len(test)} test tiles")

def test_pipeline():
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = pathlib.Path(tmp) / 'data' # like the shared group directory on sherlock: only images/ and masks/
        work_dir = pathlib.Path(tmp) / 'work' # like $SCRATCH/glassbox-ml
        data_dir.mkdir()
        make_fake_dataset(data_dir, rng)
        prep_dir = work_dir / 'prep'
        run(['preprocessing.py', str(data_dir), '--holdout', 'site3_image.tif', '--out-dir', str(prep_dir)])
        for name in ['splits.npz', 'splits_summary.txt', 'class_distribution.png', 'histogram.png']:
            assert (prep_dir / name).exists(), f"preprocessing did not write {name}"
        assert not (data_dir / 'splits.npz').exists(), "nothing should be written into the data directory"
        splits_path = prep_dir / 'splits.npz'
        check_splits(data_dir, splits_path)

        quick = ['--splits', str(splits_path), '--arch', 'unet', '--width', '4', '--depth', '2', '--batch-size', '4', '--max-batches', '3', '--log-every', '0']
        site_dir = work_dir / 'runs' / 'site3' # like $SCRATCH/glassbox-ml/runs/<held-out site>
        boundary = ['--edge-weight', '0.3', '--edge-sigma', '2']
        no_boundary = ['--edge-weight', '1'] # the default is the boundary-aware loss, so the unweighted run has to ask for it
        experiments = [('a', 'a', boundary), ('b', 'b', no_boundary), ('b_proto', 'b', ['--head', 'proto', '--embed-dim', '8', '--bank-size', '2'] + boundary)]
        for run_name, model, extra in experiments:
            run_dir = site_dir / run_name
            run(['train.py', str(data_dir), '--model', model, '--run-dir', str(run_dir), '--epochs', '2'] + quick + extra)
            output = run(['train.py', str(data_dir), '--model', model, '--run-dir', str(run_dir), '--epochs', '3'] + quick + extra)
            assert 'resumed from' in output, "second run should resume from last.npz"
            history = (run_dir / 'history.jsonl').read_text().splitlines()
            assert len(history) == 3, f"expected 3 epochs in history, got {len(history)}"
            for name in ['best.npz', 'run_summary.md', 'curves.png', 'dev_f1_per_class.png', 'dev_best.md', 'dev_best_confusion.png']:
                assert (run_dir / name).exists(), f"train.py did not write {name}"
            summary_text = (run_dir / 'run_summary.md').read_text()
            if extra[-4:] == boundary:
                assert 'boundary-aware' in summary_text, f"{run_name}: run_summary.md should describe the boundary-aware loss"
            else:
                assert 'no boundary weighting' in summary_text, f"{run_name}: run_summary.md should say there is no boundary weighting"
            print(f"{run_name}: trained, resumed, {len(history)} epochs logged, plots written")
        assert 'prototypes' in np.load(site_dir / 'b_proto' / 'best.npz'), "the few-shot checkpoint must carry its prototypes"
        try:
            run(['train.py', str(data_dir), '--model', 'b', '--run-dir', str(site_dir / 'b'), '--epochs', '3'] + quick + ['--head', 'proto'])
            raise AssertionError("resuming a softmax run as a few-shot run should be refused")
        except RuntimeError:
            pass
        try:
            # run b was trained without boundary weighting; resuming it with the default (boundary-aware) loss would mix two losses
            run(['train.py', str(data_dir), '--model', 'b', '--run-dir', str(site_dir / 'b'), '--epochs', '3'] + quick)
            raise AssertionError("resuming an unweighted run with the boundary-aware loss should be refused")
        except RuntimeError:
            pass

        expected = ['report.md', 'metrics.json', 'class_distribution.png', 'histogram.png', 'curves_a.png', 'curves_b.png',
                    'dev_f1_per_class_a.png', 'dev_f1_per_class_b.png', 'dev_best_confusion_a.png', 'dev_best_confusion_b.png']
        for where in ['holdout', 'test']:
            for figure in ['confusion_a', 'confusion_b', 'confusion_pipeline', 'scores_b', 'scores_pipeline', 'examples']:
                expected.append(f"{figure}_{where}.png")
        for run_b in ['b', 'b_proto']:
            run(['evaluate.py', str(data_dir), '--splits', str(splits_path), '--run-a', str(site_dir / 'a'), '--run-b', str(site_dir / run_b)])
            report_dir = site_dir / f"report_{run_b}"
            for name in expected:
                assert (report_dir / name).exists(), f"evaluate.py did not write {name}"
            metrics = json.loads((report_dir / 'metrics.json').read_text())
            assert metrics['site'] == 'site3' and metrics['holdout']['tiles'] > 0
            assert len(metrics['holdout']['pipeline']['confusion']) == 10 # background + 9 classes
            assert len(metrics['holdout']['model_b']['classes']) == 9
            report = (report_dir / 'report.md').read_text()
            for image in expected[2:]:
                assert f"({image})" in report, f"report.md does not link {image}"
            print(f"evaluate {run_b} ok: held-out site macro F1 {metrics['holdout']['pipeline']['macro_f1']:.3f} on fake data; report in {len(expected)} files")

        # vegetation hard-negative mining: mine with model A, fine-tune a copy with the mined tiles, compare both on a sample
        # --veg-threshold -1 counts every pixel as vegetation, because the fake images have no real vegetation to find
        run(['mine_negatives.py', str(data_dir), '--splits', str(splits_path), '--run-a', str(site_dir / 'a'),
             '--candidates', '100', '--min-pixels', '1', '--veg-threshold', '-1'])
        hard = np.load(site_dir / 'a' / 'hard_negatives_veg.npz')
        background_pool = tile_set(np.load(splits_path), 'train_bg') | tile_set(np.load(splits_path), 'spare_bg')
        for tile in hard['tiles']:
            assert tuple(int(x) for x in tile) in background_pool, "a mined hard negative is outside the training background pool"
        fine_tune = ['--init-from', str(site_dir / 'a' / 'best.npz'), '--hard-negatives', str(site_dir / 'a' / 'hard_negatives_veg.npz'),
                     '--lr', '3e-4', '--warmup-epochs', '0.5']
        output = run(['train.py', str(data_dir), '--model', 'a', '--run-dir', str(site_dir / 'a_hn'), '--epochs', '1'] + quick + boundary + fine_tune)
        assert 'starting from the weights' in output, "the fine-tune should start from --init-from"
        assert 'mined vegetation hard negatives' in (site_dir / 'a_hn' / 'run_summary.md').read_text()
        output = run(['train.py', str(data_dir), '--model', 'a', '--run-dir', str(site_dir / 'a_hn'), '--epochs', '2'] + quick + boundary + fine_tune)
        assert 'resumed from' in output and 'starting from the weights' not in output, "a resumed fine-tune must not reload --init-from"
        run(['evaluate_sample.py', str(data_dir), '--splits', str(splits_path), '--run-a', str(site_dir / 'a'), str(site_dir / 'a_hn'),
             '--run-b', str(site_dir / 'b'), '--fraction', '0.5', '--full-metrics', str(site_dir / 'report_b' / 'metrics.json')])
        sample = json.loads((site_dir / 'sample_0.5' / 'metrics_sample.json').read_text())
        assert sample['tiles'] > 0 and 'minus_reference' in sample['runs']['a_hn']['f1']
        print("hard-negative mining ok: mined, fine-tuned, resumed, compared on a sample")

        output = run(['summarize_loso.py', str(work_dir / 'runs'), '--report', 'report_b_proto'])
        assert (work_dir / 'runs' / 'loso_report_b_proto.md').exists() and 'site3' in output
        print("summarize_loso ok")

if __name__ == '__main__':
    test_pipeline()
    print("pipeline test passed")
