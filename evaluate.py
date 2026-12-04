import argparse
import json
import pathlib
import shutil
import time
import numpy as np
from data import iterate_batches, iterate_image_tiles, count_image_tiles, make_labels
from model import build_model
from metrics import (confusion_matrix, macro_f1, binary_f1, scores_report, format_scores, format_confusion,
                     format_error_breakdown, format_error_decomposition)
from plots import read_history, best_epoch_index, plot_confusion, plot_class_scores, plot_examples
from progress import log, format_duration

# scores the full pipeline once at the end:
#   python evaluate.py DATA_DIR --splits PREP/splits.npz --run-a RUNS/a1 --run-b RUNS/b1
# two evaluations, both with tire pixels not scored and macro F1 defined as for the baseline (metrics.py):
#   held-out site (the headline): every tile of the orthomosaic left out by preprocessing.py --holdout, nothing sampled,
#       which is how the baseline's leave-one-site-out runs are scored, so the numbers compare directly
#   test split: the tiles preprocessing.py set aside from the training sites, with as many background tiles as foreground;
#       easier (same sites as training, and far less background to raise false alarms on), kept for reference
# each scores model A alone (background vs foreground), model B alone (on the true foreground pixels), and the pipeline
# (background wherever A says so, otherwise B's class)
# writes everything for the final report into one folder (default RUNS/report_<run B name>):
#   report.md                 every table, in markdown, with the figures linked
#   metrics.json              the same numbers, machine readable; summarize_loso.py averages these over held-out sites
#   confusion_*.png, scores_*.png, examples_*.png, plus copies of the training curves and data plots
# evaluate_model is also used by train.py to score the dev split after every epoch

# the baseline: the Rosser Lab's best leak-free leave-one-site-out result, per held-out site: macro F1 over the 9 trash
# classes (background excluded, tire voided) and trash vs background F1. UNet++ with an ImageNet-pretrained EfficientNet-B4,
# trained on all three other sites; 4-site mean macro F1 0.152
BASELINE_LOSO = {
    'Ukunda_July2022': {'macro_f1': 0.210, 'binary_f1': 0.454},
    'Kisumu_Jan2023': {'macro_f1': 0.166, 'binary_f1': 0.420},
    'Ukunda_Jan2023': {'macro_f1': 0.173, 'binary_f1': 0.434},
    'Makassar_Tallo_June2024': {'macro_f1': 0.060, 'binary_f1': 0.238},
}
BASELINE_LOSO_MEAN = {'macro_f1': 0.152, 'binary_f1': 0.387}

def site_name(image_name):
    return image_name.removesuffix('.tif').removesuffix('_image')

def load_run(run_dir, ckpt):
    config = json.loads((run_dir / 'config.json').read_text())
    model = build_model(config, np.random.default_rng(0)) # weights are overwritten by the checkpoint
    model.load_state_dict(np.load(run_dir / ckpt))
    model.set_training(False)
    return model, config

def evaluate_model(model, data_dir, splits, tiles, task, num_classes, batch_size, loss_fn, max_batches=0):
    # loss and confusion matrix of one model on the given tiles, with tire pixels not scored
    total_loss = 0.0
    total_valid = 0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    step = 0
    for X, mask, valid in iterate_batches(data_dir, splits, tiles, batch_size):
        if max_batches and step >= max_batches:
            break
        step += 1
        y, valid = make_labels(mask, valid, task, splits, score=True)
        if not valid.any(): # e.g. a batch of background tiles when scoring model B
            continue
        logits = model.forward(X)
        loss, _ = loss_fn(logits, y, valid, mask) # same boundary weights as training; the F1 scores below are not weighted
        num_valid = int(valid.sum())
        total_loss += loss * num_valid # weight each batch by its pixel count, like one big batch
        total_valid += num_valid
        confusion += confusion_matrix(logits.argmax(axis=-1), y, valid, num_classes)
    return total_loss / max(total_valid, 1), confusion

def dev_score(confusion, task):
    # the number train.py picks the best epoch by
    if task == 'a':
        return binary_f1(confusion), 'trash vs background F1'
    return macro_f1(confusion), 'macro F1'

def make_example(x, valid, y_pipeline, valid_pipeline, pred_a, pred_pipeline, mean, std):
    # one tile for examples.png; -1 marks pixels that aren't scored (nodata, tire) so they are drawn black
    rgb = np.clip(x * std + mean, 0, 255).astype(np.uint8) # undo the normalization to get the original colors back
    return {'rgb': rgb,
            'truth': np.where(valid_pipeline, y_pipeline, -1),
            'pred_a': np.where(valid, pred_a, -1),
            'pred_pipeline': np.where(valid, pred_pipeline, -1)}

class Scores:
    # adds up confusion matrices of model A, model B and the pipeline over batches, and keeps the most telling tiles
    def __init__(self, num_b, pipeline_names, mean, std):
        self.num_b = num_b
        self.pipeline_names = pipeline_names
        self.mean = mean
        self.std = std
        self.a = np.zeros((2, 2), dtype=np.int64)
        self.b = np.zeros((num_b, num_b), dtype=np.int64)
        self.pipeline = np.zeros((num_b + 1, num_b + 1), dtype=np.int64)
        self.examples = {} # pipeline class -> the tile with the most pixels of that class
        self.worst_false_fg = None # the tile where model A wrongly marks the most background as foreground
        self.tiles = 0
        self.tiles_run_through_b = 0

    def add(self, X, mask, valid, model_a, model_b, splits):
        pred_a = model_a.forward(X).argmax(axis=-1)
        y_a, valid_a = make_labels(mask, valid, 'a', splits, score=True)
        y_b, valid_b = make_labels(mask, valid, 'b', splits, score=True)
        y_pipeline, valid_pipeline = make_labels(mask, valid, 'pipeline', splits, score=True)
        # model B only changes the result where A says foreground, and is scored alone where the truth is foreground;
        # on a held-out site most tiles have neither, so skipping B there saves most of B's time without changing any number
        need_b = pred_a.any(axis=(1, 2)) | valid_b.any(axis=(1, 2))
        pred_b = np.zeros_like(pred_a)
        if need_b.any():
            pred_b[need_b] = model_b.forward(X[need_b]).argmax(axis=-1)
        pred_pipeline = np.where(pred_a == 1, pred_b + 1, 0) # background wherever A says so, otherwise B's class
        self.a += confusion_matrix(pred_a, y_a, valid_a, 2)
        self.b += confusion_matrix(pred_b, y_b, valid_b, self.num_b)
        self.pipeline += confusion_matrix(pred_pipeline, y_pipeline, valid_pipeline, self.num_b + 1)
        self.tiles += len(X)
        self.tiles_run_through_b += int(need_b.sum())

        for t in range(len(X)):
            for c in range(1, self.num_b + 1):
                count = int(((y_pipeline[t] == c) & valid_pipeline[t]).sum())
                if count == 0:
                    continue
                if c in self.examples and self.examples[c]['count'] >= count:
                    continue
                self.examples[c] = make_example(X[t], valid[t], y_pipeline[t], valid_pipeline[t], pred_a[t], pred_pipeline[t], self.mean, self.std)
                self.examples[c]['count'] = count
                self.examples[c]['title'] = f"most {self.pipeline_names[c]}"
            false_fg = int(((pred_a[t] == 1) & (y_a[t] == 0) & valid_a[t]).sum())
            if self.worst_false_fg is None or false_fg > self.worst_false_fg['count']:
                self.worst_false_fg = make_example(X[t], valid[t], y_pipeline[t], valid_pipeline[t], pred_a[t], pred_pipeline[t], self.mean, self.std)
                self.worst_false_fg['count'] = false_fg
                self.worst_false_fg['title'] = "most false foreground"

    def example_list(self):
        examples = []
        for c in sorted(self.examples):
            examples.append(self.examples[c])
        if self.worst_false_fg is not None:
            examples.append(self.worst_false_fg)
        return examples

def copy_if_exists(source, destination):
    if source.exists():
        shutil.copy(source, destination)
        return True
    return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('data_dir', type=pathlib.Path) # directory with images/ and masks/
    parser.add_argument('--run-a', type=pathlib.Path, required=True) # run directory of model A
    parser.add_argument('--run-b', type=pathlib.Path, required=True) # run directory of model B (softmax or few-shot)
    parser.add_argument('--ckpt', default='best.npz') # checkpoint file inside each run directory
    parser.add_argument('--splits', type=pathlib.Path) # splits.npz written by preprocessing.py; default DATA_DIR/splits.npz
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--out-dir', type=pathlib.Path) # default: report_<run B name> next to the run directories
    parser.add_argument('--max-batches', type=int, default=0) # stop the held-out sweep after this many batches, for quick tests; 0 = no limit
    args = parser.parse_args()

    if args.splits is None:
        args.splits = args.data_dir / 'splits.npz'
    out_dir = args.out_dir
    if out_dir is None:
        out_dir = args.run_b.parent / f"report_{args.run_b.name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    log(f"loading the split from {args.splits} and {args.ckpt} from {args.run_a} and {args.run_b}")
    splits = np.load(args.splits)
    model_a, config_a = load_run(args.run_a, args.ckpt)
    model_b, config_b = load_run(args.run_b, args.ckpt)
    assert config_a['model'] == 'a' and config_b['model'] == 'b', "--run-a and --run-b must be a model A run and a model B run"
    b_names = [str(name) for name in splits['b_names']]
    a_names = ['background', 'foreground']
    pipeline_names = ['background'] + b_names
    num_b = len(b_names)
    mean = splits['mean'].astype(np.float32)
    std = splits['std'].astype(np.float32)
    holdout = str(splits['holdout'])
    site = site_name(holdout)
    reference = BASELINE_LOSO.get(site)

    # held-out site: every tile with a valid pixel
    total_positions = count_image_tiles(args.data_dir, holdout, int(splits['tile_size']), int(splits['stride']))
    log(f"scoring the held-out site {site}: up to {total_positions:,} tile positions (those with no valid pixels are skipped)")
    holdout_scores = Scores(num_b, pipeline_names, mean, std)
    start_time = time.time()
    step = 0
    for X, mask, valid, positions in iterate_image_tiles(args.data_dir, holdout, splits, args.batch_size):
        if args.max_batches and step >= args.max_batches:
            break
        step += 1
        holdout_scores.add(X, mask, valid, model_a, model_b, splits)
        if step % 200 == 0:
            log(f"  {holdout_scores.tiles:,} tiles scored (now at tile row {positions[-1][0]}), {holdout_scores.tiles_run_through_b:,} needed model B; "
                f"macro F1 so far {macro_f1(holdout_scores.pipeline, skip_background=True):.4f} ({format_duration(time.time() - start_time)} so far)")
    log(f"held-out site done: {holdout_scores.tiles:,} tiles in {format_duration(time.time() - start_time)}, "
        f"{holdout_scores.tiles_run_through_b:,} of them through model B")

    # test split from the training sites
    log(f"scoring the test split: {len(splits['test'])} tiles from the training sites")
    test_scores = Scores(num_b, pipeline_names, mean, std)
    for X, mask, valid in iterate_batches(args.data_dir, splits, splits['test'], args.batch_size):
        test_scores.add(X, mask, valid, model_a, model_b, splits)

    log(f"drawing figures in {out_dir}")
    evaluations = [('holdout', holdout_scores, f"held-out site {site}"), ('test', test_scores, "test split (training sites)")]
    for name, scores, where in evaluations:
        plot_confusion(scores.a, a_names, f"model A, {where}", out_dir / f"confusion_a_{name}.png")
        plot_confusion(scores.b, b_names, f"model B, {where} (true foreground only)", out_dir / f"confusion_b_{name}.png")
        plot_confusion(scores.pipeline, pipeline_names, f"pipeline, {where}", out_dir / f"confusion_pipeline_{name}.png")
        plot_class_scores(scores.b, b_names, f"model B, {where} (true foreground only)", out_dir / f"scores_b_{name}.png")
        plot_class_scores(scores.pipeline, pipeline_names, f"pipeline, {where}", out_dir / f"scores_pipeline_{name}.png", skip_background=True)
        plot_examples(scores.example_list(), pipeline_names, out_dir / f"examples_{name}.png")
    prep_dir = args.splits.parent
    copy_if_exists(prep_dir / 'class_distribution.png', out_dir / 'class_distribution.png')
    copy_if_exists(prep_dir / 'histogram.png', out_dir / 'histogram.png')
    for name, run_dir in [('a', args.run_a), ('b', args.run_b)]:
        copy_if_exists(run_dir / 'curves.png', out_dir / f"curves_{name}.png")
        copy_if_exists(run_dir / 'dev_f1_per_class.png', out_dir / f"dev_f1_per_class_{name}.png")
        copy_if_exists(run_dir / 'dev_best_confusion.png', out_dir / f"dev_best_confusion_{name}.png")

    log("writing report.md and metrics.json")
    holdout_macro = macro_f1(holdout_scores.pipeline, skip_background=True)
    holdout_binary = binary_f1(holdout_scores.pipeline)
    report = [f"# Results: held-out site {site}", ""]
    report.append(f"model A: `{args.run_a}`, model B: `{args.run_b}` ({config_b.get('head', 'softmax')} head), checkpoint `{args.ckpt}`")
    report.append("")
    report.append("## Headline: comparison with the baseline")
    report.append("")
    report.append("Both rows are scored the same way: every pixel of the held-out site, macro F1 over the trash classes present "
                  "(background excluded, tire pixels not scored), and trash vs background F1. The baseline's row is its best "
                  "leak-free leave-one-site-out run (UNet++ with an ImageNet-pretrained EfficientNet-B4, trained on the other three sites).")
    report.append("")
    report.append("| | macro F1 | trash vs background F1 |")
    report.append("|---|---:|---:|")
    report.append(f"| this pipeline (A then B), {site} held out | **{holdout_macro:.4f}** | {holdout_binary:.4f} |")
    if reference is not None:
        report.append(f"| baseline, {site} held out | {reference['macro_f1']:.4f} | {reference['binary_f1']:.4f} |")
    report.append(f"| baseline, mean over its 4 held-out sites | {BASELINE_LOSO_MEAN['macro_f1']:.4f} | {BASELINE_LOSO_MEAN['binary_f1']:.4f} |")
    report.append("")
    if reference is None:
        report.append(f"(the baseline has no result for a site named {site}; its sites are {', '.join(BASELINE_LOSO)})")
        report.append("")
    report.append(f"{holdout_scores.tiles:,} tiles scored on the held-out site, {holdout_scores.tiles_run_through_b:,} of them run through model B.")
    report.append("")
    report.append("## Data")
    report.append("")
    summary_path = prep_dir / 'splits_summary.txt'
    if summary_path.exists():
        report.append("```")
        report.append(summary_path.read_text().rstrip())
        report.append("```")
        report.append("")
    report.append("![class distribution](class_distribution.png)")
    report.append("")
    report.append("![pixel histograms](histogram.png)")
    report.append("")
    for name, run_dir in [('a', args.run_a), ('b', args.run_b)]:
        report.append(f"## Model {name.upper()} training")
        report.append("")
        report.append((run_dir / 'run_summary.md').read_text().rstrip())
        report.append("")
        history = read_history(run_dir)
        best = best_epoch_index(history)
        if best is not None:
            record = history[best]
            total_hours = sum(r['train_time_s'] for r in history) / 3600
            report.append(f"best epoch {record['epoch']} of {len(history)} (dev {record['dev_score_name']} {record['dev_score']:.4f}); "
                          f"{total_hours:.1f} hours of training in total")
            report.append("")
        report.append(f"![model {name} training curves](curves_{name}.png)")
        report.append("")
        report.append(f"![model {name} dev F1 per class](dev_f1_per_class_{name}.png)")
        report.append("")
        report.append(f"![model {name} dev confusion matrix at the best epoch](dev_best_confusion_{name}.png)")
        report.append("")
    for name, scores, where in evaluations:
        report.append(f"## Results on the {where}")
        report.append("")
        report.append(format_scores(f"pipeline, {where} (A decides background, B decides the class)", scores.pipeline, pipeline_names, skip_background=True))
        report.append(format_error_decomposition(scores.pipeline))
        report.append(format_error_breakdown(scores.pipeline, pipeline_names))
        report.append(format_scores(f"model A, {where}", scores.a, a_names, skip_background=True))
        report.append(format_scores(f"model B, {where} (scored on true foreground pixels only)", scores.b, b_names))
        report.append(format_confusion(f"pipeline confusion matrix, {where}", scores.pipeline, pipeline_names))
        report.append(f"![pipeline confusion matrix](confusion_pipeline_{name}.png)")
        report.append("")
        report.append(f"![model A confusion matrix](confusion_a_{name}.png)")
        report.append("")
        report.append(f"![model B confusion matrix](confusion_b_{name}.png)")
        report.append("")
        report.append(f"![pipeline scores per class](scores_pipeline_{name}.png)")
        report.append("")
        report.append(f"![model B scores per class](scores_b_{name}.png)")
        report.append("")
        report.append(f"![example tiles](examples_{name}.png)")
        report.append("")
    report = "\n".join(report) + "\n"
    (out_dir / 'report.md').write_text(report)

    metrics = {'site': site, 'holdout_image': holdout, 'run_a': str(args.run_a), 'run_b': str(args.run_b), 'ckpt': args.ckpt,
               'head_b': config_b.get('head', 'softmax'), 'baseline_same_site': reference, 'baseline_mean': BASELINE_LOSO_MEAN}
    for name, scores, where in evaluations:
        metrics[name] = {'tiles': scores.tiles,
                         'pipeline': scores_report(scores.pipeline, pipeline_names, skip_background=True),
                         'model_a': scores_report(scores.a, a_names, skip_background=True),
                         'model_b': scores_report(scores.b, b_names)}
    (out_dir / 'metrics.json').write_text(json.dumps(metrics, indent=2))

    print()
    print(format_scores(f"pipeline, held-out site {site}", holdout_scores.pipeline, pipeline_names, skip_background=True))
    print(format_error_decomposition(holdout_scores.pipeline))
    if reference is not None:
        print(f"baseline on {site}: macro F1 {reference['macro_f1']:.4f}, trash vs background F1 {reference['binary_f1']:.4f}")
    print(f"this pipeline on {site}: macro F1 {holdout_macro:.4f}, trash vs background F1 {holdout_binary:.4f}")
    print()
    print(format_scores("pipeline, test split (training sites)", test_scores.pipeline, pipeline_names, skip_background=True))
    log(f"done; wrote the report, tables and figures to {out_dir}")

if __name__ == '__main__':
    main()
