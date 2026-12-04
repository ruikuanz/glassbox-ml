import argparse
import json
import math
import os
import pathlib
import sys
import time
import numpy as np
from data import TileReader, make_labels
from model import build_model
from losses import combined_loss, class_weights_from_counts, boundary_weights
from optim import build_optimizer, learning_rate, clip_gradients
from evaluate import evaluate_model, dev_score
from metrics import per_class_scores, format_scores, format_confusion
from plots import plot_history, plot_confusion
from progress import log, format_duration

# trains model A (background vs foreground) or model B (class of each foreground pixel):
#   python train.py DATA_DIR --model a --run-dir RUNS/a1
#   python train.py DATA_DIR --model b --run-dir RUNS/b1
#   python train.py DATA_DIR --model b --head proto --run-dir RUNS/b1_proto     (few-shot model B, see fewshot.py)
#   python train.py DATA_DIR --model a --run-dir RUNS/a_hn --init-from RUNS/a1/best.npz --hard-negatives RUNS/a1/hard_negatives_veg.npz \
#       --epochs 8 --lr 3e-4      (fine-tunes model A with extra vegetation hard negatives, see mine_negatives.py)
# both use the shared dev split from splits.npz to pick the best epoch, scored the way the baseline is scored (metrics.py):
#   model A: trash vs background F1 (tire pixels not scored)
#   model B: macro F1 over the classes present, on the true foreground pixels
# files in --run-dir:
#   config.json    arguments of the run; evaluate.py rebuilds the model from it
#   history.jsonl  one line of train and dev scores per epoch
#   last.npz       weights and optimizer state after the latest epoch; running the same command again resumes from it
#   best.npz       weights from the epoch with the best dev score
#   run_summary.md architecture, settings and class weights, for the report
#   curves.png, dev_f1_per_class.png          redrawn after every epoch
#   dev_best.md, dev_best_confusion.png       dev tables and confusion matrix of the best epoch so far

# these change the weights, or the loss the report describes; anything else can change between resubmits
MUST_MATCH_TO_RESUME = ['model', 'arch', 'width', 'kernel', 'depth', 'head', 'embed_dim', 'edge_weight', 'edge_sigma',
                        'init_from', 'hard_negatives', 'hard_fraction']

def save_npz(path, state):
    # write to a temporary file and then rename, so a job killed mid-write never leaves a broken checkpoint
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **state)
    os.replace(tmp, path)

parser = argparse.ArgumentParser()
# the defaults are the settings of the reported runs: the seven settings sweep.py tunes (learning rate, weight decay,
# batch size, Dice weight, class weight power, edge weight and sigma) are the best trial of the sweep on the Ukunda July 2022 fold
parser.add_argument('data_dir', type=pathlib.Path) # directory with images/ and masks/
parser.add_argument('--model', required=True, choices=['a', 'b'])
parser.add_argument('--run-dir', type=pathlib.Path, required=True)
parser.add_argument('--splits', type=pathlib.Path) # splits.npz written by preprocessing.py; default DATA_DIR/splits.npz
# architecture
parser.add_argument('--arch', default='unet', choices=['unet', 'baseline', 'tiny'])
parser.add_argument('--width', type=int, default=16) # channels at full resolution; doubles at every level of the U-Net
parser.add_argument('--depth', type=int, default=4) # U-Net levels: a 256 tile goes down to 256 / 2**depth
parser.add_argument('--kernel', type=int, default=3) # size of the very first convolution
parser.add_argument('--head', default='softmax', choices=['softmax', 'proto']) # proto: few-shot prototypical model B (fewshot.py)
parser.add_argument('--embed-dim', type=int, default=32) # proto only: size of each pixel's embedding
parser.add_argument('--proto-scale', type=float, default=10.0) # proto only: logits = scale x cosine similarity
parser.add_argument('--shots', type=int, default=1) # proto only: support tiles per class in every training step
parser.add_argument('--bank-size', type=int, default=16) # proto only: training tiles per class averaged into the dev/test prototypes
# loss
parser.add_argument('--weight-power', type=float, default=0.5) # cross-entropy class weight = frequency ** -power; 0 = unweighted, 1 = inverse frequency
parser.add_argument('--ce-weight', type=float, default=0.5) # loss = ce_weight x weighted cross-entropy + dice_weight x soft Dice
parser.add_argument('--dice-weight', type=float, default=0.5) # the sweep tunes these as one ratio: ce_weight = 1 - dice_weight
parser.add_argument('--edge-weight', type=float, default=0.3) # boundary-aware loss: weight of a pixel on a label edge (losses.boundary_weights); 1 = off, below 1 = edges count less
parser.add_argument('--edge-sigma', type=float, default=3.0) # how far from an edge, in pixels, the weight takes to come back to 1 (most of the way by 2 sigma)
# data
parser.add_argument('--no-augment', action='store_true') # turn off random rotations, flips and color changes of training tiles
parser.add_argument('--fixed-bg', action='store_true') # model A only: keep the same background tiles every epoch instead of drawing new ones
parser.add_argument('--hard-negatives', type=pathlib.Path) # model A only: hard_negatives_veg.npz from mine_negatives.py
parser.add_argument('--hard-fraction', type=float, default=0.5) # share of each epoch's background tiles drawn from the hard negatives
parser.add_argument('--init-from', type=pathlib.Path) # start from these weights (e.g. another run's best.npz) instead of random ones
# optimization
parser.add_argument('--optimizer', default='adam', choices=['adam', 'sgd'])
parser.add_argument('--lr', type=float, default=1e-3) # peak learning rate, reached after the warmup
parser.add_argument('--warmup-epochs', type=float, default=1.0)
parser.add_argument('--weight-decay', type=float, default=1e-4)
parser.add_argument('--clip-norm', type=float, default=1.0) # gradient clipping, as in the baseline; 0 = off
parser.add_argument('--epochs', type=int, default=75)
parser.add_argument('--batch-size', type=int, default=8)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--log-every', type=int, default=50) # print the train loss every this many batches; 0 = never
parser.add_argument('--max-batches', type=int, default=0) # stop each epoch and dev pass after this many batches, for quick tests; 0 = no limit
parser.add_argument('--max-train-batches', type=int, default=0) # stop each epoch after this many training batches, but score all of dev; 0 = no limit
# --max-train-batches is for the hyperparameter sweep (sweep.py): shorter epochs make a trial cheap, while the full dev split
# keeps its score reliable. The tiles are shuffled every epoch, so each short epoch trains on a different random subset
args = parser.parse_args()

if args.splits is None:
    args.splits = args.data_dir / 'splits.npz'
if args.head == 'proto' and args.model != 'b':
    sys.exit("--head proto is a version of model B; use it with --model b")
log(f"training model {args.model.upper()} ({args.head} head); reading tiles from {args.data_dir} and the split from {args.splits}")
splits = np.load(args.splits)
title = f"model {args.model.upper()}" + (" (few-shot)" if args.head == 'proto' else "")
if args.model == 'a':
    class_names = ['background', 'foreground']
    pixel_counts = splits['train_a_pxs']
    dice_classes = [1] # Dice on foreground only; background Dice is ~1 and says nothing
else:
    class_names = [str(name) for name in splits['b_names']]
    pixel_counts = splits['train_b_pxs']
    dice_classes = list(range(len(class_names)))
num_classes = len(class_names)
class_weights = class_weights_from_counts(pixel_counts, args.weight_power)

def edge_labels(mask):
    # the labels whose edges the boundary-aware loss looks at
    #   model A: trash vs background, so only object outlines are edges
    #   model B: background and every class, so an object's outline counts, and so does the line between two touching classes;
    #            B's own labels can't be used because they don't tell background apart (B never scores it)
    # tire counts as background here, as it does in training
    task = 'a' if args.model == 'a' else 'pipeline'
    labels, _ = make_labels(mask, np.ones(mask.shape, dtype=bool), task, splits)
    return labels

def loss_fn(logits, y, valid, mask):
    # mask is the batch's raw mask values (after augmentation), which the boundary weights are worked out from
    pixel_weights = None
    if args.edge_weight != 1.0:
        pixel_weights = boundary_weights(edge_labels(mask), args.edge_weight, args.edge_sigma)
    return combined_loss(logits, y, valid, class_weights, dice_classes, args.ce_weight, args.dice_weight, pixel_weights)

# save the run's settings; refuse to resume a run whose weights have a different shape
args.run_dir.mkdir(parents=True, exist_ok=True)
config = {}
for key, value in vars(args).items():
    config[key] = str(value) if isinstance(value, pathlib.Path) else value
config['num_classes'] = num_classes
config['class_names'] = class_names
config['class_weights'] = class_weights.tolist()
config_path = args.run_dir / 'config.json'
if config_path.exists():
    old_config = json.loads(config_path.read_text())
    for key in MUST_MATCH_TO_RESUME:
        if old_config.get(key) != config[key]:
            sys.exit(f"{args.run_dir} was started with {key}={old_config.get(key)}, not {config[key]}; use a new --run-dir")
    if old_config.get('epochs') != config['epochs']:
        # allowed, but the cosine schedule is laid out over all epochs, so the learning rate jumps: e.g. a finished 30-epoch run
        # resumed with --epochs 75 goes from its final 1e-5 back up to ~7e-4, which is not the schedule a fresh 75-epoch run follows
        log(f"warning: {args.run_dir} was started with epochs={old_config.get('epochs')}, now {config['epochs']}; "
            f"the learning rate schedule is stretched from here on, so this run will not match a fresh {config['epochs']}-epoch run")
config_path.write_text(json.dumps(config, indent=2))

model = build_model(config, np.random.default_rng(args.seed))
optimizer = build_optimizer(args.optimizer, model, args.lr, args.weight_decay)
reader = TileReader(args.data_dir, splits)

# training tiles; model A draws a new set of background tiles every epoch (see background_tiles below)
if args.model == 'a':
    background_pool = np.concatenate([splits['train_bg'], splits['spare_bg']])
    num_background = len(splits['train_bg'])
    num_train_tiles = len(splits['train_b']) + num_background
else:
    num_train_tiles = len(splits['train_b'])

hard_tiles = None
if args.hard_negatives is not None:
    if args.model != 'a' or args.fixed_bg:
        sys.exit("--hard-negatives is for model A with background drawn fresh each epoch (no --fixed-bg)")
    hard_tiles = np.load(args.hard_negatives)['tiles']
    # mining searched only the background pool, so a hard tile can never be a dev or test tile; check anyway
    pool_set = set()
    for tile in background_pool:
        pool_set.add(tuple(int(x) for x in tile))
    for tile in hard_tiles:
        assert tuple(int(x) for x in tile) in pool_set, f"hard negative {tile} is not in this split's background pool; wrong --splits?"
    assert len(hard_tiles) > 0, f"{args.hard_negatives} has no hard tiles; lower mine_negatives.py --min-pixels"

def background_tiles(epoch):
    # the background tiles model A trains on this epoch
    # as many as the foreground tiles, so each batch is half and half as before, but drawn fresh every epoch from all the
    # background tiles not in dev or test: over the run model A sees many times more kinds of background (roofs, roads,
    # shadows, fields) without longer epochs, which should cut false alarms on a whole held-out site, which is 99.7% background
    # with --hard-negatives, hard_fraction of them are drawn from the mined vegetation tiles instead (hard-negative mining):
    # model A sees the kind of background it gets wrong far more often than the 1-in-N chance of a random draw
    if args.fixed_bg:
        return splits['train_bg']
    rng = np.random.default_rng([args.seed, epoch, 1])
    if hard_tiles is None:
        picks = rng.choice(len(background_pool), size=num_background, replace=False)
        return background_pool[picks]
    num_hard = min(round(args.hard_fraction * num_background), len(hard_tiles))
    hard_picks = hard_tiles[rng.choice(len(hard_tiles), size=num_hard, replace=False)]
    chosen = set()
    for tile in hard_picks:
        chosen.add(tuple(int(x) for x in tile))
    rest = [] # the remaining background tiles, drawn at random as before, skipping the hard tiles already chosen
    for t in rng.permutation(len(background_pool)):
        if len(rest) == num_background - num_hard:
            break
        if tuple(int(x) for x in background_pool[t]) not in chosen:
            rest.append(background_pool[t])
    return np.concatenate([hard_picks, np.array(rest, dtype=hard_picks.dtype).reshape(-1, 3)])

support_sampler = None
if args.head == 'proto':
    from fewshot import SupportSampler, episode_step, compute_bank_prototypes
    support_sampler = SupportSampler(splits, args.shots)
    bank_tiles = support_sampler.bank(args.bank_size, args.seed)

if args.no_augment:
    augmentation = "none"
else:
    augmentation = "random rotation by 0/90/180/270 degrees and mirror (8 orientations); brightness +-20, contrast x0.8-1.2, color balance x0.9-1.1 per channel"
if args.model == 'a':
    train_description = f"train_b ({len(splits['train_b']):,} foreground tiles) + {num_background:,} background tiles " + \
        ("(the same every epoch)" if args.fixed_bg else f"drawn fresh each epoch from {len(background_pool):,}")
    if hard_tiles is not None:
        train_description += f", {round(100 * args.hard_fraction)}% of them from {len(hard_tiles):,} mined vegetation hard negatives ({args.hard_negatives.name})"
else:
    train_description = f"train_b ({len(splits['train_b']):,} foreground tiles)"
if args.model == 'a':
    selection = "trash vs background F1 on dev (tire pixels not scored)"
else:
    selection = "macro F1 on dev's true foreground pixels, over the classes present"
summary = [f"## {title} run: {args.run_dir.name}", ""]
summary.append("| setting | value |")
summary.append("|---|---|")
summary.append(f"| task | {'background vs foreground' if args.model == 'a' else 'class of each foreground pixel'} |")
summary.append(f"| training tiles per epoch | {train_description} |")
summary.append(f"| dev | {len(splits['dev']):,} tiles |")
summary.append(f"| held-out site | {splits['holdout']} (not used in training or model selection) |")
summary.append(f"| architecture | {args.arch}, width {args.width}, depth {args.depth}, {model.num_params():,} weights |")
if args.init_from is not None:
    summary.append(f"| initial weights | {args.init_from} |")
if args.head == 'proto':
    summary.append(f"| head | few-shot prototypical: {args.embed_dim}-dim pixel embeddings, scale {args.proto_scale}, "
                   f"{args.shots} support tile(s) per class per step, test prototypes from up to {args.bank_size} tiles per class ({len(bank_tiles)} tiles) |")
if args.edge_weight == 1.0:
    boundary_description = "no boundary weighting"
else:
    boundary_description = f"both terms boundary-aware: a pixel at distance d from a label edge counts 1 - (1 - {args.edge_weight}) x exp(-d^2 / (2 x {args.edge_sigma}^2))"
summary.append(f"| loss | {args.ce_weight} x class-weighted cross-entropy (weight = pixel frequency ^ -{args.weight_power}) + {args.dice_weight} x soft Dice; {boundary_description} |")
summary.append(f"| optimizer | {args.optimizer}, peak lr {args.lr}, {args.warmup_epochs} warmup epoch(s) then cosine decay to 1%, "
               f"weight decay {args.weight_decay}, gradient clipping at {args.clip_norm} |")
summary.append(f"| batch size, epochs | {args.batch_size}" + (f" + {num_classes * args.shots} support tiles" if args.head == 'proto' else "") + f", {args.epochs} |")
summary.append(f"| augmentation | {augmentation} |")
summary.append(f"| model selection | epoch with the best {selection} |")
summary.append("")
summary.append("| class | training pixels | share of training pixels | cross-entropy weight |")
summary.append("|---|---:|---:|---:|")
for c in range(num_classes):
    summary.append(f"| {class_names[c]} | {int(pixel_counts[c]):,} | {100 * pixel_counts[c] / pixel_counts.sum():.3f}% | {class_weights[c]:.3f} |")
summary.append("")
summary.append("```")
summary.append(str(model))
summary.append("```")
summary = "\n".join(summary) + "\n"
(args.run_dir / 'run_summary.md').write_text(summary)
print(summary, flush=True)
log(f"run directory {args.run_dir}")

num_train_batches = math.ceil(num_train_tiles / args.batch_size)
num_dev_batches = math.ceil(len(splits['dev']) / args.batch_size)
if args.max_batches:
    num_train_batches = min(num_train_batches, args.max_batches)
    num_dev_batches = min(num_dev_batches, args.max_batches)
if args.max_train_batches:
    num_train_batches = min(num_train_batches, args.max_train_batches)

# epochs are numbered from 1, so "epoch 30 of 30" is the last one
start_epoch = 1
best_score = -1.0
last_path = args.run_dir / 'last.npz'
best_path = args.run_dir / 'best.npz'
if args.init_from is not None and not last_path.exists():
    # a warm start: the weights only; the optimizer starts fresh, with the warmup and schedule of this run
    model.load_state_dict(np.load(args.init_from))
    log(f"starting from the weights in {args.init_from}")
if last_path.exists():
    state = np.load(last_path)
    model.load_state_dict(state)
    optimizer.load_state_dict(state)
    start_epoch = int(state['epoch']) + 1
    best_score = float(state['best_score'])
    log(f"resumed from {last_path}: epochs 1 to {start_epoch - 1} already done, best dev score so far {best_score:.4f}")
if start_epoch > args.epochs:
    log(f"all {args.epochs} epochs are already done; pass a larger --epochs to train longer")
else:
    log(f"training epochs {start_epoch} to {args.epochs}, {num_train_batches} batches of {args.batch_size} tiles per epoch, "
        f"then {num_dev_batches} dev batches")

epoch_times = [] # seconds per epoch (training and dev scoring) in this job, for the time-left estimate
for epoch in range(start_epoch, args.epochs + 1):
    rng = np.random.default_rng([args.seed, epoch]) # seeded per epoch, so a resumed run shuffles and augments the same way
    if args.model == 'a':
        tiles = np.concatenate([splits['train_b'], background_tiles(epoch)])
    else:
        tiles = splits['train_b']
    order = rng.permutation(len(tiles))
    log(f"epoch {epoch}/{args.epochs}: training on {len(tiles):,} tiles")
    model.set_training(True)
    start_time = time.time()
    losses = []
    grad_norms = []
    for step in range(1, num_train_batches + 1):
        progress = (epoch - 1 + (step - 1) / num_train_batches) / args.epochs
        optimizer.lr = learning_rate(args.lr, progress, args.warmup_epochs / args.epochs)
        batch_tiles = []
        for t in order[(step - 1) * args.batch_size : step * args.batch_size]:
            batch_tiles.append(tiles[t])
        num_support = 0
        if support_sampler is not None:
            support_tiles = support_sampler.sample(rng)
            batch_tiles = batch_tiles + support_tiles
            num_support = len(support_tiles)
        X, mask, valid = reader.batch(batch_tiles, rng, augment=not args.no_augment)
        y, valid = make_labels(mask, valid, args.model, splits)
        if support_sampler is not None:
            loss, logits = episode_step(model, X, y, valid, num_support, loss_fn, mask)
        else:
            logits = model.forward(X)
            loss, dlogits = loss_fn(logits, y, valid, mask)
            model.backward(dlogits)
        if not np.isfinite(loss):
            raise FloatingPointError(f"loss is {loss} at epoch {epoch}, step {step}; try a lower --lr")
        grad_norms.append(clip_gradients(model, args.clip_norm))
        optimizer.step()
        losses.append(loss)
        if args.log_every and step % args.log_every == 0:
            seconds_per_step = (time.time() - start_time) / step
            time_left = seconds_per_step * (num_train_batches - step)
            log(f"  epoch {epoch}/{args.epochs} step {step}/{num_train_batches} loss {np.mean(losses[-args.log_every:]):.4f} "
                f"lr {optimizer.lr:.2e} gradient norm {np.mean(grad_norms[-args.log_every:]):.2f} "
                f"({seconds_per_step:.2f}s per step, {format_duration(time_left)} left in this epoch)")
    train_time = time.time() - start_time

    if support_sampler is not None:
        log(f"epoch {epoch}/{args.epochs}: computing the dev/test prototypes from {len(bank_tiles)} bank tiles")
        compute_bank_prototypes(model, reader, splits, bank_tiles, args.batch_size)
    log(f"epoch {epoch}/{args.epochs}: training took {format_duration(train_time)}; scoring dev ({num_dev_batches} batches)")
    dev_start_time = time.time()
    model.set_training(False)
    dev_loss, confusion = evaluate_model(model, args.data_dir, splits, splits['dev'], args.model, num_classes, args.batch_size, loss_fn, args.max_batches)
    model.set_training(True)
    dev_time = time.time() - dev_start_time
    score, score_name = dev_score(confusion, args.model)
    class_f1 = per_class_scores(confusion)[2]
    log(f"epoch {epoch}/{args.epochs}: train loss {np.mean(losses):.4f}, dev loss {dev_loss:.4f}, dev {score_name} {score:.4f} "
        f"(dev scoring took {format_duration(dev_time)})")
    print("  dev F1: " + "  ".join(f"{class_names[c]} {class_f1[c]:.3f}" for c in range(num_classes)), flush=True)

    record = {'epoch': epoch, 'train_loss': float(np.mean(losses)), 'train_time_s': round(train_time, 1), 'lr_end': optimizer.lr,
              'grad_norm': float(np.mean(grad_norms)), 'dev_loss': dev_loss, 'dev_score': score, 'dev_score_name': score_name,
              'dev_f1': {}, 'dev_confusion': confusion.tolist()}
    for c in range(num_classes):
        record['dev_f1'][class_names[c]] = float(class_f1[c])
    with open(args.run_dir / 'history.jsonl', 'a') as f:
        f.write(json.dumps(record) + '\n')
    plot_history(args.run_dir, title)

    if score > best_score: # nan never counts as an improvement
        previous = f"{best_score:.4f}" if best_score >= 0 else "none yet" # best_score starts at -1 before the first epoch
        log(f"  new best dev {score_name} ({score:.4f}, was {previous}); saving {best_path.name}, dev_best.md and dev_best_confusion.png")
        best_score = score
        save_npz(best_path, model.state_dict())
        tables = format_scores(f"{title} on dev, best epoch so far ({epoch})", confusion, class_names, skip_background=args.model == 'a') + "\n" + \
            format_confusion(f"{title} dev confusion matrix, epoch {epoch}", confusion, class_names)
        (args.run_dir / 'dev_best.md').write_text(tables)
        plot_confusion(confusion, class_names, f"{title} on dev, epoch {epoch}", args.run_dir / 'dev_best_confusion.png')
    else:
        log(f"  no improvement on the best dev {score_name} ({best_score:.4f})")
    state = model.state_dict()
    state.update(optimizer.state_dict())
    state['epoch'] = np.array(epoch)
    state['best_score'] = np.array(best_score)
    save_npz(last_path, state)

    epoch_times.append(time.time() - start_time)
    epochs_left = args.epochs - epoch
    time_left = np.mean(epoch_times) * epochs_left
    log(f"epoch {epoch}/{args.epochs} done in {format_duration(epoch_times[-1])}; saved {last_path.name}; "
        f"{epochs_left} epochs left, about {format_duration(time_left)}")

reader.close()
log(f"done; best dev score {best_score:.4f}; weights in {best_path}")
if (args.run_dir / 'dev_best.md').exists():
    print()
    print((args.run_dir / 'dev_best.md').read_text())
