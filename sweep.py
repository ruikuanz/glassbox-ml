import argparse
import json
import math
import os
import pathlib
import signal
import subprocess
import sys
import time
import numpy as np
import tpe
from progress import log, format_duration

# Bayesian hyperparameter sweep (TPE, tpe.py) over train.py, the same kind of search the baseline ran with Optuna:
#   python sweep.py run DATA_DIR --splits PREP/splits.npz --model b --sweep-dir SWEEPS/b_Ukunda_July2022
#   python sweep.py summarize SWEEPS/b_Ukunda_July2022
# the reported sweep ran 40 trials on the Ukunda July 2022 fold; its best settings are train.py's defaults
# start as many "run" workers as you like with the same --sweep-dir (slurm/sweep.sbatch, as a job array); they share the
# trials through files in that folder, so no database is needed. Each worker repeats: read the finished trials, ask TPE for
# the next parameters, train with them, record the result, until the sweep has --n-trials trials
#
# what a trial is scored on: the best dev score over its epochs, the number train.py already picks the best epoch by
# (model A: trash vs background F1; model B: macro F1). dev is tiles from the TRAINING sites only, so the held-out site is
# never seen while tuning. (the baseline's leave-one-site-out sweep scored trials on the held-out sites, which tunes on the test set;
# this one doesn't)
#
# a trial is a short version of a real run, so a sweep is affordable on CPUs:
#   --epochs (default 10) instead of 75, with the same warmup and cosine schedule squeezed into those epochs
#   --train-tiles (default 2400) training tiles per epoch instead of all ~12,000 (A) or ~6,000 (B); dev is always scored in full
#   the budget is in tiles, not batches, so a trial with batch size 16 sees as many tiles as one with batch size 4
# and a trial whose dev score falls below the median of earlier trials at the same epoch is stopped early (median pruning)
# the best setting is then trained in full, for every held-out site, with submit_all.sh (summarize prints the command)
#
# files in --sweep-dir:
#   space.json                       the search space, written by the first worker; later workers refuse a different one
#   trial_000/trial.json             parameters, state (running, complete, pruned, failed), score, best-so-far curve
#   trial_000/run/                   train.py's run directory (history.jsonl, best.npz, ...)
#   trial_000/train.log              train.py's output
#   summary.md, sweep.png, best_args.txt    written by "summarize"

# the search space, modelled on the baseline's search space (including its boundary-loss settings),
# translated to this code's settings. Keys are train.py arguments
SEARCH_SPACE = {
    # one decade, 1e-4 to 1e-3: the baseline searched 1e-5 to 1e-3 for a pretrained encoder; from scratch there are no
    # pretrained weights to protect, so the low end moves up. The default 1e-3 sits on the upper edge, so if the best trials
    # pile up there, the sweep can't tell whether a higher rate would be better still
    'lr': {'type': 'float', 'low': 1e-4, 'high': 1e-3, 'log': True},
    'weight-decay': {'type': 'float', 'low': 1e-6, 'high': 1e-3, 'log': True}, # same range as the baseline
    'batch-size': {'type': 'categorical', 'choices': [4, 8, 16]}, # same choices as the baseline
    # one mixing ratio instead of two free weights: with Adam the overall scale of the loss barely matters, so sweeping
    # the cross-entropy and Dice weights separately would spend trials on a direction that changes almost nothing
    'dice-weight': {'type': 'float', 'low': 0.0, 'high': 0.9}, # cross-entropy weight = 1 - dice weight
    'weight-power': {'type': 'float', 'low': 0.0, 'high': 1.0}, # class weight = frequency ** -power: 0 unweighted, 1 inverse frequency
    'edge-weight': {'type': 'float', 'low': 0.1, 'high': 1.0}, # weight of a pixel on a label edge; 1 = no boundary weighting
    'edge-sigma': {'type': 'float', 'low': 1.0, 'high': 6.0}, # pixels over which the weight returns to 1
}
STALE_SECONDS = 3600 # a running trial whose worker hasn't written for an hour was killed (e.g. by slurm's time limit)
POLL_SECONDS = 30 # how often a worker checks its trial's history.jsonl

def write_json(path, data):
    # write to a temporary file and rename, so another worker never reads half a file
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2))
    os.replace(tmp, path)

def load_trials(sweep_dir):
    trials = []
    for path in sorted(sweep_dir.glob('trial_*/trial.json')):
        try:
            trials.append(json.loads(path.read_text()))
        except json.JSONDecodeError: # only possible for a file written by hand; workers write atomically
            continue
    return trials

def is_stale(trial):
    return trial['state'] == 'running' and time.time() - trial['heartbeat'] > STALE_SECONDS

def is_finished(trial):
    return trial['state'] in ('complete', 'pruned', 'failed')

def claim_trial(sweep_dir):
    # the next free trial number; mkdir either creates the folder or fails if another worker just made it, even on a
    # shared cluster file system, so two workers can never get the same number
    number = len(list(sweep_dir.glob('trial_*')))
    while True:
        trial_dir = sweep_dir / f"trial_{number:03d}"
        try:
            trial_dir.mkdir()
            return number, trial_dir
        except FileExistsError:
            number += 1

def train_args(params, epochs, train_tiles):
    # train.py arguments for one trial's parameters
    args = ['--epochs', str(epochs)]
    for name, value in params.items():
        args += [f"--{name}", str(value)]
    args += ['--ce-weight', str(1.0 - params['dice-weight'])]
    args += ['--max-train-batches', str(max(1, train_tiles // params['batch-size']))]
    return args

def read_scores(run_dir):
    # dev score of every epoch so far, from train.py's history.jsonl
    path = run_dir / 'history.jsonl'
    if not path.exists():
        return []
    scores = []
    for line in path.read_text().splitlines():
        if line.strip():
            scores.append(json.loads(line)['dev_score'])
    return scores

def best_so_far(scores):
    curve = []
    best = -math.inf
    for score in scores:
        if score == score: # nan never counts, as in train.py
            best = max(best, score)
        curve.append(best if best > -math.inf else 0.0)
    return curve

def should_prune(curve, others, prune_after, min_trials):
    # median pruning (Golovin et al. 2017, Optuna's MedianPruner): stop a trial whose best dev score so far is below
    # the median of the earlier trials' best scores at the same epoch. Waits prune_after epochs, because the first epochs
    # are mostly warmup and say little about the end, and needs min_trials comparisons for the median to mean anything
    epoch = len(curve)
    if epoch < prune_after:
        return False
    at_epoch = []
    for other in others:
        if len(other['curve']) >= epoch:
            at_epoch.append(other['curve'][epoch - 1])
    if len(at_epoch) < min_trials:
        return False
    return curve[-1] < float(np.median(at_epoch))

def run_trial(args, number, trial_dir, params, extra):
    run_dir = trial_dir / 'run'
    trial = {'number': number, 'params': params, 'state': 'running', 'value': None, 'curve': [],
             'started': time.time(), 'heartbeat': time.time(), 'worker': os.environ.get('SLURM_JOB_ID', str(os.getpid()))}
    write_json(trial_dir / 'trial.json', trial)
    command = [sys.executable, '-u', 'train.py', str(args.data_dir), '--model', args.model, '--splits', str(args.splits),
               '--run-dir', str(run_dir), '--seed', str(args.seed), '--log-every', '0'] + train_args(params, args.epochs, args.train_tiles) + extra
    log(f"trial {number}: " + ", ".join(f"{name} {value:.3g}" if isinstance(value, float) else f"{name} {value}" for name, value in params.items()))
    with open(trial_dir / 'train.log', 'w') as log_file:
        process = subprocess.Popen(command, stdout=log_file, stderr=subprocess.STDOUT, cwd=pathlib.Path(__file__).parent)
        pruned = False
        while process.poll() is None:
            time.sleep(args.poll_seconds)
            curve = best_so_far(read_scores(run_dir))
            if len(curve) > len(trial['curve']): # a new epoch finished: compare it with the other trials
                trial['curve'] = curve
                others = []
                for other in load_trials(args.sweep_dir):
                    if other['number'] != number and other['state'] in ('complete', 'pruned'):
                        others.append(other)
                # never after the last epoch: the trial has already paid for all of its training, so stopping it saves nothing
                if len(curve) < args.epochs and should_prune(curve, others, args.prune_after, args.prune_min_trials):
                    log(f"trial {number}: pruned after epoch {len(curve)} (best dev score {curve[-1]:.4f} is below the median)")
                    process.send_signal(signal.SIGTERM)
                    process.wait()
                    pruned = True
            trial['heartbeat'] = time.time()
            write_json(trial_dir / 'trial.json', trial)
    trial['curve'] = best_so_far(read_scores(run_dir))
    trial['finished'] = time.time()
    if pruned:
        trial['state'] = 'pruned'
        trial['value'] = trial['curve'][-1]
    elif process.returncode == 0:
        trial['state'] = 'complete'
        trial['value'] = trial['curve'][-1] if trial['curve'] else 0.0
    else:
        # usually a loss that went to nan or inf (train.py stops with an error): these parameters diverge, which TPE
        # should learn to avoid, so the trial stays in the sweep as a failure rather than being dropped
        trial['state'] = 'failed'
        trial['value'] = None
        log(f"trial {number}: train.py failed (exit code {process.returncode}); see {trial_dir / 'train.log'}")
    for name in ['last.npz', 'last.npz.tmp']: # resuming a trial is never needed; best.npz is kept
        if (run_dir / name).exists():
            (run_dir / name).unlink()
    write_json(trial_dir / 'trial.json', trial)
    hours = (trial['finished'] - trial['started']) / 3600
    value = 'none' if trial['value'] is None else f"{trial['value']:.4f}"
    log(f"trial {number}: {trial['state']}, best dev score {value}, {len(trial['curve'])} epochs, {hours:.1f} h")
    return trial

def run_worker(args, extra):
    args.sweep_dir.mkdir(parents=True, exist_ok=True)
    space_path = args.sweep_dir / 'space.json'
    settings = {'space': SEARCH_SPACE, 'model': args.model, 'splits': str(args.splits), 'epochs': args.epochs,
                'train_tiles': args.train_tiles, 'n_startup': args.n_startup, 'seed': args.seed, 'extra': extra}
    if space_path.exists():
        old = json.loads(space_path.read_text())
        if old != json.loads(json.dumps(settings)):
            sys.exit(f"{space_path} has different settings from this worker's; use a new --sweep-dir")
    else:
        write_json(space_path, settings)
    start = time.time()
    while True:
        trials = load_trials(args.sweep_dir)
        counted = []
        for trial in trials:
            if not is_stale(trial):
                counted.append(trial)
        if len(counted) >= args.n_trials:
            log(f"the sweep has its {args.n_trials} trials; this worker stops")
            break
        # don't start a trial this job can't finish: one that slurm kills halfway is wasted
        durations = []
        for trial in trials:
            if trial['state'] == 'complete':
                durations.append(trial['finished'] - trial['started'])
        if args.hours and durations:
            if (time.time() - start + float(np.median(durations))) / 3600 > args.hours:
                log(f"not enough time left in this job for another trial (a trial takes ~{format_duration(np.median(durations))})")
                break
        finished = []
        for trial in trials:
            if is_finished(trial):
                finished.append(trial)
        number, trial_dir = claim_trial(args.sweep_dir)
        rng = np.random.default_rng([args.seed, number])
        params = tpe.suggest(SEARCH_SPACE, finished, rng, args.n_startup)
        how = "random (startup)" if len(finished) < args.n_startup else f"TPE from {len(finished)} finished trials"
        log(f"trial {number}: parameters {how}")
        run_trial(args, number, trial_dir, params, extra)

def summarize(sweep_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    settings = json.loads((sweep_dir / 'space.json').read_text())
    space = settings['space']
    trials = load_trials(sweep_dir)
    trials.sort(key=lambda trial: trial['number'])
    scored = []
    for trial in trials:
        if trial['state'] in ('complete', 'pruned') and trial['value'] is not None:
            scored.append(trial)
    complete = [trial for trial in scored if trial['state'] == 'complete']
    assert len(complete) > 0, f"no complete trials in {sweep_dir} yet"
    best = max(complete, key=lambda trial: trial['value']) # a pruned trial stopped early, so it can't be the pick
    names = list(space)
    counts = {}
    for trial in trials:
        state = 'stale' if is_stale(trial) else trial['state']
        counts[state] = counts.get(state, 0) + 1
    hours = 0.0
    for trial in trials:
        hours += (trial.get('finished', trial['heartbeat']) - trial['started']) / 3600

    lines = [f"# Hyperparameter sweep: {sweep_dir.name}", ""]
    lines.append(f"model {settings['model'].upper()}, splits {settings['splits']}; each trial {settings['epochs']} epochs of "
                 f"{settings['train_tiles']:,} training tiles, scored on the full dev split (training sites only)")
    lines.append(f"trials: " + ", ".join(f"{count} {state}" for state, count in sorted(counts.items())) +
                 f"; {hours:.0f} trial-hours in total")
    lines.append("")
    lines.append(f"best: trial {best['number']}, dev score {best['value']:.4f}")
    lines.append("")
    lines.append("| trial | state | dev score | epochs | " + " | ".join(names) + " |")
    lines.append("|---:|---|---:|---:|" + "---:|" * len(names))
    ranked = sorted(trials, key=lambda trial: -1 if trial['value'] is None else trial['value'], reverse=True)
    for trial in ranked:
        value = '-' if trial['value'] is None else f"{trial['value']:.4f}"
        cells = []
        for name in names:
            v = trial['params'][name]
            cells.append(f"{v:.3g}" if isinstance(v, float) else str(v))
        lines.append(f"| {trial['number']} | {trial['state']} | {value} | {len(trial['curve'])} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (sweep_dir / 'summary.md').write_text(text)
    print(text)

    # the flags for the full runs; the epochs and per-epoch tile cap of the trials are left out on purpose
    flags = []
    for name in names:
        flags += [f"--{name}", f"{best['params'][name]:.4g}" if isinstance(best['params'][name], float) else str(best['params'][name])]
    flags += ['--ce-weight', f"{1.0 - best['params']['dice-weight']:.4g}"]
    flag_text = " ".join(flags)
    (sweep_dir / 'best_args.txt').write_text(flag_text + "\n")
    print(f"best settings, for the full runs on every held-out site:")
    print(f"  TAG=tuned TRAIN_ARGS=\"{flag_text}\" bash slurm/submit_all.sh <held-out images>")

    # figure for the report: dev score of every trial in order, with the best so far; then each parameter against the score
    num_panels = 1 + len(names)
    columns = 4
    rows = math.ceil(num_panels / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 2.6 * rows), layout='constrained', squeeze=False)
    axes = axes.ravel()
    ax = axes[0]
    for state, marker, color in [('complete', 'o', '0.2'), ('pruned', 'x', '0.6')]:
        xs = [trial['number'] for trial in scored if trial['state'] == state]
        ys = [trial['value'] for trial in scored if trial['state'] == state]
        ax.scatter(xs, ys, marker=marker, color=color, s=18, label=state)
    running_best = []
    best_value = -math.inf
    for trial in scored:
        if trial['state'] == 'complete':
            best_value = max(best_value, trial['value'])
        running_best.append(best_value if best_value > -math.inf else np.nan)
    ax.step([trial['number'] for trial in scored], running_best, where='post', color='0.2', lw=1)
    ax.axvline(settings['n_startup'] - 0.5, color='0.6', ls='--', lw=1) # left of it: random startup trials
    ax.set_xlabel('trial')
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylabel('best dev score')
    ax.legend(frameon=False, fontsize=8)
    for panel, name in enumerate(names, start=1):
        ax = axes[panel]
        spec = space[name]
        for state, marker, color in [('complete', 'o', '0.2'), ('pruned', 'x', '0.6')]: # pruned scores are from fewer epochs
            xs = [trial['params'][name] for trial in scored if trial['state'] == state]
            ys = [trial['value'] for trial in scored if trial['state'] == state]
            if spec['type'] == 'categorical':
                xs = [spec['choices'].index(x) for x in xs]
            ax.scatter(xs, ys, marker=marker, color=color, s=14)
        if spec['type'] == 'categorical':
            ax.set_xticks(range(len(spec['choices'])), [str(c) for c in spec['choices']])
        elif spec.get('log', False):
            ax.set_xscale('log')
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()) # labels on every minor tick overlap
        ax.scatter([best['params'][name] if spec['type'] != 'categorical' else spec['choices'].index(best['params'][name])],
                   [best['value']], color='C3', s=30, zorder=3)
        ax.set_xlabel(name)
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes[num_panels:]:
        ax.set_visible(False)
    fig.savefig(sweep_dir / 'sweep.png', dpi=150)
    log(f"wrote summary.md, best_args.txt and sweep.png to {sweep_dir}")

parser = argparse.ArgumentParser()
commands = parser.add_subparsers(dest='command', required=True)
run_parser = commands.add_parser('run') # one worker; start several with the same --sweep-dir
run_parser.add_argument('data_dir', type=pathlib.Path) # directory with images/ and masks/
run_parser.add_argument('--splits', type=pathlib.Path, required=True) # splits.npz of one held-out site (preprocessing.py)
run_parser.add_argument('--model', required=True, choices=['a', 'b'])
run_parser.add_argument('--sweep-dir', type=pathlib.Path, required=True)
run_parser.add_argument('--n-trials', type=int, default=40) # total over all workers
run_parser.add_argument('--n-startup', type=int, default=tpe.N_STARTUP) # random trials before TPE takes over
run_parser.add_argument('--epochs', type=int, default=10) # per trial
run_parser.add_argument('--train-tiles', type=int, default=2400) # training tiles per epoch per trial
run_parser.add_argument('--prune-after', type=int, default=3) # epochs before a trial can be pruned
run_parser.add_argument('--prune-min-trials', type=int, default=5) # earlier trials needed at that epoch before pruning
run_parser.add_argument('--hours', type=float, default=0) # this worker's time budget; it won't start a trial it can't finish; 0 = none
run_parser.add_argument('--poll-seconds', type=float, default=POLL_SECONDS) # shorter in tests
run_parser.add_argument('--seed', type=int, default=42) # the same training seed for every trial, so trials differ only in their parameters
summary_parser = commands.add_parser('summarize')
summary_parser.add_argument('sweep_dir', type=pathlib.Path)
args, extra = parser.parse_known_args() # anything else (e.g. --arch tiny for tests) goes to every train.py call unchanged

if args.command == 'run':
    run_worker(args, extra)
else:
    if extra:
        sys.exit(f"unknown arguments {extra}")
    summarize(args.sweep_dir)
