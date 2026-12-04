import json
import math
import pathlib
import subprocess
import sys
import tempfile
import numpy as np
import tpe
from tests.test_pipeline import make_fake_dataset, run

# checks the TPE sampler on functions with a known best point, and runs a small sweep end to end on the fake orthomosaics;
# run from the repo root:
#   python -m tests.test_sweep

SPACE = {
    'lr': {'type': 'float', 'low': 1e-5, 'high': 1e-1, 'log': True},
    'x': {'type': 'float', 'low': -5.0, 'high': 5.0},
    'k': {'type': 'int', 'low': 1, 'high': 8},
    'batch': {'type': 'categorical', 'choices': [4, 8, 16]},
}

def toy_score(params):
    # best at lr = 1e-3, x = 1, k = 6, batch = 8; a smooth bowl in log(lr) and x, like a real sweep's landscape
    score = -(math.log10(params['lr']) + 3) ** 2 - 0.5 * (params['x'] - 1) ** 2 - 0.2 * abs(params['k'] - 6)
    if params['batch'] != 8:
        score -= 1.0
    return score

def search(n_trials, seed, n_startup):
    # best score after n_trials; n_startup >= n_trials makes it plain random search
    rng = np.random.default_rng(seed)
    finished = []
    for number in range(n_trials):
        params = tpe.suggest(SPACE, finished, rng, n_startup)
        finished.append({'params': params, 'value': toy_score(params)})
    return max(trial['value'] for trial in finished), finished

def test_samples_stay_in_bounds_and_types():
    rng = np.random.default_rng(0)
    finished = []
    for number in range(40):
        params = tpe.suggest(SPACE, finished, rng)
        assert SPACE['lr']['low'] <= params['lr'] <= SPACE['lr']['high']
        assert -5.0 <= params['x'] <= 5.0
        assert isinstance(params['k'], int) and 1 <= params['k'] <= 8
        assert params['batch'] in [4, 8, 16]
        json.dumps(params) # trial.json must be able to hold them
        value = None if number % 7 == 3 else toy_score(params) # some trials fail, as diverging runs do
        finished.append({'params': params, 'value': value})

def test_log_scale_startup_is_log_uniform():
    # random startup trials should spread lr evenly over its exponent, not crowd near the top of the range
    rng = np.random.default_rng(1)
    exponents = [math.log10(tpe.sample_prior(SPACE['lr'], rng)) for _ in range(4000)]
    assert abs(np.mean(exponents) - (-3)) < 0.1, np.mean(exponents)
    assert abs(np.mean(np.array(exponents) < -4) - 0.25) < 0.03 # a quarter of the exponent range lies below -4

def test_tpe_beats_random_search():
    # with the same 40 trials, TPE should find a better point than random search on most seeds
    tpe_wins = 0
    tpe_best = []
    random_best = []
    for seed in range(12):
        best_tpe, _ = search(40, seed, n_startup=10)
        best_random, _ = search(40, seed, n_startup=1000)
        tpe_best.append(best_tpe)
        random_best.append(best_random)
        tpe_wins += best_tpe > best_random
    print(f"  toy problem, 40 trials: TPE median best {np.median(tpe_best):.3f}, random {np.median(random_best):.3f}, TPE better on {tpe_wins}/12 seeds")
    assert tpe_wins >= 9, (tpe_best, random_best)

def test_tpe_concentrates_near_the_best_point():
    # after its random startup, TPE's proposals should sit closer to lr = 1e-3 and batch = 8 than random ones do
    _, finished = search(60, 3, n_startup=10)
    late = finished[30:]
    lr_error = np.median([abs(math.log10(t['params']['lr']) + 3) for t in late])
    batch_share = np.mean([t['params']['batch'] == 8 for t in late])
    assert lr_error < 0.6, lr_error # random search: median |log10 error| is ~1.5
    assert batch_share > 0.6, batch_share # random search: 1/3

def test_sweep_end_to_end():
    # a 6-trial sweep with two workers at once on the fake orthomosaics, then summarize
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        data_dir = pathlib.Path(tmp) / 'data'
        data_dir.mkdir()
        make_fake_dataset(data_dir, rng)
        prep_dir = pathlib.Path(tmp) / 'prep'
        run(['preprocessing.py', str(data_dir), '--holdout', 'site3_image.tif', '--out-dir', str(prep_dir)])
        sweep_dir = pathlib.Path(tmp) / 'sweep'
        worker = ['sweep.py', 'run', str(data_dir), '--splits', str(prep_dir / 'splits.npz'), '--model', 'b',
                  '--sweep-dir', str(sweep_dir), '--n-trials', '6', '--n-startup', '3', '--epochs', '4', '--train-tiles', '16',
                  '--prune-after', '2', '--prune-min-trials', '2', '--poll-seconds', '0.2',
                  '--arch', 'unet', '--width', '4', '--depth', '2', '--max-batches', '3'] # the last four go to train.py
        repo = pathlib.Path(__file__).resolve().parent.parent
        second = subprocess.Popen([sys.executable] + worker, cwd=repo, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        run(worker)
        assert second.wait() == 0, "the second worker failed"
        trials = [json.loads(path.read_text()) for path in sorted(sweep_dir.glob('trial_*/trial.json'))]
        assert len(trials) in (6, 7), f"{len(trials)} trials" # two workers can each start the last one
        numbers = [trial['number'] for trial in trials]
        assert len(set(numbers)) == len(numbers), "two workers claimed the same trial"
        for trial in trials:
            assert trial['state'] in ('complete', 'pruned'), f"trial {trial['number']} is {trial['state']}; see its train.log"
            config = json.loads((sweep_dir / f"trial_{trial['number']:03d}" / 'run' / 'config.json').read_text())
            assert math.isclose(config['lr'], trial['params']['lr']), "train.py did not get the trial's learning rate"
            assert config['batch_size'] == trial['params']['batch-size']
            assert math.isclose(config['ce_weight'], 1 - trial['params']['dice-weight'])
            assert config['max_train_batches'] == max(1, 16 // trial['params']['batch-size'])
            if trial['state'] == 'complete':
                assert len(trial['curve']) == 4
        output = run(['sweep.py', 'summarize', str(sweep_dir)])
        assert 'TAG=tuned' in output
        for name in ['summary.md', 'best_args.txt', 'sweep.png']:
            assert (sweep_dir / name).exists(), f"summarize did not write {name}"

if __name__ == '__main__':
    tests = []
    for name in sorted(globals()):
        if name.startswith('test_'):
            tests.append(name)
    for name in tests:
        print(name, flush=True)
        globals()[name]()
    print(f"all {len(tests)} sweep tests passed")
