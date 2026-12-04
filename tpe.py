import math
import numpy as np

# Tree-structured Parzen Estimator (TPE; Bergstra et al. 2011), the Bayesian optimizer behind Optuna's default sampler,
# which the baseline's sweep uses. Written out here so the sweep is as open as the rest of the code; sweep.py calls suggest()
#
# the idea: random search wastes most trials in bad regions. TPE splits the finished trials into the few best ("good")
# and the rest ("bad"), fits a smooth density to the parameter values of each group, l(x) for good and g(x) for bad,
# and proposes the value where l(x) / g(x) is largest: likely under the good trials and unlikely under the bad ones.
# Bergstra et al. show this ratio is what maximizes the expected improvement over the best score so far.
#
# like Optuna's default (multivariate=False), every parameter is handled on its own: the densities are 1-D and the
# ratios are maximized one parameter at a time. That ignores interactions (a high learning rate may only work with
# strong clipping), but needs far fewer trials to fit, and a sweep of a few dozen trials has few to spare
#
# a search space maps a parameter name to one of
#   {'type': 'float', 'low': 1e-4, 'high': 3e-3, 'log': True}    log=True searches the exponent evenly (for learning rates)
#   {'type': 'int', 'low': 1, 'high': 8}                         searched like a float, then rounded
#   {'type': 'categorical', 'choices': [4, 8, 16]}
# a finished trial is a dict with 'params' (name -> value) and 'value' (higher is better; None for a trial that failed)

N_STARTUP = 10 # the first trials are drawn at random: with fewer, the "good" group is one or two points and l(x) is noise
N_CANDIDATES = 24 # values drawn from l(x) per parameter, of which the one with the best l(x) / g(x) is kept (Optuna's default)
PRIOR_WEIGHT = 1.0 # weight of one wide extra component in every density, so no region of the space ever gets zero density

def good_count(n):
    # how many finished trials count as good: the best 10%, at least 1, at most 25 (Optuna's default gamma)
    return min(max(1, math.ceil(0.1 * n)), 25)

def split_trials(finished):
    # good: the best-scoring trials; bad: everything else, including failed trials (value None), so the optimizer
    # learns to avoid settings that diverge instead of forgetting them
    scored = []
    failed = []
    for trial in finished:
        if trial['value'] is None:
            failed.append(trial)
        else:
            scored.append(trial)
    scored.sort(key=lambda trial: trial['value'], reverse=True)
    n_good = min(good_count(len(finished)), len(scored))
    return scored[:n_good], scored[n_good:] + failed

def to_internal(value, spec):
    # floats with log=True are searched in log space, so 1e-4 to 1e-3 gets as much room as 1e-3 to 1e-2
    if spec.get('log', False):
        return math.log(value)
    return float(value)

def from_internal(u, spec):
    if spec.get('log', False):
        value = math.exp(u)
    else:
        value = u
    value = min(max(value, spec['low']), spec['high']) # exp(log(x)) can land a hair outside the bounds
    if spec['type'] == 'int':
        return int(round(value))
    return value

def internal_bounds(spec):
    return to_internal(spec['low'], spec), to_internal(spec['high'], spec)

def normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

class Parzen:
    # a mixture of normal distributions, one centered on each observed value plus one wide prior component,
    # truncated to the search range [low, high] (in internal units)

    def __init__(self, observed, low, high):
        width = high - low
        self.low = low
        self.high = high
        self.mus = list(observed) + [0.5 * (low + high)] # the prior component sits in the middle of the range
        self.weights = [1.0] * len(observed) + [PRIOR_WEIGHT]
        # bandwidth of each component: the larger of the gaps to its left and right neighbours (the range's ends count
        # as neighbours), so components are narrow where observations crowd together and wide where they are sparse
        order = sorted(range(len(observed)), key=lambda k: observed[k])
        sigmas = [0.0] * len(observed)
        for rank in range(len(order)):
            k = order[rank]
            left = observed[order[rank - 1]] if rank > 0 else low
            right = observed[order[rank + 1]] if rank + 1 < len(order) else high
            sigmas[k] = max(observed[k] - left, right - observed[k])
        # clip as Optuna does: never wider than the range, and never so narrow that one lucky trial becomes a spike
        smallest = width / min(100.0, 1.0 + len(self.mus))
        for k in range(len(sigmas)):
            sigmas[k] = min(max(sigmas[k], smallest), width)
        self.sigmas = sigmas + [width] # the prior component is as wide as the range
        total = sum(self.weights)
        self.weights = [w / total for w in self.weights]
        # share of each component's mass inside [low, high]; dividing by it makes each truncated component integrate to 1
        self.mass = []
        for mu, sigma in zip(self.mus, self.sigmas):
            self.mass.append(normal_cdf((high - mu) / sigma) - normal_cdf((low - mu) / sigma))

    def sample(self, rng):
        k = rng.choice(len(self.mus), p=self.weights)
        # rejection sampling from the truncated normal: every center is inside the range and no sigma is wider than it,
        # so at least ~1 in 3 draws lands inside; after 100 misses, fall back to the nearest bound
        for _ in range(100):
            u = rng.normal(self.mus[k], self.sigmas[k])
            if self.low <= u <= self.high:
                return u
        return min(max(u, self.low), self.high)

    def log_pdf(self, u):
        density = 0.0
        for w, mu, sigma, mass in zip(self.weights, self.mus, self.sigmas, self.mass):
            z = (u - mu) / sigma
            density += w * math.exp(-0.5 * z * z) / (sigma * math.sqrt(2 * math.pi) * max(mass, 1e-12))
        return math.log(max(density, 1e-300))

def categorical_probs(observed, choices):
    # how often each choice was used, plus PRIOR_WEIGHT spread evenly over the choices, so an untried choice keeps some chance
    counts = np.full(len(choices), PRIOR_WEIGHT / len(choices))
    for value in observed:
        counts[choices.index(value)] += 1
    return counts / counts.sum()

def sample_prior(spec, rng):
    # one uniformly random value: what the first N_STARTUP trials use (log-uniform for log=True)
    if spec['type'] == 'categorical':
        return spec['choices'][rng.integers(len(spec['choices']))]
    low, high = internal_bounds(spec)
    return from_internal(rng.uniform(low, high), spec)

def suggest_one(spec, good_values, bad_values, rng):
    # the value of one parameter with the largest l(x) / g(x) among N_CANDIDATES draws from l(x)
    if spec['type'] == 'categorical':
        choices = list(spec['choices'])
        l = categorical_probs(good_values, choices)
        g = categorical_probs(bad_values, choices)
        candidates = rng.choice(len(choices), size=N_CANDIDATES, p=l)
        best = max(candidates, key=lambda c: math.log(l[c]) - math.log(g[c]))
        return choices[best]
    low, high = internal_bounds(spec)
    l = Parzen([to_internal(v, spec) for v in good_values], low, high)
    g = Parzen([to_internal(v, spec) for v in bad_values], low, high)
    best_u = None
    best_score = -math.inf
    for _ in range(N_CANDIDATES):
        u = l.sample(rng)
        score = l.log_pdf(u) - g.log_pdf(u)
        if score > best_score:
            best_u = u
            best_score = score
    return from_internal(best_u, spec)

def suggest(space, finished, rng, n_startup=N_STARTUP):
    # the parameters of the next trial, given the trials finished so far
    params = {}
    if len(finished) < n_startup:
        for name, spec in space.items():
            params[name] = sample_prior(spec, rng)
        return params
    good, bad = split_trials(finished)
    for name, spec in space.items():
        good_values = [trial['params'][name] for trial in good]
        bad_values = [trial['params'][name] for trial in bad]
        params[name] = suggest_one(spec, good_values, bad_values, rng)
    return params
