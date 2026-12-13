"""Two-step tabular Q-learning smoke experiment. No real process recipes."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from .physics import aerial, develop, etch_proxy, metrics

from .contracts import DOSES, BIASES
from .sampling import sample_components

def sample(seed):
    family, t, focus, drift = sample_components(seed)
    return family, t, aerial(t, focus), drift

class Episode:
    """Finite-horizon environment; hidden focus and dose drift; coarse metrology."""
    def __init__(self, seed):
        self.family, self.target, self.intensity, self.drift = sample(seed)
        self.stage = 0

    def observe(self):
        if self.stage == 0:
            return (0, self.family)
        if self.stage == 1:
            ratio = self.opening.sum() / self.target.sum()
            return (1, self.family, self.exposure, int(np.digitize(ratio, [.65, .85, .95, 1.05, 1.15, 1.35])))
        raise RuntimeError('Episode already terminal')

    def step(self, action):
        if self.stage == 0:
            if not 0 <= action < len(DOSES): raise ValueError('Invalid exposure action')
            self.exposure = action
            self.opening = develop(self.intensity, DOSES[action] * self.drift)
            self.stage = 1
            return self.observe(), 0., False
        if self.stage == 1:
            if not 0 <= action < len(BIASES): raise ValueError('Invalid etch action')
            self.final = etch_proxy(self.opening, BIASES[action])
            self.stage = 2
            return None, metrics(self.target, self.final)['iou'], True
        raise RuntimeError('Episode already terminal')

def rollout(seed, choose):
    ep = Episode(seed)
    s, _, _ = ep.step(choose(ep.observe()))
    _, reward, _ = ep.step(choose(s))
    return reward

def train(seed, episodes):
    rng = np.random.default_rng(seed)
    q = defaultdict(lambda: None)
    def values(s):
        if q[s] is None:
            q[s] = np.zeros(len(DOSES) if s[0] == 0 else len(BIASES))
        return q[s]
    for i in range(episodes):
        env = Episode(int(rng.integers(0, 1000)))
        s = env.observe()
        eps = max(.1, 1 - i / max(episodes * .8, 1))
        for _ in range(2):
            v = values(s)
            a = int(rng.integers(len(v))) if rng.random() < eps else int(rng.choice(np.flatnonzero(v == v.max())))
            ns, r, done = env.step(a)
            v[a] += .12 * (r + (0 if done else values(ns).max()) - v[a])
            s = ns
    return lambda s: int(np.argmax(values(s))) if s in q else (2 if s[0] == 0 else 1)

def benchmark(episodes=2000):
    train_set = range(1000)
    heldout = range(10000, 10200)
    # Choose strongest fixed recipe on a separate subset of training seeds.
    fixed_fit = [(float(np.mean([rollout(s, lambda st: a if st[0] == 0 else b) for s in range(100)])), a, b)
                 for a in range(len(DOSES)) for b in range(len(BIASES))]
    _, a, b = max(fixed_fit)
    policies = {'nominal': lambda s: 2 if s[0] == 0 else 1,
                'tuned_fixed': lambda s: a if s[0] == 0 else b,
                'area_feedback': lambda s: a if s[0] == 0 else (2 if s[3] < 2 else 0 if s[3] > 3 else 1)}
    rng = np.random.default_rng(42)
    policies['random'] = lambda s: int(rng.integers(len(DOSES) if s[0] == 0 else len(BIASES)))
    for seed in (11, 22, 33):
        policies[f'q_learning_{seed}'] = train(seed, episodes)
    results = {}
    for name, policy in policies.items():
        v = np.array([rollout(s, policy) for s in heldout])
        results[name] = {'mean_iou': float(v.mean()), 'p05_iou': float(np.quantile(v, .05)), 'n': len(v)}
    return {'model': 'uncalibrated coherent imaging + threshold + lateral etch proxy',
            'train_seed_range': [min(train_set), max(train_set)], 'test_seed_range': [10000, 10199],
            'episodes_per_q_seed': episodes, 'fixed_recipe_tuned_on_first_100_training_seeds': {'relative_dose': DOSES[a], 'bias_px': BIASES[b]},
            'results': results, 'caution': 'Smoke test on synthetic layouts; not a physical process result or scientific comparison at equal compute budgets.'}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episodes', type=int, default=2000)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    if args.episodes < 1: p.error('episodes must be positive')
    result = json.dumps(benchmark(args.episodes), indent=2)
    if args.output: args.output.write_text(result + '\n')
    print(result)

if __name__ == '__main__': main()
