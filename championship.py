"""make native; OMP_NUM_THREADS=1 uv run --group search championship.py fit
Then run the same command with publish and probe. Never uses the final test split.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import islice, product
import json
import os
from pathlib import Path

import numpy as np
import torch

import governor as gov
import raw_sender as raw
from frontier import fastest
from optimizer_study import CAR, LOCAL, PENALTY, PER_GENERATION, POPULATION, PROFILE, policy, population, search
from reliability import roads
from speed_study import DISTANCE_REPORT, dump
from straight_probe import race as hairpins
from train import Batch, FINISHED, TICKS_PER_SECOND, TRAIN_SEEDS, positive

WORK = Path('build/championship')
COSTS = (60, 600, 6000, 60000)  # total seconds charged for a DNF, not added to elapsed time
ARMS = ('solo', 'bit')
GENERATIONS = 32
SCREEN = DISTANCE_REPORT + 2**16
SELECT, REPORT = SCREEN + 2**16, SCREEN + 2**17
N_SCREEN, N_SELECT, N_REPORT = 256, 8192, 16384


def sender():
    # Reuse exactly the previously selected XY navigator. Neither its eight local
    # weights nor either of its learned pedal responses come along for the ride.
    old = json.loads(Path('runs/speed-study.json').read_text())
    xs = [p['validation'] for p in old['points'] if p['arm'] == 'xy']
    return fastest(xs, old['floor'], old['validationRoads'])['weights'][10:]


def pack(z, *, local, navigator):
    # All eight local parameters can change. The two conditional offsets can
    # move farther per mutation because each affects only one delivered symbol.
    if navigator is None:
        return (local + z).astype(np.float32)
    weights = np.empty((*z.shape[:-1], 13), np.float32)
    weights[..., :8] = local + z[..., :8]
    weights[..., 8:10] = 10*z[..., 8:10]
    weights[..., 10:] = navigator
    return weights


def total_ticks(results, cost):
    # Ignore the simulator's shaped reward. All failed stages, including early
    # crashes and timeouts, get the same score. Sum exactly before ranking.
    return np.where(results[..., 0] == FINISHED, results[..., 1],
                    cost*TICKS_PER_SECOND).sum(axis=-1, dtype=np.int64)


def rank(results, cost):
    return np.argsort(total_ticks(results, cost), kind='stable')


def runner(arm):
    if arm == 'solo':
        return LOCAL, population
    return raw.RADIO, partial(raw.population, arm='xy' if arm == 'bit' else arm)


def race(arm, points, seeds):
    channel, run = runner(arm)
    weights = np.array([p['weights'] for p in points], dtype=np.float32)
    results = np.empty((len(points), len(seeds), 3), dtype=np.float32)
    with Batch(1, channel, PENALTY, car=CAR, road_profile=PROFILE) as env:
        ticks = run(env, weights, seeds, len(points)*len(seeds)*60*TICKS_PER_SECOND, results)
        assert ticks > 0
    return results


def summary(result, cost):
    done = result[:, 0] == FINISHED
    return dict(misses=int((~done).sum()),
                seconds=float(result[done, 1].mean(dtype=np.float64)/TICKS_PER_SECOND) if done.any() else None,
                score=float(total_ticks(result, cost)/(len(result)*TICKS_PER_SECOND)))


def snapshots(channel, run, encode, start, sigma, key, cost):
    # Identical road sequence across costs and arms. Match the number of races,
    # not ticks: crashing early must never buy another optimizer update.
    rng = np.random.default_rng(key)

    def draw():
        return rng.integers(*TRAIN_SEEDS, PER_GENERATION, dtype=np.uint32)

    budget = GENERATIONS*POPULATION*PER_GENERATION*60*TICKS_PER_SECOND
    history = search(start, channel, key, draw, partial(rank, cost=cost), bends_only=False,
                     budget=budget, sigma=sigma, encode=encode, run=run, every_generation=True)
    points = []
    try:
        for ticks, generation, mean, winner in islice(history, GENERATIONS):
            if generation % 4 == 0:
                for name, w in [('mean', mean), ('winner', winner)]:
                    points.append(dict(generation=generation, source=name, weights=w))
    finally:
        history.close()
    assert generation == GENERATIONS
    return points, ticks


def fit(job):
    arm, seed, cost, parent, navigator = job
    channel, run = runner(arm)
    encode = partial(pack, local=np.array(parent), navigator=navigator if arm == 'bit' else None)
    start = np.zeros(10 if arm == 'bit' else 8)
    points, ticks = snapshots(channel, run, encode, start, .06, 3000000 + seed, cost)
    scores = race(arm, points, roads(SCREEN, N_SCREEN))
    i = rank(scores, cost)[0]
    point = dict(**points[i], trainedCost=cost, trainingTicks=ticks, screen=summary(scores[i], cost))
    print(f'{arm} s{seed} DNF {cost}: {point["screen"]["misses"]} misses, '
          f'{point["screen"]["score"]:.3f}s screening score', flush=True)
    return point


def select(job):
    arm, seed, points = job
    results = race(arm, points, roads(SELECT, N_SELECT))
    # Same candidate pool for every risk preference, including the unchanged
    # starting policy. Never discard an option based on a reliability cutoff.
    choices = []
    for cost in COSTS:
        index = int(rank(results, cost)[0])
        choices.append(dict(cost=cost, index=index, validation=summary(results[index], cost)))
    return dict(arm=arm, seed=seed, candidates=points, choices=choices)


def lock(pool):
    WORK.mkdir(parents=True, exist_ok=True)
    parents, navigator = gov.sources(), sender()
    keys = list(product(parents, ARMS))
    jobs = [(arm, seed, c, parents[seed], navigator) for c in COSTS for seed, arm in keys]
    trained = list(pool.map(fit, jobs))
    pools = []
    for j, (seed, arm) in enumerate(keys):
        original = parents[seed] + ([0., 0.] + navigator if arm == 'bit' else [])
        candidates = [dict(weights=original, source='parent')] + trained[j::len(keys)]
        pools.append((arm, seed, candidates))
    selections = list(pool.map(select, pools))
    dump(WORK/'locked.json', dict(navigator=navigator, costs=COSTS, arms=selections,
                                  generations=GENERATIONS, population=POPULATION,
                                  stagesPerGeneration=PER_GENERATION, screen=SCREEN, screenSize=N_SCREEN,
                                  select=SELECT, validationSize=N_SELECT, car=CAR, profile=PROFILE))
    print('Locked all championship choices on validation only.', flush=True)


def evaluate(pair):
    solo, bit = pair
    assert solo['arm'] == 'solo' and bit['arm'] == 'bit' and solo['seed'] == bit['seed']
    seeds = roads(REPORT, N_REPORT)

    def replay(arm):
        indices = sorted({p['index'] for p in arm['choices']})
        results = race(arm['arm'], [arm['candidates'][i] for i in indices], seeds)
        return dict(zip(indices, results))

    a, b = replay(solo), replay(bit)
    rows = []
    for s, t in zip(solo['choices'], bit['choices']):
        cost = s['cost']
        assert cost == t['cost']
        left, right = a[s['index']], b[t['index']]
        ls, rs = left[:, 0] == FINISHED, right[:, 0] == FINISHED
        both = ls & rs
        gain = (left[both, 1]-right[both, 1]).mean(dtype=np.float64)/TICKS_PER_SECOND
        rows.append(dict(seed=solo['seed'], cost=cost, solo=summary(left, cost), bit=summary(right, cost),
                         both=int(both.sum()), savedSeconds=float(gain),
                         rescued=int((rs & ~ls).sum()), introduced=int((ls & ~rs).sum())))
    return rows


def publish(pool):
    locked = json.loads((WORK/'locked.json').read_text())
    arms = locked['arms']
    pairs = list(zip(arms[::2], arms[1::2], strict=True))
    rows = [p for pair in pool.map(evaluate, pairs) for p in pair]
    dump(Path('runs/championship.json'), dict(**locked, firstSeed=REPORT, roads=N_REPORT, points=rows))
    for cost in COSTS:
        group = [p for p in rows if p['cost'] == cost]
        for arm in ARMS:
            missed = sum(p[arm]['misses'] for p in group)
            score = np.mean([p[arm]['score'] for p in group])
            print(f'DNF {cost}, {arm}: {score:.4f}s championship score; {missed}/{N_REPORT*len(group)} misses')


def diagnostic(arm):
    strict = max(arm['choices'], key=lambda p: p['cost'])
    weights = arm['candidates'][strict['index']]['weights']
    entries = np.array([0] + [d*s for d in range(120, 221, 5) for s in (-1, 1)], np.int32)
    solo = arm['arm'] == 'solo'
    team, channel = policy(weights) if solo else raw.actor(weights, 'xy')
    row = dict(seed=arm['seed'], arm=arm['arm'], actual=hairpins(team, channel, entries))
    if not solo and weights[8] != weights[9]:
        # Change only the threshold's logit, not the packet timing or pedal.
        for bit in (0, 1):
            forced = weights[:10] + [0., 0., 2.*bit-1.]
            row[f'constant{bit}'] = hairpins(*raw.actor(forced, 'xy'), entries)
    return row


def probe(pool):
    locked = json.loads((WORK/'locked.json').read_text())
    rows = list(pool.map(diagnostic, locked['arms']))
    dump(Path('runs/championship-probe.json'), dict(cost=max(locked['costs']), points=rows))
    for arm in ARMS:
        completed = sum(p['actual']['hairpins']['finished'] for p in rows if p['arm'] == arm)
        print(f'{arm}: {completed} hidden turns finished')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['fit', 'publish', 'probe'])
    parser.add_argument('--workers', type=positive, default=min(9, os.cpu_count() or 1))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        {'fit': lock, 'publish': publish, 'probe': probe}[args.stage](pool)
