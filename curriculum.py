"""make native; OMP_NUM_THREADS=1 uv run --group search curriculum.py fit
Then: OMP_NUM_THREADS=1 uv run curriculum.py publish

A parent and its two continuations always stay together in the analysis, even
when the parent misses the reliability target. No policy sees a road label.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from frontier import REPORT_SIZE, SELECTION_SIZE, fastest, metrics
from optimizer_study import (BUDGET, CAR, FLOOR, LABELS, LOCAL, PENALTY, PER_GENERATION,
                             POPULATION, PROFILE, RADIO, SIGMA, initial, parameters,
                             policy, population, report, search)
from reliability import roads
from train import (Batch, FINISHED, TRAIN_SEEDS, VALIDATION_SEED_START, drive_stages,
                   hairpin_seeds, positive, score_seconds)

WORK = Path('build/curriculum')
SEEDS = tuple(range(24, 33))
ARMS = ('parent', 'solo', 'bit')
SCREEN = VALIDATION_SEED_START + 2**29 + 2**22
SELECT = SCREEN + 2**18
REPORT = SELECT + 2**18
CONTINUATION = 2 * BUDGET
STRESS = PER_GENERATION // 4


def hard_roads(candidates):
    return hairpin_seeds(candidates, radius=21, approach=175, road_profile=PROFILE)


def batches(seed, parent):
    """Common random numbers per generation; independent streams across stages."""
    ordinary, stress = map(np.random.default_rng, np.random.SeedSequence([seed, int(parent)]).spawn(2))
    reserve = np.empty(0, np.uint32)
    while True:
        while len(reserve) < STRESS:
            pool = stress.integers(*TRAIN_SEEDS, 2048, dtype=np.uint32)
            reserve = np.concatenate((reserve, hard_roads(pool)))
        seeds = np.empty(PER_GENERATION, np.uint32)
        seeds[:-STRESS] = ordinary.integers(*TRAIN_SEEDS, PER_GENERATION-STRESS, dtype=np.uint32)
        seeds[-STRESS:] = reserve[:STRESS]
        reserve = reserve[STRESS:]
        yield seeds


def rank_training(results, parent):
    status, ticks, reward = results.transpose(2, 0, 1)
    misses = np.count_nonzero(status != FINISHED, axis=1)
    # Progress distinguishes an almost-finish from an immediate crash, even
    # when no one finishes. In phase two, time takes priority over progress.
    cost = -reward.mean(axis=1, dtype=np.float64)
    if parent:
        return np.lexsort((cost, misses))
    return np.lexsort((cost, score_seconds(status, ticks).mean(axis=1), misses))


def handoff(seed, arm, weights):
    if arm == 'solo':
        return weights
    # Only the sender is freshly initialized. Pedal gain zero means that all
    # possible packet streams initially realize the exact same parent policy.
    return weights + [0.] + parameters(initial(seed, RADIO))[9:]


def screen_roads(parent, block=SCREEN):
    first = block if parent else block + 2**16
    hard = hard_roads(roads(first + 256, 8192))
    if len(hard) < 64:
        raise RuntimeError('Insufficient stress stages in the screening block')
    return np.concatenate((roads(first, 192), hard[:64]))


def choose(points, channel, incumbent, *, actor=policy, screen=SCREEN, select=SELECT, run=population):
    parent = incumbent is None
    seeds = screen_roads(parent, screen)
    weights = np.array([p['weights'] for p in points], np.float32)
    results = np.empty((len(points), len(seeds), 3), np.float32)
    with Batch(1, channel, PENALTY, car=CAR, road_profile=PROFILE) as env:
        ticks = run(env, weights, seeds, len(points)*len(seeds)*1200, results)
        assert ticks > 0
    order = rank_training(results, False)
    finalists = [points[i] for i in order[:3]]
    if not parent:
        finalists.append(dict(weights=incumbent, iteration=0, ticks=0, source='incumbent'))
    validation = roads(select if parent else select + 2**16, SELECTION_SIZE)
    for p in finalists:
        p.update(metrics(*drive_stages(*actor(p['weights']), validation)))
    return fastest(finalists, FLOOR, SELECTION_SIZE)


def fit(seed, arm, weights=None):
    started = time.perf_counter()
    parent = arm == 'parent'
    channel = RADIO if arm == 'bit' else LOCAL
    if parent:
        start = parameters(initial(seed, channel))
        sigma = SIGMA
    else:
        start = handoff(seed, arm, weights)
        # Use the same mutation scale for both children, relative to the local
        # controller only. The radio cannot change the search radius.
        sigma = .15 * float(np.sqrt(np.mean(np.square(weights))))
    draws = batches(seed, parent)
    snapshots = search(start, channel, seed if parent else seed + 100000, draws.__next__,
                       partial(rank_training, parent=parent), bends_only=parent,
                       budget=BUDGET if parent else CONTINUATION, sigma=sigma)
    points = []
    for ticks, iteration, center, winner in snapshots:
        for source, values in [('mean', center), ('winner', winner)]:
            points.append(dict(weights=values, iteration=iteration, ticks=ticks, source=source))
    elapsed = time.perf_counter() - started
    pick = choose(points, channel, None if parent else start)
    result = dict(arm=arm, seed=seed, trainingSeconds=round(elapsed, 2), usedTicks=ticks,
                  iterations=iteration, sigma=sigma, validation=pick)
    (WORK / f'{arm}-{seed}.json').write_text(json.dumps(result, allow_nan=False))
    print(f'{arm} s{seed} {iteration} generations in {elapsed:.1f}s: {pick["source"]}'
          f' {pick["finished"]}/{SELECTION_SIZE} validation at {pick["seconds"]} s', flush=True)
    return result


def train(pool):
    WORK.mkdir(exist_ok=True, parents=True)
    parents = [pool.submit(fit, seed, 'parent') for seed in SEEDS]
    children = []
    for future in as_completed(parents):
        parent = future.result()
        for arm in ('solo', 'bit'):
            children.append(pool.submit(fit, parent['seed'], arm, parent['validation']['weights']))
    locked = [f.result() for f in parents + children]
    locked.sort(key=lambda p: (p['seed'], ARMS.index(p['arm'])))
    (WORK / 'locked.json').write_text(json.dumps(locked, indent=2, allow_nan=False) + '\n')


def publish(pool):
    locked = json.loads((WORK / 'locked.json').read_text())
    points = list(pool.map(partial(report, first_seed=REPORT), locked))
    study = dict(car=CAR, profile=PROFILE, parentBudget=BUDGET, continuationBudget=CONTINUATION,
                 penalty=PENALTY, population=POPULATION, roadsPerGeneration=PER_GENERATION,
                 stressPerGeneration=STRESS, screen=SCREEN, select=SELECT, validationRoads=SELECTION_SIZE,
                 floor=FLOOR, firstSeed=REPORT, roads=REPORT_SIZE, labels=LABELS, points=points)
    Path('runs/curriculum.json').write_text(json.dumps(study, indent=2, allow_nan=False) + '\n')
    print(f'Reported {len(points)} frozen policies on {REPORT_SIZE} new stages.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['fit', 'publish'])
    parser.add_argument('--workers', type=positive, default=min(9, os.cpu_count() or 1))
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        (train if args.command == 'fit' else publish)(pool)


if __name__ == '__main__':
    main()
