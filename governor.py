"""make native; OMP_NUM_THREADS=1 uv run --group search governor.py preview
Then repeat for `radio`, `transfer` and `publish`. Hold the local controller fixed throughout.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from curriculum import CONTINUATION, STRESS, batches, choose, rank_training, screen_roads
from frontier import REPORT_SIZE, SELECTION_SIZE, fastest, metrics
from optimizer_study import (CAR, FLOOR, LABELS, LOCAL, PENALTY, PER_GENERATION, POPULATION, PROFILE,
                             policy, population, score, search)
from reliability import roads
from straight_probe import race
from train import Batch, Channel, VALIDATION_SEED_START, drive_stages, positive

WORK = Path('build/governor')
CHANNELS = {'masked': LOCAL, 'full': Channel('full', 0, 0), 'delayed': Channel('delayed', 0, 400),
            'bit': Channel('learned', 1, 400)}
SCREEN = VALIDATION_SEED_START + 2**29 + 2**23
SELECT, REPORT = SCREEN + 2**18, SCREEN + 2**19
TUNE, LOCK = SCREEN + 2**20, SCREEN + 2**21
# Pedal offsets are in pre-tanh units. Lookahead is a learned quadratic in
# speed (m/s), with a learned distance credit for wider turns (m per m).
FEATURES = ('lowOffset', 'highOffset', 'bufferM', 'reactionS', 'brakingS2PerM', 'radiusCredit')
CENTER = np.array([0., 0., 0., .8, .065, .3])
SCALE = np.array([.32, .85, 10., .55, .015, .28])
DISTANCES = torch.arange(5, 140, 5, dtype=torch.float32)


def margin(points, speed, g, travelled=0.):
    """Only sampled geometry, no generator radii, ground-truth pose or finish distance."""
    if points is None:
        room = 140.
    else:
        delta = points.reshape(-1, 29, 2).diff(dim=1)
        x, y = delta.unbind(dim=-1)
        k = (x[:, :-1]*y[:, 1:] - x[:, 1:]*y[:, :-1]).abs() * (140**2 / 125)
        radius = k.reciprocal().clamp_(20, 80)
        room = DISTANCES + g[5]*(radius-20)
        room = room.masked_fill_(k < .001, 140.).amin(dim=1).clamp_max_(140.)
    return room - travelled - (g[2] + speed*(g[3] + speed*g[4]))


class Planner(nn.Module):
    def __init__(self, coeff):
        super().__init__()
        self.g = coeff

    def greedy(self, planner):
        return margin(planner[:, :58], planner[:, 58]*40, self.g) >= 0


class Governor(nn.Module):
    def __init__(self, local, arm, coeff):
        super().__init__()
        self.local, self.arm, self.g = local, arm, coeff

    def forward(self, x):
        controls = self.local(x[:, :11])
        g = self.g
        if self.arm == 'bit':
            # In-flight at startup is (0,0); no clock, map, or sender state here.
            offset = g[0]*x[:, 11] + g[1]*x[:, 12]
        else:
            points = None if self.arm == 'masked' else x[:, 11:69]
            speed = x[:, 7]*40
            travelled = 0.
            if self.arm == 'delayed':
                # Project a stale sample using its age and the two speed readings.
                travelled = x[:, 70] * (speed + x[:, 69]*40) * .5
            mix = (.5 + margin(points, speed, g, travelled)/10).clamp_(0., 1.)
            offset = g[0] + mix*(g[1]-g[0])
            if self.arm == 'delayed':
                offset.masked_fill_(x[:, 70] < 0, 0.)
        controls[:, 1] += offset
        return controls


def actor(weights, arm):
    team, _ = policy(weights[:8])
    coeff = torch.as_tensor(weights[8:], dtype=torch.float32)
    team.driver.mean = Governor(team.driver.mean, arm, coeff)
    if arm == 'bit':
        team.sender = Planner(coeff)
    return team.eval(), CHANNELS[arm]


def sources():
    study = json.loads(Path('runs/curriculum.json').read_text())
    # Use the solo validation rule only, never the earlier development outcomes.
    # The optimizer stores float64 samples; both the native and Torch actors deploy float32.
    return {p['seed']: np.asarray(p['validation']['weights'], np.float32).tolist() for p in study['points']
            if p['arm'] == 'solo' and p['validation']['finished'] >= FLOOR*study['validationRoads']}


def encode(z, local):
    matrix = np.empty((*z.shape[:-1], 14), np.float32)
    matrix[..., :8] = local
    matrix[..., 8:] = CENTER + SCALE*z
    return matrix


def fit(job):
    arm, seed, local = job
    start = time.perf_counter()
    zero = np.zeros(len(CENTER))
    stream = batches(200000 + seed, False)
    snaps = search(zero, CHANNELS[arm], 200000 + seed, stream.__next__,
                   partial(rank_training, parent=False), bends_only=False, budget=CONTINUATION,
                   sigma=1., encode=partial(encode, local=local))
    points = []
    for ticks, generation, center, winner in snaps:
        for label, values in [('mean', center), ('winner', winner)]:
            points.append(dict(weights=values, ticks=ticks, iteration=generation, source=label))
    elapsed = time.perf_counter() - start
    pick = choose(points, CHANNELS[arm], encode(zero, local).tolist(), actor=partial(actor, arm=arm),
                  screen=SCREEN, select=SELECT)
    record = dict(arm=arm, seed=seed, trainingSeconds=round(elapsed, 2), usedTicks=ticks,
                  iterations=generation, validation=pick)
    (WORK / f'{arm}-{seed}.json').write_text(json.dumps(record, allow_nan=False))
    print(f'{arm} s{seed}: {pick["source"]} {pick["finished"]}/{SELECTION_SIZE}, '
          f'{pick["seconds"]:.3f}s validation in {elapsed:.1f}s training', flush=True)
    return record


def swaps(saved, cohort):
    """Try other planners only within this arm. Keep the receiving car's eight numbers."""
    local = saved['validation']['weights'][:8]
    seen = set()
    for donor in cohort:
        if donor['arm'] != saved['arm']:
            continue
        lo, hi, buffer, *rest = donor['validation']['weights'][8:]
        for gain, trim, extra in product((1., .8, 1.2), (0., -.08), (0., 6.)):
            coeff = (lo + trim, hi*gain, buffer + extra, *rest)
            if coeff not in seen:
                seen.add(coeff)
                yield dict(weights=local + list(coeff), donor=donor['seed'], gain=gain, trim=trim, extra=extra)


def transfer(saved, cohort):
    local = saved['validation']['weights'][:8]
    return calibrate(saved, list(swaps(saved, cohort)), encode(np.zeros(6), local).tolist(),
                     CHANNELS[saved['arm']], actor, population, TUNE, LOCK)


def calibrate(saved, trials, untouched, channel, replay, run, tune, lock):
    arm, seed = saved['arm'], saved['seed']
    weights = np.array([p['weights'] for p in trials], np.float32)
    seeds = screen_roads(False, tune)
    results = np.empty((len(trials), len(seeds), 3), np.float32)
    with Batch(1, channel, PENALTY, car=CAR, road_profile=PROFILE) as env:
        ticks = run(env, weights, seeds, len(trials)*len(seeds)*1200, results)
        assert ticks > 0
    order = rank_training(results, False)
    finalists = [trials[i] for i in order[:4]]
    # Revalidate both the first pass and the untouched driver on the new block.
    for w in (saved['validation']['weights'], untouched):
        if not any(p['weights'] == w for p in finalists):
            finalists.append(dict(weights=w, donor=seed, gain=1., trim=0., extra=0.))
    validation = roads(lock, SELECTION_SIZE)
    for p in finalists:
        p.update(metrics(*drive_stages(*replay(p['weights'], arm), validation)))
    pick = fastest(finalists, FLOOR, SELECTION_SIZE)
    print(f'{arm} s{seed} donor {pick["donor"]}: {pick["finished"]} finishes, '
          f'{pick["seconds"]:.3f}s validation', flush=True)
    return dict(**saved, transfer=pick)


@torch.no_grad()
def evaluate(saved, *, replay=actor, first_seed=REPORT):
    arm = saved['arm']
    seeds = roads(first_seed, REPORT_SIZE)
    selected = saved.get('transfer', saved['validation'])
    team, channel = replay(selected['weights'], arm)
    counts = np.zeros(2, np.int64)

    def count(env, alive):
        if env.due.any():
            counts[:] += np.bincount(env.symbols[alive & (env.due != 0)], minlength=2)

    radio = channel.mode == 'learned'
    actual = score(team, channel, seeds, observe=count if radio else None)
    entries = np.array([0] + [s*d for d in range(120, 221, 5) for s in (-1, 1)], np.int32)
    result = dict(**saved, **actual, probe=race(team, channel, entries))
    if 'transfer' in saved:
        first = saved['validation']['weights']
        result['direct'] = actual if first == selected['weights'] else score(*replay(first, arm), seeds)
    if radio:
        result['symbols'] = counts.tolist()
        result['shuffle'] = score(team, channel, seeds, shuffle=np.random.default_rng(0))
        for value in (0, 1):
            def constant(env, active):
                delivered = active & (env.driver[:, 11:13].sum(axis=1) != 0)
                env.driver[delivered, 11+value] = 1
                env.driver[delivered, 12-value] = 0
            result[f'constant{value}'] = score(team, channel, seeds, observe=constant)
    print(f'{arm} s{saved["seed"]}: {actual["finished"]}/{REPORT_SIZE}, '
          f'{actual["cappedSeconds"]:.3f}s capped, {result["probe"]["peakMPH"]:.1f} MPH', flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['preview', 'radio', 'transfer', 'publish'])
    parser.add_argument('--workers', type=positive, default=min(9, os.cpu_count() or 1))
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    drivers = sources()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if args.stage in ('preview', 'radio'):
            arms = ('full', 'delayed', 'masked') if args.stage == 'preview' else ('bit',)
            fitted = list(pool.map(fit, [(arm, s, w) for arm in arms for s, w in drivers.items()]))
            (WORK / f'{args.stage}.json').write_text(json.dumps(fitted, indent=2, allow_nan=False) + '\n')
            print(f'Locked {len(fitted)} {args.stage} picks.', flush=True)
            return
        locked = [p for stage in ('preview', 'radio')
                  for p in json.loads((WORK / f'{stage}.json').read_text())]
        assert {(p['arm'], p['seed']) for p in locked} == {(a, s) for a in CHANNELS for s in drivers}
        assert all(p['validation']['weights'][:8] == drivers[p['seed']] for p in locked)
        path = WORK / 'transfer.json'
        if args.stage == 'transfer':
            tuned = list(pool.map(partial(transfer, cohort=locked), locked))
            path.write_text(json.dumps(tuned, indent=2, allow_nan=False) + '\n')
            print(f'Locked {len(tuned)} calibrated governors.', flush=True)
            return
        tuned = json.loads(path.read_text())
        assert [{k: v for k, v in p.items() if k != 'transfer'} for p in tuned] == locked
        assert all(p['transfer']['weights'][:8] == drivers[p['seed']] for p in tuned)
        results = list(pool.map(evaluate, tuned))
    study = dict(car=CAR, profile=PROFILE, budget=CONTINUATION, population=POPULATION,
                 roadsPerGeneration=PER_GENERATION, stressPerGeneration=STRESS,
                 screen=SCREEN+2**16, select=SELECT+2**16, validationRoads=SELECTION_SIZE,
                 transferScreen=TUNE+2**16, transferSelect=LOCK, firstSeed=REPORT,
                 roads=REPORT_SIZE, labels=LABELS[:8]+FEATURES, points=results)
    Path('runs/governor.json').write_text(json.dumps(study, indent=2, allow_nan=False) + '\n')
    print(f'Reported {len(results)} frozen policies.', flush=True)


if __name__ == '__main__':
    main()
