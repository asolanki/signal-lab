"""Run make native, then OMP_NUM_THREADS=1 uv run --group search speed_study.py fit.
Run speed_study.py publish only after all three choices per driver/input are locked.
Repeat both stages with --forward-only to pair Y-only with the frozen XY restart teams.
Then repeat with --distance-only to compare the waypoint chord with the same frozen teams.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

import governor as gov
import raw_sender as raw
from curriculum import CONTINUATION, STRESS, batches, choose, rank_training
from frontier import REPORT_SIZE, SELECTION_SIZE, fastest
from optimizer_study import CAR, FLOOR, PER_GENERATION, POPULATION, PROFILE, policy, score, search
from reliability import roads
from straight_probe import race
from train import positive

WORK = Path('build/speed-study')
UNIT = CONTINUATION
BLOCKS = 4
ARMS = ('xy', 'point-mirror')
SCREEN = raw.REPORT + 2**20
SELECT, REPORT = SCREEN + 2**18, SCREEN + 2**19
FORWARD_REPORT = REPORT + 2**16
DISTANCE_REPORT = FORWARD_REPORT + 2**16
# Arms to train, frozen evaluation block, and file suffix for each study.
STUDIES = {
    'speed': (ARMS, REPORT, 'locked.json'),
    'forward': (('y',), FORWARD_REPORT, 'locked-forward.json'),
    'distance': (('chord',), DISTANCE_REPORT, 'locked-distance.json'),
}


def dump(path, data):
    path.write_text(json.dumps(data, allow_nan=False, indent=2) + '\n')


def checkpoints(history, initial):
    """Equal screening allowance per block, including the tournament finalists."""
    choices = list(initial)
    count = (52 - len(choices)) // 2
    for i in np.linspace(0, len(history)-1, min(count, len(history)), dtype=int):
        ticks, iteration, center, winner = history[i]
        for name, weights in [('mean', center), ('winner', winner)]:
            choices.append(dict(weights=weights, iteration=iteration, ticks=ticks, source=name))
    return choices


def fit(job):
    arm, seed, restart, local = job
    blocks = BLOCKS if not restart and arm in ARMS else 1
    # Same reference trajectories, tournament draws and sequence of road batches
    # for the two input variants; no training streams reused from raw_sender.py.
    key = 1000000 + BLOCKS*seed + restart
    started = time.perf_counter()
    frames, reference_ticks = raw.reference(local, key)
    if arm in ('y', 'chord'):
        inputs = 1
        signal = frames[:, -2] if arm == 'y' else np.hypot(frames[:, -3], frames[:, -2])
        pack = partial(raw.threshold, local=local, mean=signal.mean(), std=signal.std())
    else:
        inputs, mirror = raw.SENSORS[arm]
        pack = partial(raw.encode, local=local, frames=raw.sensor_columns(frames, inputs), mirror=mirror)
    run = partial(raw.population, arm=arm)
    stream = batches(200000 + key, False)
    finalists, tournament_ticks = raw.tournament(key, pack, run, stream, inputs=inputs)
    start = tournament_ticks + reference_ticks
    assert start < UNIT
    initial = [dict(weights=w.tolist(), iteration=0, ticks=start, source='tournament') for w in pack(finalists)]
    incumbent = pack(np.zeros_like(finalists[0])).tolist()
    generations = search(finalists[0], raw.RADIO, 200000 + key, stream.__next__,
                         partial(rank_training, parent=False), bends_only=False, budget=blocks*UNIT,
                         start_ticks=start, sigma=.125, encode=pack, run=run, every_generation=True)
    tag = f'{arm}-s{seed}-r{restart}'
    history, picks = [], []

    def close_block():
        # A generation straddling the boundary is unavailable at the earlier
        # budget. No partial-generation fitness, optimizer reset or reseeding.
        block = len(picks) + 1
        dump(WORK / f'{tag}-b{block}.json', history)
        candidates = checkpoints(history, initial if block == 1 else [])
        point = choose(candidates, raw.RADIO, incumbent, actor=partial(raw.actor, arm=arm),
                       run=run, screen=SCREEN, select=SELECT)
        picks.append(dict(**point, restart=restart, block=block, usedTicks=history[-1][0],
                          generations=history[-1][1]))
        if block == 1 or block == blocks:
            print(f'{tag} {block}x block: {point["finished"]}/{SELECTION_SIZE} at '
                  f'{point["seconds"]:.3f}s validation ({point["source"]})', flush=True)
        history.clear()

    for candidate in generations:
        if candidate[0] > (len(picks)+1)*UNIT:
            close_block()
        history.append(candidate)
    close_block()
    assert len(picks) == blocks
    result = dict(arm=arm, seed=seed, restart=restart, key=key, referenceTicks=reference_ticks,
                  tournamentTicks=tournament_ticks, blocks=picks, elapsed=round(time.perf_counter()-started, 2))
    dump(WORK / f'{tag}.json', result)
    return result


def choices(runs):
    """One first block is shared by short, continued, and restarted search."""
    series = {r['restart']: r['blocks'] for r in runs}
    assert set(series) == set(range(BLOCKS))
    picks = {'1x': series[0][0]}
    if len(series[0]) == BLOCKS:
        picks['4x'] = fastest(series[0], FLOOR, SELECTION_SIZE)
    picks['4x1'] = fastest([series[i][0] for i in range(BLOCKS)], FLOOR, SELECTION_SIZE)
    return picks


def remove_x(point):
    # Keep the exact Y weight, intercept, sign convention and both pedal settings.
    weights = point['weights'].copy()
    weights[10] = 0.
    return dict(weights=weights, source='zero-x')


def frozen(drivers, study, arm):
    previous = json.loads(Path(f'runs/{study}-study.json').read_text())
    assert previous['ticksPerUnit'] == UNIT and previous['select'] == SELECT + 2**16
    picks = {p['seed']: p['validation'] for p in previous['points']
             if p['arm'] == arm and p['budget'] == '4x1'}
    assert picks.keys() == drivers.keys()
    for seed, point in picks.items():
        assert point['weights'][:8] == drivers[seed]
        yield dict(seed=seed, arm=arm, selections={'4x1': point})


def controls(drivers, study):
    if study == 'speed':
        return []
    locked = list(frozen(drivers, 'speed', 'xy'))
    if study == 'forward':
        for pick in locked:
            picks = pick['selections']
            picks['zero-x'] = remove_x(picks['4x1'])
    else:
        for pick in frozen(drivers, 'forward', 'y'):
            locked.append(pick)
            # Change the measurement only: preserve cutoff, bit meaning and pedals.
            weights = pick['selections']['4x1']['weights']
            locked.append(dict(seed=pick['seed'], arm='chord',
                               selections={'swap': dict(weights=weights, source='frozen-y')}))
    return locked


def lock(pool, drivers, study):
    WORK.mkdir(parents=True, exist_ok=True)
    arms, _, filename = STUDIES[study]
    locked = controls(drivers, study)
    jobs = [(arm, seed, restart, local) for restart in range(BLOCKS)
            for seed, local in drivers.items() for arm in arms]
    pending = [pool.submit(fit, job) for job in jobs]
    runs = [f.result() for f in as_completed(pending)]
    runs.sort(key=lambda p: (p['seed'], p['arm'], p['restart']))
    for seed, local in drivers.items():
        for arm in arms:
            paths = [r for r in runs if r['seed'] == seed and r['arm'] == arm]
            selection = choices(paths)
            assert all(p['weights'][:8] == local for p in selection.values())
            locked.append(dict(seed=seed, arm=arm, selections=selection))
    dump(WORK / filename, dict(runs=runs, locked=locked))
    count = sum(len(p['selections']) for p in locked)
    print(f'Locked {count} policies before scoring.', flush=True)


class HeadingBias(torch.nn.Module):
    """Bias only the navigator's estimate of heading, never the car or road."""
    def __init__(self, sender, degrees):
        super().__init__()
        self.sender = sender
        self.c, self.s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))

    def greedy(self, planner):
        # These three actors use only the final point. Rotate in double precision
        # so a rounding step in the synthetic rotation cannot flip a near tie.
        point = planner[:, -3:].double()
        x, y, speed = point.unbind(1)
        rotated = torch.stack((self.c*x-self.s*y, self.s*x+self.c*y, speed), dim=1)
        return self.sender.greedy(rotated)


def alignment(point, arm):
    team, channel = raw.actor(point['weights'], arm)
    sender = team.sender
    entries = np.array([0] + [d*s for d in range(120, 221, 5) for s in (-1, 1)], np.int32)
    probes = {}
    # Both left and right approaches are included; a negative bias mirrors them.
    for degrees in (3, 5, 8):
        team.sender = HeadingBias(sender, degrees)
        probes[str(degrees)] = race(team, channel, entries)
    return probes


def measure(pick, *, first_seed):
    # A winning first checkpoint can be retained at multiple budgets.
    cache, rows = {}, []
    for budget, point in pick['selections'].items():
        key = tuple(point['weights'])
        if key not in cache:
            saved = dict(arm=pick['arm'], seed=pick['seed'], validation=point)
            cache[key] = gov.evaluate(saved, replay=raw.actor, first_seed=first_seed)
        row = {**cache[key], 'validation': point, 'budget': budget}
        if first_seed == DISTANCE_REPORT and budget == '4x1':
            row['headingBias'] = alignment(point, pick['arm'])
        rows.append(row)
    return rows


def baseline(job, *, first_seed):
    seed, local = job
    return dict(seed=seed, **score(*policy(local), roads(first_seed, REPORT_SIZE)))


def useful(row, solo):
    return (row['finished'] >= FLOOR*REPORT_SIZE and row['cappedSeconds'] <= solo-1.
            and row['cappedSeconds'] < min(row['constant0']['cappedSeconds'], row['constant1']['cappedSeconds']))


def publish(pool, drivers, study):
    _, first, filename = STUDIES[study]
    data = json.loads((WORK / filename).read_text())
    solo = list(pool.map(partial(baseline, first_seed=first), drivers.items()))
    reference = {p['seed']: p['cappedSeconds'] for p in solo}
    groups = pool.map(partial(measure, first_seed=first), data['locked'])
    points = [p for group in groups for p in group]
    for p in points:
        p['useful'] = useful(p, reference[p['seed']])
    report = dict(car=CAR, profile=PROFILE, ticksPerUnit=UNIT, population=POPULATION,
                 roadsPerGeneration=PER_GENERATION, stressPerGeneration=STRESS,
                 screen=SCREEN+2**16, select=SELECT+2**16, validationRoads=SELECTION_SIZE,
                 firstSeed=first, roads=REPORT_SIZE, floor=FLOOR, solo=solo, runs=data['runs'], points=points)
    dump(Path(f'runs/{study}-study.json'), report)
    print(f'Reported {len(points)} choices on {REPORT_SIZE} fresh development stages.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('fit', 'publish'))
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--forward-only', dest='study', action='store_const', const='forward')
    group.add_argument('--distance-only', dest='study', action='store_const', const='distance')
    parser.set_defaults(study='speed')
    parser.add_argument('--workers', type=positive, default=min(9, os.cpu_count() or 1))
    args = parser.parse_args()
    drivers = gov.sources()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        (lock if args.stage == 'fit' else publish)(pool, drivers, args.study)


if __name__ == '__main__':
    main()
