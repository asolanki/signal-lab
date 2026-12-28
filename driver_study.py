"""Run with OMP_NUM_THREADS=1: driver_study.py lesions, compress, then residual.

All scores are development results. The residual arm reuses the exact stock
width study roads. The other arms use new roads and the frozen 180 kW replay.
"""

import argparse
import csv
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from frontier import (REPORT, REPORT_SIZE, SEEDS, SELECT, SELECTION_SIZE, TARGETS, measure,
                      metrics, model_name, play, train_snapshots, tuning_roads)
from reliability import load_driver
from train import VALIDATION_SEED_START, constrain_direct, positive, score_seconds
from width_study import WIDTHS, lock_strict

WORK = Path('build/driver-study')
MODELS = Path('checkpoints/driver-study')
DEMO = Path('checkpoints/power/solo-180kw.pt')
LESION_REPORT = VALIDATION_SEED_START + 2**27
COMPRESSION_REPORT = LESION_REPORT + 2**16
CONTINUATIONS = (21, 22, 23)
FINE_TUNE = 250
FULL_TRAIN = 1300
PACE = 1.05
SENSORS = ('-75', '-35', '-15', '0', '+15', '+35', '+75', 'speed', 'slide', 'yaw', 'wheel', 'bias')
CONTROLS = ('steer', 'pedal')
COMPRESSION = {'dense': (False, 24), 'sparse12': (False, 12), 'mirror12': (True, 12),
               'mirror10': (True, 10), 'mirror8': (True, 8)}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def coefficients(head, symmetric):
    # The simulator can use the expanded dense matrix. Only store each free
    # coefficient once: left-minus-right for steering, left-plus-right for pedal.
    rows = torch.cat((head.weight, head.bias[:, None]), dim=1).detach().tolist()
    return {f'{control}:{sensor}': value
            for control, row in zip(CONTROLS, rows)
            for i, (sensor, value) in enumerate(zip(SENSORS, row))
            if value and not (symmetric and 4 <= i <= 6)}


def no_brakes(module, inputs, output):
    # Clamping before the output tanh removes braking but leaves throttle intact.
    output[:, 1].clamp_min_(0.)


@torch.no_grad()
def lesion(trial):
    name, entries, symmetric, keep = trial
    team, channel, _ = load_driver(DEMO)
    head = team.driver.mean
    removed = {}
    for row, col in entries:
        value = head.bias[row] if col == 11 else head.weight[row, col]
        removed[f'{CONTROLS[row]}:{SENSORS[col]}'] = value.item()
        value.zero_()
    if name == 'cut-brakes':
        head.register_forward_hook(no_brakes)
    if keep is not None:
        constrain_direct(head, symmetric=symmetric, keep=keep)
    status, ticks = play(team, channel, first_seed=LESION_REPORT)
    return dict(name=name, removed=removed, independent=len(coefficients(head, symmetric)),
                cappedSeconds=float(score_seconds(status, ticks).mean()), **metrics(status, ticks))


def run_lesions(pool):
    trials = [('intact', [], False, None)]
    for r, c in itertools.product(range(2), range(12)):
        trials.append((f'{CONTROLS[r]}:{SENSORS[c]}', [(r, c)], False, None))
    trials.extend([('pedal:flanks', [(1, 1), (1, 5)], False, None),
                   ('pedal:center-three', [(1, 2), (1, 3), (1, 4)], False, None),
                   ('cut-brakes', [], False, None)])
    trials.extend((f'sparse{k}', [], False, k) for k in range(22, 10, -2))
    trials.extend((name, [], True, k) for name, (sym, k) in COMPRESSION.items() if sym)
    points = list(pool.map(lesion, trials))
    dump(Path('runs/lesions.json'), dict(checkpoint=str(DEMO), car='180kw', firstSeed=LESION_REPORT,
                                         roads=REPORT_SIZE, points=points))
    print(f'Replayed {len(points)} frozen variants on {REPORT_SIZE} identical roads', flush=True)


def fit(trial):
    arch, seed = trial
    folder = WORK / f'{arch}-s{seed}'
    if arch in COMPRESSION:
        symmetric, keep = COMPRESSION[arch]
        flags = ['--from-driver', str(DEMO)]
        if symmetric:
            flags.append('--symmetric')
        if keep < (12 if symmetric else 24):
            flags += ['--keep-weights', str(keep)]
        train_snapshots(folder, seed, FINE_TUNE, flags, car='180kw')
    else:
        width = arch.removeprefix('residual')
        train_snapshots(folder, seed, FULL_TRAIN, ['--width', width, '--residual'], car='stock')
    lock_strict(folder, tuning_roads())


def score(locked):
    arch, seed, choice = locked
    compress = arch in COMPRESSION
    point = measure(arch, seed, 'base', choice, first_seed=COMPRESSION_REPORT if compress else REPORT,
                    models=MODELS)
    path = MODELS / model_name(arch, seed, 'base', point)
    team, channel, _ = load_driver(path)
    head = team.driver.mean
    if compress:
        symmetric, keep = COMPRESSION[arch]
        point['coefficients'] = coefficients(head, symmetric)
        point['independent'] = len(point['coefficients'])
        if point['independent'] > keep:
            raise ValueError('A masked coefficient changed during retraining or calibration')
    else:
        width = team.driver.width
        point['width'] = width
        point['independent'] = sum(p.numel() for layer in (team.driver.local, head) for p in layer.parameters())
        # Preserve the one shared output bias in both interventions. No retuning.
        with torch.no_grad():
            original = head.weight.clone()
            for key, columns in [('withoutSkip', slice(width, None)), ('withoutHidden', slice(None, width))]:
                head.weight.copy_(original)
                head.weight[:, columns] = 0
                point[key] = metrics(*play(team, channel, first_seed=REPORT))
    return point


def run_fits(pool, compress, reuse_locked):
    if compress:
        arms, seeds = COMPRESSION, CONTINUATIONS
    else:
        arms, seeds = [f'residual{w}' for w in WIDTHS if w], SEEDS
    selections = {(arch, seed): WORK / f'{arch}-s{seed}' / 'selection.json'
                  for arch, seed in itertools.product(arms, seeds)}
    pending = [trial for trial, path in selections.items() if not reuse_locked or not path.exists()]
    list(pool.map(fit, pending))
    locked = [(arch, seed, json.loads(path.read_text())) for (arch, seed), path in selections.items()]
    name = 'compression' if compress else 'residual'
    dump(WORK / f'{name}-locked.json', locked)
    MODELS.mkdir(parents=True, exist_ok=True)
    points = list(pool.map(score, locked))
    result = dict(car='180kw' if compress else 'stock', updates=FINE_TUNE if compress else FULL_TRAIN,
                  validationFirstSeed=SELECT, validationRoads=SELECTION_SIZE, finishFloor=TARGETS[-1],
                  firstSeed=COMPRESSION_REPORT if compress else REPORT, roads=REPORT_SIZE, points=points)
    if compress:
        result.update(parentCheckpoint=str(DEMO), maxTimeRatio=PACE)
        dense = {p['seed']: p['seconds'] for p in points if p['arch'] == 'dense'}
        for p in points:
            p['competitive'] = (p['finished'] >= REPORT_SIZE * TARGETS[-1] and
                                p['seconds'] <= PACE * dense[p['seed']])
    else:
        with Path('runs/width-study.csv').open() as f:
            baseline = {(int(r['width']), int(r['seed'])): r for r in csv.DictReader(f)}
        for p in points:
            ref = baseline[p['width'], p['seed']]
            if int(ref['roads']) != REPORT_SIZE:
                raise ValueError('Unmatched width reference')
            p['plain'] = dict(finished=int(ref['finished']), seconds=float(ref['seconds']))
    dump(Path(f'runs/{name}.json'), result)
    print(f'Reported {len(points)} {name} fits on {REPORT_SIZE} roads', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('lesions', 'compress', 'residual'))
    parser.add_argument('--workers', type=positive, default=8)
    parser.add_argument('--reuse-locked', action='store_true',
                        help='resume the same experiment, retaining trials that finished selection')
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if args.experiment == 'lesions':
            run_lesions(pool)
        else:
            run_fits(pool, args.experiment == 'compress', args.reuse_locked)
