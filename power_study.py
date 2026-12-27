"""Run `python power_study.py fit N` for N = 18, 19, 20, then `python power_study.py publish`."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from shutil import copyfile

import numpy as np

from frontier import (REPORT_SIZE, SELECTION_SIZE, TARGETS, fastest, measure, model_name,
                      train_snapshots)
from handoff import UPDATES, shortlist
from reliability import roads, stress_roads
from train import DEFAULT_CAR, POWERS, VALIDATION_SEED_START
from waypoint_study import PARENT

WORK = Path('build/power')
MODELS = Path('checkpoints/power')
SEEDS = (18, 19, 20)
BRANCHES = {'solo': [], 'warning': ['--mode', 'brake-signed', '--delay', '400']}
TUNE = VALIDATION_SEED_START + 2**25
SELECT = TUNE + 2**16
REPORT = TUNE + 2**17
FLOOR = TARGETS[-1]


def fit_seed(seed):
    validation = roads(SELECT, SELECTION_SIZE)
    tuning = np.concatenate((roads(TUNE, 128), stress_roads(TUNE + 128, 64)))
    for power, branch in itertools.product(POWERS, BRANCHES):
        tag = f'{branch}-{power}kw-s{seed}'
        folder = WORK / tag
        flags = ['--from-driver', str(PARENT), *BRANCHES[branch]]
        train_snapshots(folder, seed, UPDATES, flags, car=f'{power}kw')
        pick = fastest(shortlist(folder, validation, tuning), FLOOR, SELECTION_SIZE)
        pick['targets'] = [FLOOR]
        (folder / 'selection.json').write_text(json.dumps(pick, indent=2, allow_nan=False) + '\n')
        print(f'{tag} locked: {pick["finished"]}/{SELECTION_SIZE} in {pick["seconds"]} s', flush=True)


def score_trial(trial):
    point = measure(trial['arch'], trial['seed'], 'base', trial, first_seed=REPORT, models=MODELS)
    point.update(powerKW=trial['powerKW'], branch=trial['branch'])
    return point


def publish():
    trials = []
    for power, branch, seed in itertools.product(POWERS, BRANCHES, SEEDS):
        arch = f'{branch}-{power}kw'
        choice = json.loads((WORK / f'{arch}-s{seed}' / 'selection.json').read_text())
        trials.append(dict(arch=arch, seed=seed, powerKW=power, branch=branch, **choice))
    # Select the replay solely on validation. Report every trial, not just the winner.
    replay = fastest([p for p in trials if p['arch'] == f'solo-{DEFAULT_CAR}'], FLOOR, SELECTION_SIZE)
    locked = dict(replaySeed=replay['seed'], trials=trials)
    (WORK / 'locked.json').write_text(json.dumps(locked, indent=2, allow_nan=False) + '\n')
    print(f'Locked {len(trials)} policies; replay seed {replay["seed"]}', flush=True)

    MODELS.mkdir(parents=True, exist_ok=True)
    # Each worker writes a distinct frozen model. map preserves trial order.
    with ProcessPoolExecutor(max_workers=4) as workers:
        points = list(workers.map(score_trial, trials))
    name = model_name(replay['arch'], replay['seed'], 'base', replay)
    copyfile(MODELS / name, MODELS / f'{replay["arch"]}.pt')
    result = dict(roads=REPORT_SIZE, firstSeed=REPORT, validationRoads=SELECTION_SIZE,
                  validationFirstSeed=SELECT, parentCheckpoint=str(PARENT), updates=UPDATES,
                  replaySeed=replay['seed'], points=points)
    Path('runs/power-study.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Reported {len(points)} policies on {REPORT_SIZE} fresh roads')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('fit').add_argument('seed', type=int, choices=SEEDS)
    commands.add_parser('publish')
    args = parser.parse_args()
    if args.command == 'fit':
        fit_seed(args.seed)
    else:
        publish()
