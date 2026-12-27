"""Run `python waypoint_study.py fit N` for N = 15, 16, 17, then `python waypoint_study.py publish`."""

import argparse
import itertools
import json
import statistics
from pathlib import Path

import numpy as np

from frontier import (REPORT_SIZE, SELECTION_SIZE, TARGETS, fastest, measure, metrics, play,
                      train_snapshots)
from handoff import UPDATES, shortlist
from reliability import load_driver, roads, stress_roads
from train import VALIDATION_SEED_START, drive_stages

PARENT = Path('checkpoints/widths/0-base-s9-u1275-g2.5-t-0.05.pt')
WORK = Path('build/waypoints')
MODELS = Path('checkpoints/waypoints')
SEEDS = (15, 16, 17)
DISTANCES = tuple(range(20, 141, 20))
BRANCHES = {'solo': [], 'coin': ['--mode', 'random-signed']}
for distance in DISTANCES:
    BRANCHES[f'{distance}m'] = ['--mode', 'waypoint', '--distance', str(distance)]
TUNE = VALIDATION_SEED_START + 2**24
SELECT = TUNE + 2**16
REPORT = TUNE + 2**17
FLOOR = TARGETS[-1]


def fit_seed(seed):
    validation = roads(SELECT, SELECTION_SIZE)
    tuning = np.concatenate((roads(TUNE, 128), stress_roads(TUNE + 128, 64)))
    for name, flags in BRANCHES.items():
        folder = WORK / f'{name}-s{seed}'
        train_snapshots(folder, seed, UPDATES, ['--from-driver', str(PARENT), '--delay', '400', *flags])
        candidates = shortlist(folder, validation, tuning)
        pick = fastest(candidates, FLOOR, SELECTION_SIZE)
        pick['targets'] = [FLOOR]
        (folder / 'selection.json').write_text(json.dumps(pick, indent=2, allow_nan=False) + '\n')
        print(f'{name}-s{seed} locked: {pick["finished"]}/{SELECTION_SIZE} validation finishes', flush=True)


def rank(trials):
    # Prefer the most qualifying seeds, then the fewest excess failures, then pace.
    gap = [max(0, int(np.ceil(FLOOR * SELECTION_SIZE)) - p['finished']) for p in trials]
    return sum(x > 0 for x in gap), sum(gap), statistics.mean(p['seconds'] or float('inf') for p in trials)


def publish():
    team, channel, _ = load_driver(PARENT)
    baseline = metrics(*drive_stages(team, channel, roads(SELECT, SELECTION_SIZE)))
    locked = {}
    for name, seed in itertools.product(BRANCHES, SEEDS):
        choice = json.loads((WORK / f'{name}-s{seed}' / 'selection.json').read_text())
        choice['fallback'] = fastest([baseline, choice], FLOOR, SELECTION_SIZE) is baseline
        locked.setdefault(name, []).append(choice)
    distance = min(DISTANCES, key=lambda d: rank(locked[f'{d}m']))
    manifest = dict(distance=distance, parent=baseline, choices=locked)
    (WORK / 'locked.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f'Locked {distance} m on validation before scoring', flush=True)

    MODELS.mkdir(parents=True, exist_ok=True)
    parent = dict(validationFinished=baseline['finished'], validationSeconds=baseline['seconds'],
                  **metrics(*play(team, channel, first_seed=REPORT)))
    points = []
    for name, trials in locked.items():
        for seed, choice in zip(SEEDS, trials, strict=True):
            # Always measure the trained policy, even when the safer deployment is its parent.
            point = measure(name, seed, 'base', choice, first_seed=REPORT, models=MODELS)
            point['fallback'] = choice['fallback']
            points.append(point)
    result = dict(roads=REPORT_SIZE, firstSeed=REPORT, validationRoads=SELECTION_SIZE,
                  validationDistance=distance, parent=parent, parentCheckpoint=str(PARENT),
                  updates=UPDATES, points=points)
    Path('runs/waypoint-study.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Reported {len(points)} trained policies and parent on {REPORT_SIZE} new roads')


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
