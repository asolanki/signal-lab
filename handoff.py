"""Run `python handoff.py fit N` for N = 12, 13, 14, then `python handoff.py publish`."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from frontier import (ACTORS, REPORT_SIZE, SELECTION_SIZE, TARGETS, fastest, mark_frontier, measure,
                      metrics, operating_points, play, select, train_snapshots)
from reliability import load_driver, roads, stress_roads
from train import Channel, Team, VALIDATION_SEED_START, drive_stages, score_seconds

PARENT = Path('checkpoints/solo.pt')
WORK = Path('build/handoff')
MODELS = Path('checkpoints/handoff')
SEEDS = (12, 13, 14)
BRANCHES = {'8': ACTORS['8'], '8+8': ACTORS['8+8'], 'coin': ['--mode', 'random', '--delay', '400']}
UPDATES = 500
TUNE = VALIDATION_SEED_START + 2**23
SELECT = TUNE + 2**16
REPORT = TUNE + 2**17


def choose(candidates, parent):
    # Never let a fallback hide a failed fine-tune. Score the trained checkpoint
    # even when the validation decision is to deploy the unchanged parent.
    choices = operating_points(candidates)
    for point in choices:
        point['fallback'] = [target for target in point['targets']
                             if fastest([parent, point], target, SELECTION_SIZE) is parent]
    return choices


def shortlist(folder, validation, tuning):
    raw = []
    for update in range(25, UPDATES + 1, 25):
        path = folder / f'best-u{update}.pt'
        saved = torch.load(path, weights_only=True)
        team, channel = Team.from_checkpoint(saved), Channel(**saved['channel'])
        result = drive_stages(team, channel, validation)
        raw.append(dict(snapshot=str(path), update=update, gain=1., trim=0.,
                        capped=float(score_seconds(*result).mean()), **metrics(*result)))

    # Keep every unmodified checkpoint in contention. Give three checkpoints per
    # branch the same pedal search, including the best unmodified strict choice.
    strict = fastest(raw, TARGETS[-1], SELECTION_SIZE)
    strict['rawStrict'] = True
    ranked = sorted((p for p in raw if p is not strict), key=lambda p: p['capped'])
    paths = [p['snapshot'] for p in [strict, *ranked[:2]]]
    tuned = select(paths, tuning, trims=(0., 0.025, -0.025, -0.05, -0.075, -0.1, -0.125, -0.15, -0.175, -0.2),
                   validation_start=int(validation[0]))
    return raw + [p for p in tuned if (p['gain'], p['trim']) != (1., 0.)]


def fit_seed(seed):
    validation = roads(SELECT, SELECTION_SIZE)
    tuning = np.concatenate((roads(TUNE, 128), stress_roads(TUNE + 128, 64)))
    for arch, flags in BRANCHES.items():
        folder = WORK / f'{arch}-s{seed}'
        train_snapshots(folder, seed, UPDATES, ['--from-driver', str(PARENT), *flags])
        candidates = shortlist(folder, validation, tuning)
        (folder / 'validation.json').write_text(json.dumps(candidates, indent=2, allow_nan=False) + '\n')
        print(f'{folder.name} validated', flush=True)


def publish():
    team, channel, _ = load_driver(PARENT)
    parent = metrics(*drive_stages(team, channel, roads(SELECT, SELECTION_SIZE)))
    locked = []
    for arch, seed in itertools.product(BRANCHES, SEEDS):
        candidates = json.loads((WORK / f'{arch}-s{seed}' / 'validation.json').read_text())
        choices = choose(candidates, parent)
        raw = next(p for p in candidates if p.get('rawStrict'))
        if raw not in choices:
            choices.append(dict(raw, targets=[], fallback=[]))
        locked.extend((arch, seed, point) for point in choices)
    (WORK / 'locked.json').write_text(json.dumps(dict(parent=parent, choices=locked), indent=2, allow_nan=False) + '\n')
    print(f'Locked {len(locked)} settings and fallback decisions before reporting', flush=True)

    MODELS.mkdir(parents=True, exist_ok=True)
    baseline = dict(validationFinished=parent['finished'], validationSeconds=parent['seconds'],
                    **metrics(*play(team, channel, first_seed=REPORT)))
    points = []
    for arch, seed, choice in locked:
        point = measure(arch, seed, 'base', choice, first_seed=REPORT, models=MODELS)
        point.update(fallback=choice['fallback'], rawStrict=choice.get('rawStrict', False))
        points.append(point)
    mark_frontier(points)
    result = dict(roads=REPORT_SIZE, firstSeed=REPORT, validationRoads=SELECTION_SIZE, parent=baseline,
                  parentCheckpoint=str(PARENT), updates=UPDATES, points=points)
    Path('web/handoff.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Reported {len(points)} fine-tuned points and the parent on {REPORT_SIZE} fresh roads')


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
