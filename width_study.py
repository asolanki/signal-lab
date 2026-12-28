"""Run `python width_study.py fit N` for N = 9, 10, 11, then `python width_study.py publish`."""

import argparse
import csv
import itertools
import json
import statistics
from pathlib import Path

from frontier import (REPORT, REPORT_SIZE, SEEDS, SELECTION_SIZE, TARGETS, candidate_paths,
                      extend_selection, measure, operating_points, select, train_snapshots, tuning_roads)
from train import LOCAL_DIM

WIDTHS = (0, 2, 3, 4, 6)
WORK = Path('build/widths')
MODELS = Path('checkpoints/widths')


def lock_strict(folder, tuning):
    choices = operating_points(select(candidate_paths(folder), tuning))
    extended = extend_selection(choices, tuning)
    strict = next(p for p in extended if TARGETS[-1] in p['targets'])
    (folder / 'selection.json').write_text(json.dumps(strict, indent=2, allow_nan=False) + '\n')
    print(f'{folder.name} locked: {strict["finished"]}/{SELECTION_SIZE} validation finishes', flush=True)


def fit_seed(seed):
    tuning = tuning_roads()
    for width in WIDTHS:
        folder = WORK / f'w{width}-s{seed}'
        train_snapshots(folder, seed, 1300, ['--width', str(width)])
        lock_strict(folder, tuning)


def references():
    # Reuse only the matched from-scratch, standard-reward, strict selections.
    report = json.loads(Path('web/frontier.json').read_text())
    if (report['firstSeed'], report['roads'], report['validationRoads']) != (REPORT, REPORT_SIZE, SELECTION_SIZE):
        raise ValueError('The reference frontier uses a different road split')
    points = [p for p in report['points'] if p['arch'] in ('8', '16') and p['reward'] == 'base'
              and TARGETS[-1] in p['targets']]
    expected = list(itertools.product(('8', '16'), SEEDS))
    if sorted((p['arch'], p['seed']) for p in points) != sorted(expected):
        raise ValueError('Expected one matched baseline for each width and seed')
    return points


def publish():
    refs = references()
    # One common limit, not a separate easier target for a slower reference seed.
    limit = 1.05 * statistics.mean(p['seconds'] for p in refs if p['arch'] == '8')
    locked = [(w, s, json.loads((WORK / f'w{w}-s{s}/selection.json').read_text()))
              for w, s in itertools.product(WIDTHS, SEEDS)]
    MODELS.mkdir(parents=True, exist_ok=True)
    points = [measure(str(w), s, 'base', choice, models=MODELS) for w, s, choice in locked]
    fields = ['seed', 'update', 'gain', 'trim', 'validationFinished', 'validationSeconds', 'finished', 'seconds']
    with Path('runs/width-study.csv').open('w', newline='') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(['width', 'actor_params', *fields, 'roads', 'limit_s', 'competitive'])
        for p in points + refs:
            width = int(p['arch'])
            params = (LOCAL_DIM + 3) * width + 2 if width else 2 * (LOCAL_DIM + 1)
            passed = p['finished'] >= TARGETS[-1] * REPORT_SIZE and p['seconds'] <= limit
            writer.writerow([width, params, *(p[key] for key in fields), REPORT_SIZE, limit, int(passed)])
    print(f'Reported {len(points)} new drivers and {len(refs)} references; pace limit {limit:.4f} s')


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
