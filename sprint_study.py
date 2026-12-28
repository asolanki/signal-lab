"""OMP_NUM_THREADS=1 python sprint_study.py fit, then sprint_study.py publish.

Match compact_study's solo and sharper C policies. Only the road profile changes.
"""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from compact_study import ARMS, CAR, PARENT, SHARP
from frontier import REPORT_SIZE, SELECTION_SIZE, fastest, measure, train_snapshots
from handoff import UPDATES, shortlist
from power_study import FLOOR, SEEDS
from reliability import roads, stress_roads
from train import Batch, Channel, VALIDATION_SEED_START, hairpin_seeds

WORK = Path('build/sprint')
MODELS = Path('checkpoints/sprint')
PROFILE = 'sprint'
TUNE = VALIDATION_SEED_START + 2**28
SELECT = TUNE + 2**16
REPORT = SELECT + 2**16
TRIALS = tuple(itertools.product(('solo', 'C-sharp'), SEEDS))


def folder(arch, seed):
    return WORK / f'{arch}-s{seed}'


def fit(trial):
    arch, seed = trial
    flags = ['--from-driver', str(PARENT), '--road-profile', PROFILE]
    if arch == 'C-sharp':
        flags += ['--mode', 'waypoint', '--distance', '140', '--delay', '400',
                  '--sender-temperature', str(SHARP), *ARMS['C']]
    train_snapshots(folder(*trial), seed, UPDATES, flags, car=CAR)


def lock(trial, tuning):
    arch, seed = trial
    choices = shortlist(folder(*trial), roads(SELECT, SELECTION_SIZE), tuning)
    pick = fastest(choices, FLOOR, SELECTION_SIZE)
    print(f'{arch}-s{seed}: {pick["finished"]}/{SELECTION_SIZE} validation finishes', flush=True)
    return dict(pick, arch=arch, seed=seed, targets=[FLOOR])


def road_groups():
    seeds = roads(REPORT, REPORT_SIZE)
    lengths = np.empty(REPORT_SIZE, dtype=np.int32)
    with Batch(512, Channel('local', 0, 0), car=CAR, road_profile=PROFILE) as env:
        for start in range(0, REPORT_SIZE, 512):
            env.reset(seeds[start:start + 512])
            lengths[start:start + 512] = env.openings()
    # First three groups partition the roads. The fourth is an overlapping
    # stress slice: a tight bend after a long straight anywhere on the stage.
    tight = hairpin_seeds(seeds, radius=25, approach=175, road_profile=PROFILE)
    return {'straight': lengths == 600, 'opening65to174': lengths < 175,
            'opening175to320': (lengths >= 175) & (lengths < 600), 'fastHairpin': np.isin(seeds, tight)}


def score(choice, groups):
    return measure(choice['arch'], choice['seed'], 'base', choice, first_seed=REPORT,
                   models=MODELS, groups=groups)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit', 'publish'))
    args = parser.parse_args()
    manifest = WORK / 'locked.json'
    if args.command == 'fit':
        with ThreadPoolExecutor(max_workers=len(TRIALS)) as workers:
            list(workers.map(fit, TRIALS))
        tuning = np.concatenate((roads(TUNE, 128), stress_roads(TUNE + 128, 64, road_profile=PROFILE)))
        with ProcessPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as workers:
            locked = list(workers.map(lock, TRIALS, itertools.repeat(tuning)))
        manifest.write_text(json.dumps(locked, indent=2, allow_nan=False) + '\n')
    else:
        locked = json.loads(manifest.read_text())
        MODELS.mkdir(parents=True, exist_ok=True)
        groups = road_groups()
        with ProcessPoolExecutor(max_workers=4, initializer=torch.set_num_threads, initargs=(1,)) as workers:
            points = list(workers.map(score, locked, itertools.repeat(groups)))
        report = dict(roadProfile=PROFILE, car=CAR, updates=UPDATES, parentCheckpoint=str(PARENT),
                      validationFirstSeed=SELECT, validationRoads=SELECTION_SIZE, firstSeed=REPORT,
                      roads=REPORT_SIZE, groups={key: int(mask.sum()) for key, mask in groups.items()}, points=points)
        Path('runs/sprint.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(f'Reported {len(points)} sprint policies: {report["groups"]}')
