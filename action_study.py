"""Train matched solo drivers, then compare noise and pedal calibration on fresh roads."""

import argparse
import csv
import itertools
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from reliability import load_driver, roads, set_pedal
from train import Exploration, FINISHED, TICKS_PER_SECOND, VALIDATION_SEED_START, drive_stages, score_seconds

SEEDS = (6, 7, 8)
METHODS = {'current': [], 'squashed': ['--squash'], 'annealed': ['--final-noise-scale', '0.1']}
MODELS = Path('checkpoints/actions')
LOGS = Path('build/actions')
CALIBRATION_START = VALIDATION_SEED_START + 2**21
REPORT_START = CALIBRATION_START + 1024
PREVIOUS = (2.5, -0.025)


def train_seed(seed):
    LOGS.mkdir(parents=True, exist_ok=True)
    for method, flags in METHODS.items():
        name = f'{method}-s{seed}'
        command = [sys.executable, 'train.py', '--seed', str(seed), '--width', '8', '--car', 'stock', '--time-penalty', '0.02',
                   '--updates', '1300', '--fixed-budget', '--checkpoint', str(MODELS / f'{name}.pt'), *flags]
        with (LOGS / f'{name}.log').open('w') as log:
            subprocess.run(command, stdout=log, check=True)
        print(f'{name} trained', flush=True)


@torch.no_grad()
def compare(method, seed):
    team, channel, saved = load_driver(MODELS / f'{method}-s{seed}.pt')
    exploration = Exploration(**saved['exploration'])
    sigma = team.driver.log_std.exp() * exploration.scale
    head = team.driver.mean
    weight, bias = head.weight[1].clone(), head.bias[1].item()
    calibration = roads(CALIBRATION_START, 128)
    report = roads(REPORT_START, 1024)

    def run(gain, trim, stages, sample=None):
        set_pedal(head, weight, bias, gain, trim)
        return drive_stages(team, channel, stages, sample=sample)

    # Give each driver the same calibration budget. Include the identity and
    # the old setting, but never fit pedal parameters on the report roads.
    grid = itertools.product((1., 1.75, 2.5), (0., -0.025, -0.05, 0.025))
    best = min(grid, key=lambda pair: score_seconds(*run(*pair, calibration)).mean())
    settings = {'raw': (1., 0.), 'fixed': PREVIOUS, 'fitted': best, 'sampled': (1., 0.)}
    cache = {}
    for variant, (gain, trim) in settings.items():
        sample = exploration if variant == 'sampled' else None
        key = gain, trim, sample
        if key not in cache:
            if sample is not None:
                torch.manual_seed(seed)
            cache[key] = run(gain, trim, report, sample)
        status, ticks = cache[key]
        done = status == FINISHED
        yield (method, seed, saved['updates'], variant, gain, trim, *sigma.tolist(), len(status),
               done.sum(), score_seconds(status, ticks).mean(),
               ticks[done].mean() / TICKS_PER_SECOND if done.any() else '')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-seed', type=int, choices=SEEDS, help='train all methods for one seed instead of scoring')
    args = parser.parse_args()
    if args.train_seed is not None:
        train_seed(args.train_seed)
    else:
        writer = csv.writer(sys.stdout, lineterminator='\n')
        writer.writerow(['method', 'seed', 'update', 'variant', 'gain', 'trim', 'sigma_steer', 'sigma_pedal',
                         'roads', 'finishes', 'capped_s', 'finish_s'])
        for method in METHODS:
            for seed in SEEDS:
                writer.writerows(compare(method, seed))
