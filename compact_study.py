"""With OMP_NUM_THREADS=1, run compact_study.py fit, sharpen, then publish."""

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from frontier import (REPORT_SIZE, SELECTION_SIZE, apply, fastest, measure, metrics, model_name,
                      play, train_snapshots)
from handoff import UPDATES, shortlist
from power_study import FLOOR, MODELS as POWER_MODELS, SEEDS, SELECT, TUNE
from reliability import load_driver, roads, stress_roads
from train import VALIDATION_SEED_START, drive_stages
from waypoint_study import PARENT

WORK = Path('build/compact')
MODELS = Path('checkpoints/compact')
CAR = '180kw'
ARMS = {'A': [], 'B': ['--sender-speed'], 'C': ['--sender-speed', '--near-distance', '60']}
# Match the initial sender head's 0.01 norm, without changing its weights.
SHARP = 0.01
PROBE = VALIDATION_SEED_START + 2**26
REPORT = PROBE + 2**16


def tag(arm, temperature):
    return arm if temperature == 1 else f'{arm}-sharp'


def folder(arm, seed, temperature):
    return WORK / f'{tag(arm, temperature)}-s{seed}'


def fit_trial(trial):
    arm, seed, temperature = trial
    flags = ['--from-driver', str(PARENT), '--mode', 'waypoint', '--distance', '140', '--delay', '400',
             '--sender-temperature', str(temperature), *ARMS[arm]]
    train_snapshots(folder(*trial), seed, UPDATES, flags, car=CAR)


@torch.no_grad()
def probe(choice):
    """Swap road geometry or speed between the same pairs of cars, without affecting driving."""
    team, channel, _ = apply(choice)
    rng = np.random.default_rng(42)
    counts = np.zeros(2, np.int64)
    speed_flips = road_flips = 0
    confidence = 0.

    def observe(env, active):
        nonlocal speed_flips, road_flips, confidence
        due = active & (env.due != 0)
        if not due.any():
            return
        packet = env.symbols[due]
        counts[:] += np.bincount(packet, minlength=2)
        preview = env.preview(due)
        policy, _ = team.sender(torch.from_numpy(preview))
        confidence += (policy.probs - 0.5).abs().sum().item()
        swapped = preview[rng.permutation(len(preview))]
        if channel.sender_speed:
            # Keep the near and far coordinates together. Exchange only the
            # speed columns to get (own road, other speed) and its converse.
            own_speed = preview[:, -1].copy()
            preview[:, -1] = swapped[:, -1]
            swapped[:, -1] = own_speed
            other = team.sender.greedy(torch.from_numpy(preview)).numpy()
            speed_flips += int(np.count_nonzero(packet != other))
        other = team.sender.greedy(torch.from_numpy(swapped)).numpy()
        road_flips += int(np.count_nonzero(packet != other))

    drive_stages(team, channel, roads(PROBE, 512), observe)
    return dict(symbols=counts.tolist(), geometrySwapFlips=road_flips,
                speedSwapFlips=speed_flips if channel.sender_speed else None,
                meanAbsProbabilityOffset=confidence / int(counts.sum()))


def lock_trial(trial):
    torch.set_num_threads(1)
    arm, seed, temperature = trial
    validation = roads(SELECT, SELECTION_SIZE)
    tuning = np.concatenate((roads(TUNE, 128), stress_roads(TUNE + 128, 64)))
    choices = shortlist(folder(*trial), validation, tuning)
    pick = fastest(choices, FLOOR, SELECTION_SIZE)
    pick.update(arch=tag(arm, temperature), seed=seed, targets=[FLOOR])
    print(f'{pick["arch"]}-s{seed} locked: {pick["finished"]}/{SELECTION_SIZE} in {pick["seconds"]} s', flush=True)
    return pick


def score_trial(choice):
    torch.set_num_threads(1)
    if choice['arch'] == 'solo':
        # No retraining or selection on the new report roads. Use each of the
        # three previously frozen drivers, not the one picked for the web demo.
        path = POWER_MODELS / model_name(f'solo-{CAR}', choice['seed'], 'base', choice)
        team, channel, _ = load_driver(path)
        return dict(arch='solo', seed=choice['seed'], checkpoint=str(path),
                    **metrics(*play(team, channel, first_seed=REPORT)))
    point = measure(choice['arch'], choice['seed'], 'base', choice, first_seed=REPORT, models=MODELS)
    point['probe'] = probe(choice)
    point['senderTemperature'] = SHARP if choice['arch'].endswith('-sharp') else 1.
    return point


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('fit', 'sharpen', 'publish'))
    args = parser.parse_args()
    original, sharpened = WORK / 'locked.json', WORK / 'sharp.json'
    if args.command != 'publish':
        sharp = args.command == 'sharpen'
        trials = list(itertools.product(ARMS, SEEDS, [SHARP if sharp else 1.]))
        # Only subprocesses train. Avoid keeping an extra PyTorch process per fit.
        with ThreadPoolExecutor(max_workers=len(trials)) as workers:
            list(workers.map(fit_trial, trials))
        with ProcessPoolExecutor(max_workers=6) as workers:
            picks = list(workers.map(lock_trial, trials))
        if not sharp:
            prior = json.loads(Path('runs/power-study.json').read_text())
            solo = [dict(p, arch='solo') for p in prior['points'] if p['arch'] == f'solo-{CAR}']
            picks = solo + picks
        manifest = sharpened if sharp else original
        manifest.write_text(json.dumps(picks, indent=2, allow_nan=False) + '\n')
        return

    MODELS.mkdir(parents=True, exist_ok=True)
    locked = json.loads(original.read_text()) + json.loads(sharpened.read_text())
    with ProcessPoolExecutor(max_workers=6) as workers:
        points = list(workers.map(score_trial, locked))
    result = dict(car=CAR, updates=UPDATES, parentCheckpoint=str(PARENT), validationFirstSeed=SELECT,
                  validationRoads=SELECTION_SIZE, probeFirstSeed=PROBE, probeRoads=512,
                  firstSeed=REPORT, roads=REPORT_SIZE, points=points)
    Path('runs/compact-study.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Reported {len(points)} policies on {REPORT_SIZE} new roads')


if __name__ == '__main__':
    main()
