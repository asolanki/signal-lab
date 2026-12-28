"""Solo vs. radio, with selection and reporting on disjoint sets of procedural roads.

Run `python frontier.py fit SEED` for each seed below, then `python frontier.py publish`.
"""

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from reliability import roads, set_pedal, stress_roads
from train import Channel, FINISHED, TICKS_PER_SECOND, Team, VALIDATION_SEED_START, drive_stages, score_seconds

SEEDS = (9, 10, 11)
ACTORS = {'8': ['--width', '8'], '8+8': ['--width', '8', '--mode', 'learned', '--bits', '1', '--delay', '400'],
          '16': ['--width', '16']}
REWARDS = {'base': [], 'strong': ['--strong-finish']}
TARGETS = (0.90, 0.98, 0.999)
WORK = Path('build/frontier')
MODELS = Path('checkpoints/frontier')
TUNE = VALIDATION_SEED_START + 2**22
SELECT = TUNE + 2**16
REPORT = TUNE + 2**17
SELECTION_SIZE = 2048
REPORT_SIZE = 4096


def metrics(status, ticks):
    done = status == FINISHED
    return {'finished': int(done.sum()),
            'seconds': float(ticks[done].mean() / TICKS_PER_SECOND) if done.any() else None}


def fastest(points, target, size):
    """Meet the reliability floor first. If none qualify, return the safest fallback."""
    return min(points, key=lambda p: (max(0, target * size - p['finished']),
                                      p['seconds'] if p['seconds'] is not None else float('inf'),
                                      -p['finished']))


def mark_frontier(points):
    """Mark empirical non-dominated points within each architecture, keeping ties."""
    for p in points:
        p['frontier'] = p['finished'] > 0 and not any(
            q['arch'] == p['arch'] and q['finished'] >= p['finished'] and q['seconds'] <= p['seconds']
            and (q['finished'] > p['finished'] or q['seconds'] < p['seconds']) for q in points)


def train_snapshots(folder, seed, updates, flags, *, car='stock'):
    folder.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, 'train.py', '--seed', str(seed), '--fixed-budget', '--updates', str(updates),
               '--time-penalty', '0.02', '--car', car, '--checkpoint', str(folder / 'best.pt'),
               '--snapshots', str(folder), *flags]
    with (folder / 'training.log').open('w') as log:
        subprocess.run(command, stdout=log, check=True)
    print(f'{folder.name} trained', flush=True)


def fit(tag, arch, reward, seed):
    folder = WORK / tag
    train_snapshots(folder, seed, 1300, ACTORS[arch] + REWARDS[reward])
    return candidate_paths(folder)


def candidate_paths(folder):
    # Retain the most reliable snapshot and two alternatives by capped score.
    candidates = []
    for path in sorted(folder.glob('best-u*.pt')):
        report = torch.load(path, weights_only=True)['validation']
        candidates.append((report['mean_score_seconds'], -report['finish_rate'], path))
    candidates.sort()
    safest = min(candidates, key=lambda item: (item[1], item[0]))
    return [safest[2]] + [path for _, _, path in candidates if path != safest[2]][:2]


def apply(point):
    saved = torch.load(point['snapshot'], weights_only=True)
    channel = Channel(**saved['channel'])
    team = Team.from_checkpoint(saved)
    head = team.driver.mean
    set_pedal(head, head.weight[1], head.bias[1].item(), point['gain'], point['trim'])
    return team, channel, saved


def select(paths, tuning, *, trims=(0., -0.025, -0.05, -0.075), targets=TARGETS, validation_start=SELECT):
    # Use a small screen before the expensive reliability check. Keep an extra
    # candidate for the tightest turns even if ordinary roads didn't need it.
    candidates = []
    for path in paths:
        saved = torch.load(path, weights_only=True)
        team, channel = Team.from_checkpoint(saved), Channel(**saved['channel'])
        head = team.driver.mean
        weight, bias = head.weight[1].detach().clone(), head.bias[1].item()
        for gain, trim in itertools.product((1., 1.75, 2.5), trims):
            set_pedal(head, weight, bias, gain, trim)
            status, ticks = drive_stages(team, channel, tuning)
            candidates.append(dict(snapshot=str(path), update=saved['updates'], gain=gain, trim=trim,
                                   total=int((status == FINISHED).sum()), **metrics(status[:128], ticks[:128])))
    shortlist = [fastest(candidates, target, 128) for target in targets]
    shortlist.append(min(candidates, key=lambda p: (-p['total'], p['seconds'] or float('inf'))))
    validated = []
    selection = roads(validation_start, SELECTION_SIZE)
    for point in shortlist:
        if point in validated:
            continue
        team, channel, _ = apply(point)
        point.update(metrics(*drive_stages(team, channel, selection)))
        validated.append(point)
    return validated


def operating_points(candidates):
    results = []
    for target in TARGETS:
        point = fastest(candidates, target, SELECTION_SIZE)
        if point not in results:
            point['targets'] = []
            results.append(point)
        point['targets'].append(target)
    return results


def tuning_roads():
    return np.concatenate((roads(TUNE, 128), stress_roads(TUNE + 128, 64)))


def fit_seed(seed):
    tuning = tuning_roads()
    for reward, arch in itertools.product(REWARDS, ACTORS):
        tag = f'{arch}-{reward}-s{seed}'
        paths = fit(tag, arch, reward, seed)
        results = operating_points(select(paths, tuning))
        (WORK / tag / 'selection.json').write_text(json.dumps(results, indent=2) + '\n')
        print(f'{tag} locked: {len(results)} operating points', flush=True)


def extend_selection(choices, tuning):
    # Some drivers hit the initial trim limit. Extend every run's safest
    # snapshot equally before opening the reporting set, not just the radio runs.
    safe = fastest(choices, TARGETS[-1], SELECTION_SIZE)
    extra = select([safe['snapshot']], tuning, trims=(-0.1, -0.125, -0.15, -0.175, -0.2),
                   targets=(TARGETS[-1],))
    return operating_points(choices + extra)


def lock_choices():
    tuning = tuning_roads()
    locked = []
    for arch, seed, reward in itertools.product(ACTORS, SEEDS, REWARDS):
        tag = f'{arch}-{reward}-s{seed}'
        choices = json.loads((WORK / tag / 'selection.json').read_text())
        for point in extend_selection(choices, tuning):
            locked.append((arch, seed, reward, point))
    (WORK / 'locked.json').write_text(json.dumps(locked, indent=2, allow_nan=False) + '\n')
    print(f'Locked {len(locked)} settings before reporting', flush=True)
    return locked


def play(team, channel, shuffle=None, observe=None, *, first_seed=REPORT):
    # Bounded native memory and equal chunk sizes for ordinary and shuffled runs.
    outcomes, durations = [], []
    for start in range(first_seed, first_seed + REPORT_SIZE, 512):
        status, ticks = drive_stages(team, channel, roads(start, 512), observe, shuffle=shuffle)
        outcomes.append(status)
        durations.append(ticks)
    return np.concatenate(outcomes), np.concatenate(durations)


def intervention(team, channel, status, ticks, *, first_seed=REPORT):
    swapped, times = play(team, channel, np.random.default_rng(42), first_seed=first_seed)
    both = (status == FINISHED) & (swapped == FINISHED)
    return dict(**metrics(swapped, times), shared=int(both.sum()),
                paired_loss_s=float((times[both] - ticks[both]).mean() / TICKS_PER_SECOND) if both.any() else None,
                capped_loss_s=float((score_seconds(swapped, times) - score_seconds(status, ticks)).mean()))


def model_name(arch, seed, reward, choice):
    return f"{arch}-{reward}-s{seed}-u{choice['update']}-g{choice['gain']}-t{choice['trim']}.pt"


def measure(arch, seed, reward, choice, *, first_seed=REPORT, models=MODELS, groups=None):
    team, channel, saved = apply(choice)
    name = model_name(arch, seed, reward, choice)
    saved['team'] = team.state_dict()
    saved['calibration'] = {'gain': choice['gain'], 'trim': choice['trim']}
    saved['precalibration_validation'] = saved.pop('validation')
    torch.save(saved, models / name)
    counts = np.zeros(2, np.int64)

    def count_bits(env, active):
        if env.due.any():
            counts[:] += np.bincount(env.symbols[active & (env.due != 0)], minlength=2)

    packets = team.sender is not None or channel.mode == 'brake-signed'
    status, ticks = play(team, channel, observe=count_bits if packets else None, first_seed=first_seed)
    point = dict(arch=arch, seed=seed, reward=reward, update=choice['update'], gain=choice['gain'],
                 trim=choice['trim'], targets=choice['targets'], validationFinished=choice['finished'],
                 validationSeconds=choice['seconds'], **metrics(status, ticks))
    if groups is not None:
        point['groups'] = {name: metrics(status[mask], ticks[mask]) for name, mask in groups.items()}
    if packets:
        point['symbols'] = counts.tolist()
        if TARGETS[-1] in choice['targets']:
            point['shuffled'] = intervention(team, channel, status, ticks, first_seed=first_seed)
    return point


def publish():
    MODELS.mkdir(parents=True, exist_ok=True)
    points = [measure(*config) for config in lock_choices()]
    mark_frontier(points)
    result = dict(roads=REPORT_SIZE, firstSeed=REPORT, validationRoads=SELECTION_SIZE, points=points)
    Path('web/frontier.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(f'Reported {len(points)} frozen operating points on {REPORT_SIZE} roads')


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
