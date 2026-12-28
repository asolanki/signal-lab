"""Select a solo driver on validation roads, then benchmark the frozen winner separately."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from train import (Channel, FINISHED, OUTCOMES, TICKS_PER_SECOND, Team, VALIDATION_EPISODES,
                   VALIDATION_SEED_START, drive_stages, evaluate, hairpin_seeds, score_seconds)

# Above previous validation, well below the blind block. No final-test seeds here.
SCREEN_START = VALIDATION_SEED_START + 1024
BENCHMARK_START = VALIDATION_SEED_START + 2**20
BENCHMARK_SIZE = 10_000


def roads(start, count):
    return np.arange(start, start + count, dtype=np.uint32)


def stress_roads(start, count, *, road_profile='classic'):
    # Include long approaches where the driver has time to build up speed.
    turns = hairpin_seeds(roads(start, count * 64), radius=20, approach=0, road_profile=road_profile)
    fast = hairpin_seeds(roads(start + count * 64, count * 256), radius=20, approach=130, road_profile=road_profile)
    if min(len(turns), len(fast)) < count // 2:
        raise RuntimeError('Not enough tight turns in the requested validation block')
    return np.concatenate((turns[:count // 2], fast[:count // 2]))


def load_driver(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    channel = Channel(**saved['channel'])
    if channel.mode != 'local':
        raise ValueError(f'{path} is not a solo driver')
    return Team.from_checkpoint(saved), channel, saved


def screen(paths, start, count):
    seeds = np.concatenate((roads(start, count), stress_roads(start + count, count)))
    for path in paths:
        team, channel, _ = load_driver(path)
        status, ticks = drive_stages(team, channel, seeds)
        misses = status != FINISHED
        yield {
            'path': str(path), 'roads_per_set': count,
            'ordinary_misses': int(misses[:count].sum()), 'stress_misses': int(misses[count:].sum()),
            'ordinary_score_s': float(score_seconds(status[:count], ticks[:count]).mean()),
        }


def rank(result):
    # Reliability first; do not optimize the pace for a distribution made of hairpins.
    return result['ordinary_misses'] + result['stress_misses'], result['ordinary_score_s']


def select(snapshots, output):
    groups = defaultdict(list)
    for path in sorted(snapshots.glob('*.pt')):
        record = torch.load(path, map_location='cpu', weights_only=True)
        groups[record['seed'], record['hairpin_fraction']].append((record['validation']['finish_rate'], path))
    if not groups:
        raise ValueError(f'No snapshots in {snapshots}')
    # First retain the highest completion tier on the original 64 per training run.
    eligible = {}
    for group, records in groups.items():
        best = max(rate for rate, _ in records)
        eligible.update({str(path): group for rate, path in records if rate == best})
    finalists = {}
    for result in screen(eligible, SCREEN_START, 128):
        group = eligible[result['path']]
        if group not in finalists or rank(result) < rank(finalists[group]):
            finalists[group] = result
    # Re-rank one finalist per training run on a disjoint, larger set.
    paths = [item['path'] for item in finalists.values()]
    ranking = sorted(screen(paths, SCREEN_START + 65536, 512), key=rank)
    winner = ranking[0]['path']
    output.parent.mkdir(exist_ok=True, parents=True)
    copyfile(winner, output)
    return {'screened': len(eligible), 'finalists': ranking, 'selected': winner}


@torch.no_grad()
def set_pedal(head, weight, bias, gain, trim):
    """Fold tanh(gain * (pedal_logit + trim)) into the existing pedal row."""
    torch.mul(weight, gain, out=head.weight[1])
    head.bias[1] = (bias + trim) * gain


def calibrate(source, output, gain, trim):
    if output.resolve() == source.resolve():
        raise ValueError('Keep the original PPO checkpoint separate')
    team, channel, saved = load_driver(source)
    head = team.driver.mean
    set_pedal(head, head.weight[1], head.bias[1].item(), gain, trim)
    saved['team'] = team.state_dict()
    saved['calibration'] = {'source': str(source), 'gain': gain, 'trim': trim}
    saved['validation'] = evaluate(team, channel, VALIDATION_EPISODES, seed_start=VALIDATION_SEED_START)
    output.parent.mkdir(exist_ok=True, parents=True)
    torch.save(saved, output)
    return {**saved['calibration'], **saved['validation']}


def benchmark(path):
    team, channel, saved = load_driver(path)
    seeds = roads(BENCHMARK_START, BENCHMARK_SIZE)
    # Bound memory: a native instance includes its own full road mesh.
    batches = [drive_stages(team, channel, seeds[i:i+512]) for i in range(0, len(seeds), 512)]
    status, ticks = (np.concatenate(values) for values in zip(*batches))
    finished = status == FINISHED
    times = ticks[finished] / TICKS_PER_SECOND
    return {
        'checkpoint': str(path), 'seed': saved['seed'], 'update': saved['updates'],
        'start': BENCHMARK_START, 'stages': len(seeds), 'finishes': int(finished.sum()),
        'mean_finish_s': float(times.mean()) if times.size else None,
        'mean_capped_s': float(score_seconds(status, ticks).mean()),
        'p95_finish_s': float(np.percentile(times, 95)) if times.size else None,
        'misses': {str(seed): OUTCOMES[outcome] for seed, outcome in zip(seeds[~finished], status[~finished])},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    selection = commands.add_parser('select')
    selection.add_argument('snapshots', type=Path)
    selection.add_argument('output', type=Path)
    tuning = commands.add_parser('calibrate')
    tuning.add_argument('source', type=Path)
    tuning.add_argument('output', type=Path)
    tuning.add_argument('--gain', type=float, required=True)
    tuning.add_argument('--trim', type=float, required=True)
    commands.add_parser('benchmark').add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    if args.command == 'select':
        result = select(args.snapshots, args.output)
    elif args.command == 'calibrate':
        result = calibrate(args.source, args.output, args.gain, args.trim)
    else:
        result = benchmark(args.checkpoint)
    print(json.dumps(result, indent=2, allow_nan=False))
