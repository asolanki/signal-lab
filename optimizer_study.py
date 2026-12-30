"""make native; OMP_NUM_THREADS=1 uv run --group search optimizer_study.py fit
Then: OMP_NUM_THREADS=1 uv run optimizer_study.py publish
Repeat both commands with --controls for the post-shortcut follow-up.

Reuse the earlier mirror8 wiring. Optimize the coefficients from scratch.
All selection and reporting uses the ordinary greedy PyTorch driver and simulator.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from compact_study import CAR, SHARP
from frontier import REPORT_SIZE, SELECTION_SIZE, fastest, metrics
from power_study import FLOOR, SEEDS
from reliability import roads
from sprint_study import PROFILE
from straight_probe import BEFORE, race
from train import (Batch, Channel, Exploration, LEARNING_RATE, Rollout, Team, TRAIN_SEEDS,
                   VALIDATION_SEED_START, drive_stages, positive, score_seconds, update)

WORK = Path('build/optimizer')
REPORT_PATH = Path('runs/optimizer.json')
SCREEN = VALIDATION_SEED_START + 2**29
SELECT, REPORT = SCREEN + 2**16, SCREEN + 2**17
LOCAL = Channel('local', 0, 0)
RADIO = Channel('waypoint', 1, 400, 140)
PENALTY = .02  # frontier.train_snapshots, including the previous sprint study
ENVS, HORIZON, UPDATES = 64, 128, 1300
BUDGET = ENVS * HORIZON * UPDATES
INTERVAL = 100 * ENVS * HORIZON
POPULATION, PER_GENERATION, SIGMA = 10, 64, .5
ARMS = ('ppo-bit', 'ppo', 'cma', 'cma-bit', 'cma-reward', 'ppo-cool')
CONTROLS = ('cma-reward-bit', 'cma-bends', 'cma-bends-bit')
LABELS = ('steer35', 'steer15', 'pedal75', 'pedal35', 'pedal15', 'pedal0',
          'speed', 'bias', 'pedalBit', 'right140', 'forward140', 'senderBias')


class MirrorHead(nn.Module):
    """Eight free numbers. A signed bit may shift the pedal, never steer."""

    def __init__(self, head):
        super().__init__()
        a, b = head.weight.detach()
        values = [(a[1]-a[5])/2, (a[2]-a[4])/2, (b[0]+b[6])/2, (b[1]+b[5])/2,
                  (b[2]+b[4])/2, b[3], b[7], head.bias[1]]
        if head.in_features == 12:
            values.append(b[11])
        self.free = nn.Parameter(torch.stack(values))

    def forward(self, x):
        w = self.free
        steer = w[0]*(x[..., 1]-x[..., 5]) + w[1]*(x[..., 2]-x[..., 4])
        pedal = (w[2]*(x[..., 0]+x[..., 6]) + w[3]*(x[..., 1]+x[..., 5])
                 + w[4]*(x[..., 2]+x[..., 4]) + w[5]*x[..., 3] + w[6]*x[..., 7] + w[7])
        if len(w) == 9:
            pedal = pedal + w[8]*x[..., 11]
        return torch.stack((steer, pedal), -1)


def initial(seed, channel):
    torch.manual_seed(seed)
    team = Team(channel, 0, car=CAR, road_profile=PROFILE, sender_temperature=SHARP)
    team.driver.mean = MirrorHead(team.driver.mean)
    return team


def parameters(team):
    values = team.driver.mean.free.detach().tolist()
    if team.sender is not None:
        values.extend(team.sender.logits.weight.detach()[0].tolist())
        values.append(team.sender.logits.bias.item())
    return values


@torch.no_grad()
def policy(values):
    channel = RADIO if len(values) == 12 else LOCAL
    team = initial(0, channel)
    x = torch.as_tensor(values, dtype=torch.float32)
    team.driver.mean.free.copy_(x[:len(team.driver.mean.free)])
    if team.sender is not None:
        team.sender.logits.weight.copy_(x[9:11])
        team.sender.logits.bias.copy_(x[11:])
    return team.eval(), channel


def ppo(team, channel, seed, cool):
    optimizer = torch.optim.Adam(team.parameters(), lr=LEARNING_RATE, eps=1e-5)
    torch.manual_seed(seed)
    sender_rng = torch.Generator().manual_seed(seed + 2**32 + 1)
    with Batch(ENVS, channel, PENALTY, car=CAR, road_profile=PROFILE) as env:
        roll = Rollout(env, team, HORIZON, seed, sender_rng=sender_rng)
        for step in range(1, UPDATES + 1):
            if cool:
                roll.exploration = Exploration(scale=1 - .9*(step-1)/(UPDATES-1))
            roll.collect()
            update(team, optimizer, roll)
            ticks = step * ENVS * HORIZON
            if ticks % INTERVAL == 0:
                yield dict(ticks=ticks, iteration=step, weights=parameters(team))


def rank_population(results, shaped):
    status, ticks, reward = results.transpose(2, 0, 1)
    # At initialization, an entire generation can miss every corner. Break
    # exact capped-time ties by simulator return rather than sampling order.
    cost = -reward.mean(axis=1, dtype=np.float64)
    if shaped:
        return np.argsort(cost, kind='stable')
    return np.lexsort((cost, score_seconds(status, ticks).mean(axis=1)))


def population(env, weights, seeds, budget, results):
    run = env.lib.rally_batch_govern if weights.shape[1] == 14 else env.lib.rally_batch_search
    return run(env.handle, len(weights), weights, len(seeds), seeds, budget, results)


def search(start, channel, seed, draw, rank, *, bends_only, budget, sigma, encode=None, run=population,
           start_ticks=0, every_generation=False):
    """Yield completed CMA generations, by default at fixed tick intervals."""
    from cmaes import CMA

    strategy = CMA(mean=np.array(start), sigma=sigma, seed=seed, population_size=POPULATION)
    results = np.empty((POPULATION, PER_GENERATION, 3), np.float32)
    used, mark = start_ticks, INTERVAL
    with Batch(PER_GENERATION if bends_only else 1, channel, PENALTY, car=CAR, road_profile=PROFILE) as env:
        while used < budget:
            candidates = np.stack([strategy.ask() for _ in range(POPULATION)])
            seeds = draw()
            weights = encode(candidates) if encode else candidates.astype(np.float32)
            spent = run(env, weights, seeds, budget-used, results)
            if spent < 0:
                break  # skip the incomplete final population
            used += spent
            # The follow-up still races and pays for every road. Omit only
            # straight-only outcomes from both fitness and its tie-breaker.
            if bends_only:
                env.reset(seeds)
                ranked = results[:, env.openings() != 600]
            else:
                ranked = results
            order = rank(ranked)
            strategy.tell([(candidates[i], place) for place, i in enumerate(order)])
            winner = weights[order[0]] if encode else candidates[order[0]]
            if every_generation or used >= mark:
                center = encode(strategy.mean) if encode else strategy.mean
                yield used, strategy.generation, center.tolist(), winner.tolist()
                mark += INTERVAL
    if not every_generation and mark <= budget:
        center = encode(strategy.mean) if encode else strategy.mean
        yield used, strategy.generation, center.tolist(), winner.tolist()


def evolve(team, channel, seed, shaped, *, bends_only=False):
    rng = np.random.default_rng(seed)

    def draw():
        return rng.integers(*TRAIN_SEEDS, PER_GENERATION, dtype=np.uint32)

    snapshots = search(parameters(team), channel, seed, draw, lambda r: rank_population(r, shaped),
                       bends_only=bends_only, budget=BUDGET, sigma=SIGMA)
    for ticks, generation, weights, _ in snapshots:
        yield dict(ticks=ticks, iteration=generation, weights=weights)


def select(snapshots):
    def evaluate(p, seeds):
        return {**p, **metrics(*drive_stages(*policy(p['weights']), seeds))}

    screen = roads(SCREEN, 256)
    shortlist = [evaluate(p, screen) for p in snapshots]
    shortlist.sort(key=lambda p: (-p['finished'], p['seconds'] or float('inf')))
    validation = roads(SELECT, SELECTION_SIZE)
    return fastest([evaluate(p, validation) for p in shortlist[:3]], FLOOR, SELECTION_SIZE)


def fit(trial):
    arm, seed = trial
    channel = RADIO if arm.endswith('-bit') else LOCAL
    team = initial(seed, channel)
    start = time.perf_counter()
    if arm.startswith('ppo'):
        snapshots = list(ppo(team, channel, seed, arm == 'ppo-cool'))
    else:
        snapshots = list(evolve(team, channel, seed, arm.startswith('cma-reward'),
                                bends_only=arm.startswith('cma-bends')))
    seconds = time.perf_counter() - start
    assert len(snapshots) == BUDGET // INTERVAL
    pick = select(snapshots)
    result = dict(arm=arm, seed=seed, trainingSeconds=round(seconds, 2), usedTicks=snapshots[-1]['ticks'],
                  iterations=snapshots[-1]['iteration'], validation=pick)
    (WORK / f'{arm}-{seed}.json').write_text(json.dumps(result, allow_nan=False))
    print(f'{arm} s{seed} trained in {seconds:.1f}s, validation {pick["finished"]}/{SELECTION_SIZE}'
          f' at {pick["seconds"]} s', flush=True)
    return result


def score(team, channel, seeds, **kwargs):
    status, ticks = drive_stages(team, channel, seeds, **kwargs)
    return dict(**metrics(status, ticks), cappedSeconds=float(score_seconds(status, ticks).mean()))


@torch.no_grad()
def clear_approach(team, channel, entries):
    """Substitute the sender's straight-road symbol only upstream of the gate.

    The driver starts centered and the bit cannot steer. On a clear approach
    the 140 m waypoint is therefore (0, 1), independent of speed. Leave the
    initial silence, the actual packet queue and all later readings intact.
    """
    clear = 1 if team.sender.greedy(torch.tensor([[0., 1.]])).item() else -1
    gate = np.abs(entries) - BEFORE
    track = np.empty((len(entries), 2), np.float32)
    changed = np.zeros(len(entries), bool)

    def substitute(env, active):
        env.lib.rally_batch_track(env.handle, track)
        bit = env.driver[:, -1]
        mask = active & (track[:, 0] < gate) & (bit == -clear)
        changed[mask] = True
        bit[mask] = clear

    seeds = np.full(len(entries), VALIDATION_SEED_START, np.uint32)
    outcome = drive_stages(team, channel, seeds, substitute, entries=entries)
    return dict(clear=clear, changed=int(changed.sum()), **metrics(*outcome))


@torch.no_grad()
def report(saved, *, first_seed=REPORT):
    team, channel = policy(saved['validation']['weights'])
    seeds = roads(first_seed, REPORT_SIZE)
    symbols = np.zeros(2, np.int64)

    def count(env, active):
        if env.due.any():
            symbols[:] += np.bincount(env.symbols[active & (env.due != 0)], minlength=2)

    actual = score(team, channel, seeds, observe=count if team.sender is not None else None)
    entries = np.array([0] + [d*sign for d in range(120, 221, 5) for sign in (-1, 1)], np.int32)
    result = dict(**saved, **actual, probe=race(team, channel, entries))
    if team.sender is not None:
        result['symbols'] = symbols.tolist()
        result['clearApproach'] = clear_approach(team, channel, entries[1:])
        result['shuffle'] = score(team, channel, seeds, shuffle=np.random.default_rng(0))
        team.sender.logits.weight.zero_()
        high = 1 if team.driver.mean.free[8] > 0 else -1
        for name, value in [('high', high), ('low', -high)]:
            team.sender.logits.bias.fill_(value)
            result[name] = score(team, channel, seeds)
    print(saved['arm'], saved['seed'], actual, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['fit', 'publish'])
    parser.add_argument('--controls', action='store_true', help='run only the follow-up arms')
    parser.add_argument('--workers', type=positive, default=min(9, os.cpu_count() or 1))
    args = parser.parse_args()
    arms = CONTROLS if args.controls else ARMS
    lock = WORK / ('controls.json' if args.controls else 'locked.json')
    output = REPORT_PATH.with_stem('optimizer-controls') if args.controls else REPORT_PATH
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if args.command == 'fit':
            WORK.mkdir(exist_ok=True, parents=True)
            picks = list(pool.map(fit, [(arm, seed) for arm in arms for seed in SEEDS]))
            lock.write_text(json.dumps(picks, indent=2, allow_nan=False))
        else:
            locked = json.loads(lock.read_text())
            points = list(pool.map(report, locked))
            study = dict(car=CAR, profile=PROFILE, budget=BUDGET, penalty=PENALTY, population=POPULATION,
                         roadsPerGeneration=PER_GENERATION, sigma=SIGMA, screen=SCREEN, select=SELECT,
                         validationRoads=SELECTION_SIZE, floor=FLOOR, firstSeed=REPORT, roads=REPORT_SIZE,
                         labels=LABELS, points=points)
            output.write_text(json.dumps(study, indent=2, allow_nan=False) + '\n')
            print(f'Reported {len(points)} frozen policies.', flush=True)


if __name__ == '__main__':
    main()
