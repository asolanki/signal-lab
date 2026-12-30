"""make native; OMP_NUM_THREADS=1 uv run --group search raw_sender.py fit
Repeat with transfer, then publish. No braking model or teacher during training.
Repeat all three with --race for the two small senders with a population tournament.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

import governor as gov
from curriculum import CONTINUATION, batches, choose, rank_training
from frontier import REPORT_SIZE, SELECTION_SIZE
from optimizer_study import CAR, FLOOR, PER_GENERATION, POPULATION, PROFILE, policy, search
from train import Batch, TRAIN_SEEDS, VALIDATION_SEED_START, drive_stages, positive

WORK = Path('build/raw-sender')
REPORT = VALIDATION_SEED_START + 2**29 + 2**24
RADIO = gov.CHANNELS['bit']
# Input count and whether to share the threshold neuron with a left-right reflection.
ARMS = {'point': (3, False), 'point-mirror': (3, True), 'map': (59, False), 'map-mirror': (59, True)}
SENSORS = {**ARMS, 'xy': (2, True)}
AFFINE, MIRRORED, CHORD = 0, 1, 2  # enum SearchHead in src/batch.c


class RawSender(nn.Module):
    def __init__(self, coefficients, head):
        super().__init__()
        self.w = torch.as_tensor(coefficients, dtype=torch.float32).double()
        self.head = head

    def greedy(self, planner):
        # The frame ends with x140, y140, speed. In XY mode speed is never read.
        if self.head == CHORD:
            return torch.hypot(planner[:, -3].double(), planner[:, -2].double()) >= self.w[0]
        if len(self.w) == 1:
            return planner[:, -2] >= self.w[0]
        inputs = len(self.w) - 1
        x = sensor_columns(planner, inputs).double()
        if self.head == AFFINE:
            return x @ self.w[:-1] + self.w[-1] >= 0
        lateral = x[:, :-1:2] @ self.w[:-2:2]
        forward = x[:, 1::2] @ self.w[1:-1:2]
        if inputs % 2:
            forward += x[:, -1]*self.w[-2]
        return forward + lateral.abs() + self.w[-1] >= 0


def sensor_columns(frame, inputs):
    return frame[:, -inputs:] if inputs % 2 else frame[:, -inputs-1:-1]


def layout(arm):
    if arm in ('y', 'chord'):
        return 11, CHORD if arm == 'chord' else AFFINE
    inputs, mirror = SENSORS[arm]
    return inputs + 11, MIRRORED if mirror else AFFINE


def actor(weights, arm):
    width, head = layout(arm)
    assert len(weights) == width
    team, _ = policy(weights[:8])
    offsets = torch.tensor(weights[8:10], dtype=torch.float32)
    team.driver.mean = gov.Governor(team.driver.mean, 'bit', offsets)
    team.sender = RawSender(weights[10:], head)
    return team.eval(), RADIO


def population(env, weights, seeds, budget, results, *, arm):
    width, head = layout(arm)
    assert weights.shape[1] == width
    return env.lib.rally_batch_raw(env.handle, len(weights), weights, len(seeds), seeds, budget,
                                   results, weights.shape[1], head)


def reference(local, seed):
    """Unlabeled training frames to set the scale of threshold mutations."""
    frames = []

    def capture(env, active):
        if env.due.any():
            frames.append(env.preview(active & (env.due != 0)))

    roads = np.random.default_rng(seed + 300000).integers(*TRAIN_SEEDS, 32, dtype=np.uint32)
    team, _ = policy(local)
    _, ticks = drive_stages(team, RADIO, roads, capture)
    return np.concatenate(frames).astype(np.float64), int(ticks.sum())


def encode(z, *, local, frames, mirror):
    # Evolve two interchangeable pedal offsets, a raw projection and a bias.
    # Express bias in SDs of its projection so an initial population isn't
    # mostly constant bits. Fold it into one intercept before racing.
    candidates = np.atleast_2d(z)
    w = candidates[:, 2:-1]
    if mirror:
        lateral = frames[:, :-1:2] @ w[:, :-1:2].T
        scores = np.abs(lateral) + frames[:, 1::2] @ w[:, 1::2].T
        if frames.shape[1] % 2:
            scores += frames[:, -1:] * w[:, -1]
    else:
        scores = frames @ w.T
    bias = candidates[:, -1]*scores.std(axis=0) - scores.mean(axis=0)
    deployed = np.empty((len(candidates), len(local) + z.shape[-1]), np.float32)
    deployed[:, :8] = local
    deployed[:, 8:10] = candidates[:, :2]*.6
    deployed[:, 10:-1] = w
    deployed[:, -1] = bias
    return deployed[0] if z.ndim == 1 else deployed


def threshold(z, *, local, mean, std):
    """Only vary the cutoff and two pedal responses. No direction prior on the pedal."""
    candidates = np.atleast_2d(z)
    deployed = np.empty((len(candidates), 11), np.float32)
    deployed[:, :8] = local
    deployed[:, 8:10] = candidates[:, :2]*.6
    deployed[:, 10] = mean + std*candidates[:, 2]
    return deployed[0] if z.ndim == 1 else deployed


def tournament(seed, pack, run, stream, *, inputs=3):
    """Successive halving by a factor of eight. Race both label assignments.

    One offset stays near the working local controller, the other explores a
    large boost. The classifier is random; no samples are marked safe or unsafe.
    """
    rng = np.random.default_rng(400000 + seed)
    candidates = rng.standard_normal((2048, 6))
    candidates[:, 0] *= .3
    candidates[:, 1] = rng.uniform(1., 7., len(candidates))
    candidates[::2, :2] = candidates[::2, 1::-1].copy()
    # Keep the same randomized pedal pair and standardized bias draw across arms.
    if inputs == 1:
        candidates = candidates[:, [0, 1, 5]]
    elif inputs == 2:
        candidates = np.delete(candidates, -2, axis=1)
    ticks = 0
    with Batch(1, RADIO, gov.PENALTY, car=CAR, road_profile=PROFILE) as env:
        for count in (4, 16, 64):
            pool = next(stream)
            seeds = np.concatenate((pool[:3*count//4], pool[-count//4:]))
            results = np.empty((len(candidates), count, 3), np.float32)
            spent = run(env, pack(candidates), seeds, CONTINUATION-ticks, results)
            assert spent > 0
            ticks += spent
            order = rank_training(results, False)
            candidates = candidates[order[:len(candidates)//8]]
    return candidates, ticks


def fit(job, *, race=False):
    arm, seed, local = job
    started = time.perf_counter()
    inputs, mirror = SENSORS[arm]
    frames, warmup = reference(local, seed)
    pack = partial(encode, local=local, frames=sensor_columns(frames, inputs), mirror=mirror)
    run = partial(population, arm=arm)
    start = np.zeros(inputs+3)
    incumbent = pack(start).tolist()
    stream = batches(200000 + seed, False)
    points, raced = [], 0
    if race:
        finalists, raced = tournament(seed, pack, run, stream)
        start = finalists[0]
        points.extend(dict(weights=w.tolist(), iteration=0, ticks=warmup+raced, source='tournament')
                      for w in pack(finalists))
    snaps = search(start, RADIO, 200000 + seed, stream.__next__, partial(rank_training, parent=False),
                   bends_only=False, budget=CONTINUATION, start_ticks=warmup+raced,
                   sigma=.125 if race else 1., encode=pack, run=run)
    for ticks, iteration, center, winner in snaps:
        for label, weights in [('mean', center), ('winner', winner)]:
            points.append(dict(weights=weights, iteration=iteration, ticks=ticks, source=label))
    elapsed = time.perf_counter() - started
    pick = choose(points, RADIO, incumbent, actor=partial(actor, arm=arm),
                  screen=gov.SCREEN, select=gov.SELECT, run=run)
    result = dict(arm=arm, seed=seed, trainingSeconds=round(elapsed, 2), referenceTicks=warmup,
                  tournamentTicks=raced, usedTicks=ticks, iterations=iteration, validation=pick)
    work = WORK / 'race' if race else WORK
    (work / f'{arm}-{seed}.json').write_text(json.dumps(result, allow_nan=False))
    print(f'{arm} s{seed}: {pick["source"]} {pick["finished"]}/{SELECTION_SIZE} '
          f'at {pick["seconds"]:.3f}s validation, {elapsed:.1f}s training', flush=True)
    return result


def swaps(saved, cohort):
    local = saved['validation']['weights'][:8]
    seen = set()
    for donor in cohort:
        if donor['arm'] != saved['arm']:
            continue
        offsets = donor['validation']['weights'][8:10]
        sender = donor['validation']['weights'][10:]
        higher = int(offsets[1] > offsets[0])
        # Twelve choices per donor, matching the original calibration budget.
        # Never change the classifier, and do not assume which bit is faster.
        for gain, trim in product((1., .8, 1.2), (0., -.04, -.08, -.12)):
            tuned = offsets.copy()
            tuned[higher] *= gain
            tuned[1-higher] += trim
            params = tuple(tuned + sender)
            if params not in seen:
                seen.add(params)
                yield dict(weights=local + list(params), donor=donor['seed'], gain=gain, trim=trim)


def transfer(saved, cohort):
    weights = saved['validation']['weights']
    untouched = weights[:8] + [0.]*(len(weights)-8)
    return gov.calibrate(saved, list(swaps(saved, cohort)), untouched, RADIO, actor,
                         partial(population, arm=saved['arm']), gov.TUNE, gov.LOCK)


def evaluate(saved):
    replay = actor if saved['arm'] in ARMS else gov.actor
    return gov.evaluate(saved, replay=replay, first_seed=REPORT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['fit', 'transfer', 'publish'])
    parser.add_argument('--race', action='store_true', help='race random initial policies before CMA-ES')
    parser.add_argument('--workers', type=positive, default=min(9, os.cpu_count() or 1))
    args = parser.parse_args()
    work = WORK / 'race' if args.race else WORK
    work.mkdir(exist_ok=True, parents=True)
    drivers = gov.sources()
    raw = {a: v for a, v in ARMS.items() if not args.race or v[0] == 3}
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        if args.stage == 'fit':
            jobs = [(arm, seed, w) for arm in raw for seed, w in drivers.items()]
            results = list(pool.map(partial(fit, race=args.race), jobs))
        elif args.stage == 'transfer':
            locked = json.loads((work/'fit.json').read_text())
            results = list(pool.map(partial(transfer, cohort=locked), locked))
        else:
            locked = json.loads((work/'transfer.json').read_text())
            # The second schedule uses the same saved comparison scores as the first.
            baseline = [] if args.race else [
                {k: p[k] for k in ('arm', 'seed', 'validation', 'transfer')}
                for p in json.loads(Path('runs/governor.json').read_text())['points']]
            arms = set(raw) | {p['arm'] for p in baseline}
            assert {(p['arm'], p['seed']) for p in locked + baseline} == {(a, s) for a in arms for s in drivers}
            assert all(p['transfer']['weights'][:8] == drivers[p['seed']] for p in locked + baseline)
            results = list(pool.map(evaluate, locked + baseline))
    if args.stage == 'publish':
        study = dict(car=CAR, profile=PROFILE, budget=CONTINUATION, population=POPULATION,
                     roadsPerGeneration=PER_GENERATION, validationRoads=SELECTION_SIZE, floor=FLOOR,
                     firstSeed=REPORT, roads=REPORT_SIZE, arms=raw, points=results)
        path = Path('runs/raw-race.json' if args.race else 'runs/raw-sender.json')
        path.write_text(json.dumps(study, indent=2, allow_nan=False) + '\n')
    else:
        (work / f'{args.stage}.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n')
    print(f'Finished {args.stage}: {len(results)} policies.', flush=True)


if __name__ == '__main__':
    main()
