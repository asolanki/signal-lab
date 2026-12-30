"""make native; OMP_NUM_THREADS=1 uv run --locked --group search scratch.py

Open /training.html on the rally server. Independent CMA-ES searches, no checkpoints
or previous study results as inputs. All evaluation splits are development only.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from functools import partial
from itertools import islice
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import torch

import championship as champ
from curriculum import STRESS, batches, rank_training, screen_roads
from optimizer_study import (CAR, LOCAL, PER_GENERATION, POPULATION, PROFILE, SIGMA,
                             initial, parameters, policy, search)
from raw_sender import actor
from reliability import roads
from speed_study import dump
from straight_probe import race as straight_race
from train import MAP_RANGE, TICKS_PER_SECOND, VALIDATION_SEED_START, drive_stages, positive

SEEDS = range(100, 108)
GENERATIONS, DNF = 128, 6000
SOLO, JOINT = 'solo', 'joint'
SCREEN = VALIDATION_SEED_START + 2**29 + 2**26
SELECT, REPORT, PROBE = (SCREEN + i*2**16 for i in (1, 2, 3))
N_SELECT, N_REPORT, N_PROBE = 4096, 16384, 2048
LIVE = Path('web/training.json')


def encode(z):
    """Eight free local weights; joint adds a signed gain and cutoff in metres."""
    weights = z.astype(np.float32)
    if weights.shape[-1] == 10:
        weights[..., 8] *= 2
        # Smooth distance below 140 m; avoid a permanently silent initial
        # population. The gain is signed; neither interpretation is enforced.
        weights[..., 9] = MAP_RANGE - np.logaddexp(0., z[..., 9])
    return weights


def deploy(weights):
    # Existing CHORD ABI has two offset slots. Silence and 0 both add nothing.
    w = np.asarray(weights, np.float32)
    if w.shape[-1] == 8:
        return w
    out = np.empty((*w.shape[:-1], 11), np.float32)
    out[..., :8] = w[..., :8]
    out[..., 8] = 0
    out[..., 9] = w[..., 8]
    out[..., 10] = w[..., 9] / MAP_RANGE
    return out


def rank(results):
    # Most random drivers never finish. Credit progress only on exact score ties.
    return np.lexsort((-results[..., 2].mean(axis=1, dtype=np.float64), champ.total_ticks(results, DNF)))


def evaluate(arm, points, seeds):
    return champ.race('solo' if arm == SOLO else 'chord',
                      [dict(weights=deploy(p['weights'])) for p in points], seeds)


class Board:
    """One atomic snapshot for the browser. Never publish partially written JSON."""
    def __init__(self, jobs, workers):
        self.lock = threading.Lock()
        self.start = time.perf_counter()
        self.last = 0.
        self.rows = {(s, a): dict(seed=s, arm=a, phase='queued', history=[]) for s, a in jobs}
        self.data = dict(workers=workers, generations=GENERATIONS, stages=PER_GENERATION,
                         population=POPULATION, stress=STRESS, dnf=DNF, rows=list(self.rows.values()))
        self.phase('training')

    def phase(self, name):
        with self.lock:
            self.data['phase'] = name
            self.save()

    def heartbeat(self, stop):
        while not stop.wait(3):
            with self.lock:
                if time.perf_counter()-self.last > 2:
                    self.save()

    def save(self):
        self.last = time.perf_counter()
        self.data['elapsed'] = round(self.last-self.start, 2)
        self.data['updated'] = time.time()
        tmp = LIVE.with_suffix('.tmp')
        tmp.write_text(json.dumps(self.data, allow_nan=False, separators=(',', ':')))
        tmp.replace(LIVE)

    def update(self, job, sample=None, **values):
        with self.lock:
            row = self.rows[job]
            row.update(values)
            if sample is not None:
                row['history'].append(sample)
            if time.perf_counter()-self.last >= .5:
                self.save()


def fit(job, *, starts, board, warmup):
    seed, arm = job
    board.update(job, phase='training')
    start = starts[seed] if arm == SOLO else np.r_[starts[seed], 0., 0.]
    channel, run = champ.runner('solo' if arm == SOLO else 'chord')
    stream = batches(seed, True)
    begun = time.perf_counter()
    native_seconds = 0.
    points = []

    def simulate(env, weights, seeds, budget, results):
        nonlocal native_seconds
        deployed = deploy(weights)
        t = time.perf_counter()
        n = run(env, deployed, seeds, budget, results)
        native_seconds += time.perf_counter()-t
        return n

    generation = 0

    def order(results):
        nonlocal generation
        generation += 1
        # A race-time tie-break rewards flooring it down the straight before
        # anyone has learned to turn. First prefer getting further on failures.
        indices = rank_training(results, parent=True) if generation <= warmup else rank(results)
        best = champ.summary(results[indices[0]], DNF)
        board.update(job, [best['misses'], best['seconds']])
        return indices

    history = search(start, channel, seed, stream.__next__, order, bends_only=False,
                     budget=GENERATIONS*POPULATION*PER_GENERATION*60*TICKS_PER_SECOND,
                     sigma=SIGMA, encode=encode, run=simulate, every_generation=True)
    try:
        for ticks, gen, mean, winner in islice(history, GENERATIONS):
            board.update(job, ticks=ticks)
            if gen % 8 == 0:
                for source, w in [('mean', mean), ('winner', winner)]:
                    points.append(dict(generation=gen, source=source, weights=w))
    finally:
        history.close()
    assert gen == GENERATIONS
    elapsed = time.perf_counter()-begun
    board.update(job, phase='trained')
    print(f'{arm} #{seed}: {ticks:,} ticks, {elapsed:.1f}s', flush=True)
    return dict(seed=seed, arm=arm, trainingTicks=ticks, seconds=elapsed,
                nativeSeconds=native_seconds, start=encode(start).tolist(), points=points)


def select(row, *, screen, board):
    arm = row['arm']
    job = row['seed'], arm
    board.update(job, phase='screening')
    points = row.pop('points')
    results = evaluate(arm, points, screen)
    finalists = [dict(**points[i], screen=champ.summary(results[i], DNF)) for i in rank(results)[:3]]
    board.update(job, phase='validating')
    valid = evaluate(arm, finalists, roads(SELECT, N_SELECT))
    for p, r in zip(finalists, valid):
        p['validation'] = champ.summary(r, DNF)
    pick = finalists[rank(valid)[0]]
    board.update(job, phase='locked', metric=pick['validation'], count=N_SELECT)
    return dict(**row, pick=pick)


def report(row, *, offset):
    seed, arm, pick = row['seed'], row['arm'], row['pick']
    result = evaluate(arm, [pick], roads(REPORT + offset, N_REPORT))[0]
    score = champ.summary(result, DNF)
    weights = deploy(pick['weights'])
    team, channel = policy(weights) if arm == SOLO else actor(weights, 'chord')
    entries = np.array([0]+[d*s for d in range(120, 221, 5) for s in (-1, 1)], np.int32)
    turns = straight_race(team, channel, entries)
    controls = {}
    if arm == JOINT:
        seeds = roads(PROBE + offset, N_PROBE)
        for label, rng in [('live', None), ('shuffled', np.random.default_rng(4321))]:
            outcomes = drive_stages(team, channel, seeds, shuffle=rng)
            controls[label] = champ.summary(np.column_stack(outcomes), DNF)
    print(f'{arm} #{seed}: {score}, {turns["peakMPH"]:.1f} mph', flush=True)
    return dict(**row, result=score, turns=turns, controls=controls)


def train(workers, warmup):
    offset = 2**18 if warmup else 0
    output = Path('runs/scratch-curriculum.json' if warmup else 'runs/scratch.json')
    jobs = [(seed, arm) for seed in SEEDS for arm in (SOLO, JOINT)]
    board = Board(jobs, workers)
    # Make identical local initial means before threads begin; no actor is inherited.
    starts = {seed: np.array(parameters(initial(seed, LOCAL))) for seed in SEEDS}
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=workers+1) as pool:
        heartbeat = pool.submit(board.heartbeat, stop)
        try:
            fitted = list(pool.map(partial(fit, starts=starts, board=board, warmup=warmup), jobs))
            seconds = time.perf_counter()-board.start
            ticks = sum(r['trainingTicks'] for r in fitted)
            races = len(jobs)*GENERATIONS*POPULATION*PER_GENERATION
            timing = dict(workers=workers, races=races, ticks=ticks, seconds=seconds,
                          racesPerSecond=races/seconds, ticksPerSecond=ticks/seconds)
            print('Training throughput:', timing, flush=True)
            board.data['timing'] = timing
            board.phase('validation')
            screen = screen_roads(True, SCREEN)
            locked = list(pool.map(partial(select, screen=screen, board=board), fitted))
            board.phase('evaluation')
            # The Torch control probes run a Python loop each tick. Isolate them
            # in processes; the native population search above releases the GIL.
            with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as probes:
                futures = [probes.submit(report, row, offset=offset) for row in locked]
                for future in as_completed(futures):
                    p = future.result()
                    board.update((p['seed'], p['arm']), phase='done', metric=p['result'], count=N_REPORT,
                                 peak=p['turns']['peakMPH'], turns=p['turns']['hairpins']['finished'])
                rows = [f.result() for f in futures]
            dump(output, dict(car=CAR, profile=PROFILE, generations=GENERATIONS, population=POPULATION,
                              warmup=warmup, roadsPerGeneration=PER_GENERATION, stress=STRESS, dnf=DNF,
                              timing=timing, screen=SCREEN, validation=[SELECT, N_SELECT],
                              report=[REPORT+offset, N_REPORT], probe=[PROBE+offset, N_PROBE],
                              elapsed=time.perf_counter()-board.start, points=rows))
            board.phase('complete')
        except (Exception, KeyboardInterrupt):
            board.phase('interrupted')
            raise
        finally:
            stop.set()
            heartbeat.result()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=positive, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--pace-from-start', action='store_true',
                        help='Reproduce the original no-curriculum comparison.')
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(args.workers, 0 if args.pace_from_start else GENERATIONS//2)
