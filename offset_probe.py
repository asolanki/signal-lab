"""Replay the archived #28 chord winner with and without its zero-bit offset.

make native; OMP_NUM_THREADS=1 uv run --locked --group search offset_probe.py
No fitting, ranking, or final-test data. All three arms see identical road seeds.
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from pathlib import Path

import numpy as np
import torch

from championship import summary
from governor import sources
from optimizer_study import policy
from raw_sender import actor
from reliability import roads
from speed_study import dump, frozen
from straight_probe import BEFORE, MPH, race as straight_race
from train import FINISHED, OUTCOMES, TICKS_PER_SECOND, VALIDATION_SEED_START, drive_stages

START = VALIDATION_SEED_START + 2**29 + 2**25
COUNT, BATCH, DNF = 131072, 4096, 6000
ARMS = ('solo', 'original', 'zeroed')
ENTRIES = np.array([0] + [d*s for d in range(120, 221, 5) for s in (-1, 1)], np.int32)


def policies():
    pick = next(p for p in frozen(sources(), 'distance', 'chord') if p['seed'] == 28)
    winner = pick['selections']['4x1']
    assert winner['source'] == 'tournament' and winner['restart'] == winner['iteration'] == 0
    original = winner['weights']
    zeroed = original.copy()
    zeroed[8] = 0.
    return dict(solo=original[:8], original=original, zeroed=zeroed)


def controller(name, weights):
    return policy(weights) if name == 'solo' else actor(weights, 'chord')


def block(weights, start):
    # Use the historical Torch actor + native physics, not the fused search
    # kernel: small action rounding differences can accumulate over a stage.
    seeds = roads(start, BATCH)
    results = np.empty((len(ARMS), BATCH, 2), np.int32)
    for name, rows in zip(ARMS, results):
        rows[:, 0], rows[:, 1] = drive_stages(*controller(name, weights[name]), seeds)
    return results


def paired(before, after):
    """Positive changes cost time. Count both directions, even when totals tie."""
    ok, other = before[:, 0] == FINISHED, after[:, 0] == FINISHED
    shared = ok & other
    seconds = (after[shared, 1] - before[shared, 1]) / TICKS_PER_SECOND
    delta = (np.where(other, after[:, 1], DNF*TICKS_PER_SECOND).astype(np.float64)
             - np.where(ok, before[:, 1], DNF*TICKS_PER_SECOND)) / TICKS_PER_SECOND
    return dict(both=int(shared.sum()), introduced=int((ok & ~other).sum()),
                rescued=int((~ok & other).sum()), neither=int((~ok & ~other).sum()),
                faster=int((seconds < 0).sum()), sharedDeltaSeconds=float(seconds.mean(dtype=np.float64)),
                scoreDelta=float(delta.mean()), pairedSE=float(delta.std(ddof=1) / np.sqrt(len(delta))))


def approaches(team, channel):
    # At each crossing sample the first state at or beyond the gate. The
    # delivery tick observes the car before it acts on the first zero.
    entries = ENTRIES[1:]
    track = np.empty((len(entries), 2), np.float32)
    received = np.full(len(entries), -1, np.int32)
    first_speed = np.zeros(len(entries), np.float32)
    gates = np.abs(entries)[:, None] - [BEFORE, 0]
    speeds = np.full(gates.shape, np.nan, np.float32)
    tick = 0

    def sample(env, active):
        nonlocal tick
        env.lib.rally_batch_track(env.handle, track)
        speed = env.driver[:, 7] * MPH
        first = active & (received < 0) & (env.driver[:, 11] == 1)
        received[first] = tick
        first_speed[first] = speed[first]
        crossing = active[:, None] & np.isnan(speeds) & (track[:, :1] >= gates)
        np.copyto(speeds, speed[:, None], where=crossing)
        tick += 1

    seeds = np.full(len(entries), VALIDATION_SEED_START, np.uint32)
    status, _ = drive_stages(team, channel, seeds, sample, entries=entries)
    assert (received >= 0).all() and np.isfinite(speeds).all()
    return [dict(entry=int(d), firstZeroTick=int(t), firstZeroMPH=float(v),
                 beforeSightMPH=float(gate), turnInMPH=float(turn), outcome=OUTCOMES[s])
            for d, t, v, (gate, turn), s in zip(entries, received, first_speed, speeds, status)]


def run():
    weights = policies()
    probes = {}
    for name, w in weights.items():
        team, channel = controller(name, w)
        probes[name] = straight_race(team, channel, ENTRIES)
        if name != 'solo':
            probes[name]['approaches'] = approaches(team, channel)
    for a, b in zip(probes['original']['approaches'], probes['zeroed']['approaches']):
        assert (a['firstZeroTick'], a['firstZeroMPH']) == (b['firstZeroTick'], b['firstZeroMPH'])
    print('Hidden-turn traces complete. First zero matched on all 42 approaches.', flush=True)

    starts = range(START, START + COUNT, BATCH)
    with ProcessPoolExecutor(max_workers=min(9, os.cpu_count() or 1),
                             initializer=torch.set_num_threads, initargs=(1,)) as pool:
        solo, original, zeroed = np.concatenate(list(pool.map(partial(block, weights), starts)), axis=1)
    scores = {a: summary(rows, DNF) for a, rows in zip(ARMS, (solo, original, zeroed))}
    contrasts = dict(addRadio=paired(solo, original), removeOffset=paired(original, zeroed),
                     boostOnlyVsSolo=paired(solo, zeroed))
    dump(Path('runs/offset-probe.json'), dict(seed=28, source='distance-study/chord/4x1',
         firstSeed=START, roads=COUNT, dnf=DNF, weights=weights, scores=scores,
         paired=contrasts, probes=probes))
    print(scores, contrasts, sep='\n')


if __name__ == '__main__':
    torch.set_num_threads(1)
    run()
