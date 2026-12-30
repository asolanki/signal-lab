"""Frozen-driver study: make native; OMP_NUM_THREADS=1 uv run --group search ten_numbers.py STAGE.
Run fit, diagnose, landscape, then final exactly once. The grid never selects a policy.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import os
from pathlib import Path

import numpy as np
import torch

import championship as champ
import governor as gov
import raw_sender as raw
from optimizer_study import policy
from reliability import roads
from speed_study import dump
from straight_probe import race as hairpins
from train import EVAL_SEED_START, FINISHED, MAP_RANGE, TICKS_PER_SECOND, drive_stages

PRIMARY, STARTS, DNF = 28, 4, 6000
SOLO, CAL, TWO, THREE = 'solo', 'calibration', 'two', 'three'
ARMS = (SOLO, CAL, TWO, THREE)
SCREEN = champ.REPORT + 2**16
SELECT, PROBE, GRID = (SCREEN+i*2**16 for i in (1, 2, 3))
N_PROBE, N_GRID = 2048, 256
TEST, N_TEST = EVAL_SEED_START + 2**27, 32768
NOISE, NOISE_SEED, SHUFFLE_SEED = (.02, .5, 1.5), 67130, 92103
LOCK = Path('runs/ten-lock.json')
DIAGNOSTICS = Path('runs/ten-diagnostics.json')
LANDSCAPE = Path('web/landscape.json')
FINAL = Path('runs/ten-final.json')


def kind(arm):
    return 'chord' if arm in (TWO, THREE) else 'solo'


def decode(z, *, arm):
    # Common coordinates: 1 SD = 1 m of cutoff and 1 pre-tanh pedal unit.
    # 139 m is an explicit development prior, not a discovered sensor design.
    if arm == CAL:
        return z * .2 + np.array([1., 0.])
    params = z.copy()
    params[..., 0] += 139.
    return params


def pack(local, arm, params):
    """Expand the knobs into a native population. Never modify the parent."""
    params = np.asarray(params, dtype=np.float32)
    out = np.empty((*params.shape[:-1], 8 if kind(arm) == 'solo' else 11), np.float32)
    out[..., :8] = local
    if arm == CAL:
        # Same gain/trim convention as reliability.set_pedal. Folding these
        # into a copy is just evaluation of tanh(gain*(original_logit+trim)).
        out[..., 7] += params[..., 1]
        out[..., 2:8] *= params[..., :1]
    elif arm != SOLO:
        out[..., 8] = 0. if arm == TWO else params[..., 2]
        out[..., 9] = params[..., 1]
        out[..., 10] = params[..., 0] / MAP_RANGE
    return out


def candidate(local, arm, params):
    return dict(params=np.asarray(params, dtype=np.float32).tolist(),
                weights=pack(local, arm, params).tolist())


def fit(job):
    seed, local, arm, restart = job
    channel, run = champ.runner(kind(arm))
    key = 4000000 + STARTS*seed + restart
    start = np.zeros(3 if arm == THREE else 2)

    def population(env, params, seeds, budget, results):
        return run(env, pack(local, arm, params), seeds, budget, results)

    points, ticks = champ.snapshots(channel, population, partial(decode, arm=arm), start, 1., key, DNF)
    for p in points:
        p.update(candidate(local, arm, p.pop('weights')))
    scores = champ.race(kind(arm), points, roads(SCREEN, champ.N_SCREEN))
    i = champ.rank(scores, DNF)[0]
    return dict(**points[i], restart=restart, key=key, trainingTicks=ticks, screen=champ.summary(scores[i], DNF))


def select(job):
    seed, arm, local, winners = job
    neutral = [] if arm == SOLO else decode(np.zeros(3 if arm == THREE else 2), arm=arm)
    points = [dict(source='unchanged', **candidate(local, arm, neutral)), *winners]
    results = champ.race(kind(arm), points, roads(SELECT, champ.N_SELECT))
    for p, result in zip(points, results):
        p['validation'] = champ.summary(result, DNF)
    i = int(champ.rank(results, DNF)[0])
    print(f'{seed} {arm}: validation {points[i]["validation"]}, params {points[i]["params"]}', flush=True)
    return dict(seed=seed, arm=arm, index=i, candidates=points)


def protocol():
    return dict(primary=PRIMARY, dnf=DNF, starts=STARTS, car=champ.CAR, profile=champ.PROFILE,
                arms=list(ARMS), population=champ.POPULATION, generations=champ.GENERATIONS,
                stagesPerGeneration=champ.PER_GENERATION, screen=[SCREEN, champ.N_SCREEN],
                validation=[SELECT, champ.N_SELECT], probe=[PROBE, N_PROBE], grid=[GRID, N_GRID],
                test=[TEST, N_TEST], noiseCEP=list(NOISE), noiseSeed=NOISE_SEED, shuffleSeed=SHUFFLE_SEED)


def lock(pool):
    parents = gov.sources()
    jobs = [(s, w, a, r) for r in range(STARTS) for s, w in parents.items() for a in ARMS[1:]]
    winners = {(s, a): [] for s in parents for a in ARMS}
    for i, ((s, _, a, r), result) in enumerate(zip(jobs, pool.map(fit, jobs)), 1):
        winners[s, a].append(result)
        if i % (len(parents)*3) == 0:
            print(f'Completed restart {r+1}/{STARTS} for all 24 fits.', flush=True)
    selection = [(s, a, parents[s], rows) for (s, a), rows in winners.items()]
    choices = list(pool.map(select, selection))
    dump(LOCK, dict(protocol=protocol(), choices=choices))
    print('Locked all 32 policies on validation only.', flush=True)


def finalists():
    saved = json.loads(LOCK.read_text())
    if saved['protocol'] != protocol():
        raise ValueError('Run settings changed since selection')
    groups = {}
    for row in saved['choices']:
        groups.setdefault(row['seed'], {})[row['arm']] = row['candidates'][row['index']]
    for team in groups.values():
        for arm in ARMS:
            np.testing.assert_array_equal(pack(team[SOLO]['weights'], arm, team[arm]['params']), team[arm]['weights'])
    return groups


def compare(seed, team, seeds):
    outcomes = {arm: champ.race(kind(arm), [team[arm]], seeds)[0] for arm in ARMS}
    scores = {a: champ.summary(rows, DNF) for a, rows in outcomes.items()}
    paired = {}
    for name in (SOLO, CAL, THREE):
        ref, two = outcomes[name], outcomes[TWO]
        ok, good = ref[:, 0] == FINISHED, two[:, 0] == FINISHED
        both = ok & good
        delta = (ref[both, 1]-two[both, 1])/TICKS_PER_SECOND
        paired[name] = dict(both=int(both.sum()), faster=int((delta > 0).sum()),
                            savedSeconds=float(delta.mean(dtype=np.float64)),
                            rescued=int((~ok & good).sum()), introduced=int((ok & ~good).sum()))
    return dict(seed=seed, scores=scores, twoVs=paired)


def summarize_run(status, ticks):
    return champ.summary(np.column_stack((status, ticks)), DNF)


def diagnose(job):
    from localization import replay

    seed, team = job
    seeds = roads(PROBE, N_PROBE)
    report = compare(seed, team, seeds)
    probes = {}
    entries = np.array([0] + [d*s for d in range(120, 221, 5) for s in (-1, 1)], np.int32)
    for arm, p in team.items():
        w = p['weights']
        actor, channel = raw.actor(w, 'chord') if kind(arm) == 'chord' else policy(w)
        probe = probes[arm] = dict(turns=hairpins(actor, channel, entries))
        if kind(arm) == 'solo':
            continue
        # Both possible offsets are made identical; the initial silence is still intact.
        forced = [dict(weights=w[:8]+[w[8+i]]*2+w[10:]) for i in (0, 1)]
        for i, result in enumerate(champ.race('chord', forced, seeds)):
            probe[f'constant{i}'] = champ.summary(result, DNF)
        shuffled = drive_stages(actor, channel, seeds, shuffle=np.random.default_rng(SHUFFLE_SEED))
        probe['shuffle'] = summarize_run(*shuffled)
        probe['noise'] = {str(c): summarize_run(*replay(w, seeds, c, NOISE_SEED)) for c in NOISE}
    return dict(**report, controls=probes)


def diagnostics(pool):
    rows = list(pool.map(diagnose, finalists().items()))
    dump(DIAGNOSTICS, dict(protocol=protocol(), points=rows))
    print('Scored all development controls, including matched GPS errors.', flush=True)


def grid_row(job):
    local, thresholds, gain = job
    points = [candidate(local, TWO, [t, gain]) for t in thresholds]
    return [champ.summary(row, DNF) for row in champ.race('chord', points, roads(GRID, N_GRID))]


def landscape(pool):
    team = finalists()[PRIMARY]
    thresholds = [i/10 for i in range(1360, 1411)]
    gains = [i/10 for i in range(-10, 41)]
    jobs = [(team[SOLO]['weights'], thresholds, gain) for gain in gains]
    cells = list(pool.map(grid_row, jobs))
    base = champ.summary(champ.race('solo', [team[SOLO]], roads(GRID, N_GRID))[0], DNF)
    threshold, gain = team[TWO]['params']
    data = dict(thresholds=thresholds, gains=gains, cells=cells, roads=N_GRID, dnf=DNF,
                base=base, selected=dict(threshold=threshold, gain=gain))
    LANDSCAPE.write_text(json.dumps(data, allow_nan=False, separators=(',', ':'))+'\n')
    print('Landscape complete: 2,601 settings, no reselection.', flush=True)


def final(pool):
    # The test path can only score a previously locked set. Never overwrite a
    # report or automatically retry after a partial unsealing.
    teams = finalists()
    if not DIAGNOSTICS.exists() or not LANDSCAPE.exists():
        raise RuntimeError('Complete the development diagnostics and landscape before final evaluation')
    with FINAL.open('x') as out:
        rows = list(pool.map(partial(test_pair, seeds=roads(TEST, N_TEST)), teams.items()))
        json.dump(dict(protocol=protocol(), points=rows), out, allow_nan=False, indent=2)
        out.write('\n')
    print('Final test scored once. No model selection.', flush=True)


def test_pair(job, *, seeds):
    return compare(*job, seeds)


if __name__ == '__main__':
    stages = dict(fit=lock, diagnose=diagnostics, landscape=landscape, final=final)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=stages)
    parser.add_argument('--workers', type=int, default=min(9, os.cpu_count() or 1))
    args = parser.parse_args()
    if FINAL.exists():
        parser.error('Final has already been opened; this study is frozen.')
    with ProcessPoolExecutor(max_workers=args.workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        stages[args.stage](pool)
