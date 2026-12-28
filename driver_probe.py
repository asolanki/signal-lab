"""Frozen-policy controls. Run after driver_study.py compress and width_study.py publish."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from driver_study import COMPRESSION_REPORT, DEMO, MODELS, dump
from frontier import REPORT, REPORT_SIZE, metrics, model_name, play
from reliability import load_driver, roads
from train import Team, drive_stages, score_seconds
from width_study import MODELS as STOCK_MODELS

PEDAL_START = COMPRESSION_REPORT + 2**16
PEDAL_ROADS = 512
EDGES = (-.9, -.05, .05, .9)


def pedal_probe(team, channel):
    stages = roads(PEDAL_START, PEDAL_ROADS)
    # The head emits logits. Force a full pedal by saturating its final tanh;
    # leave steering, observation timing and subsequent feedback intact.
    def full_gas(module, inputs, output):
        pedal = output[:, 1]
        pedal.masked_fill_(pedal > 0, torch.inf)

    def switches(module, inputs, output):
        full_gas(module, inputs, output)
        pedal = output[:, 1]
        pedal.masked_fill_(pedal < 0, -torch.inf)

    bins = np.arctanh(EDGES)
    counts = np.zeros(len(EDGES) + 1, dtype=np.int64)
    running = None

    def observe(env, active):
        nonlocal running
        running = active

    def count(module, inputs, output):
        levels = np.searchsorted(bins, output.numpy()[running, 1], side='right')
        counts[:] += np.bincount(levels, minlength=len(counts))

    result = {}
    for key, hook in [('normal', count), ('fullGas', full_gas), ('fullGasAndBrake', switches)]:
        with team.driver.mean.register_forward_hook(hook):
            status, ticks = drive_stages(team, channel, stages, observe if key == 'normal' else None)
        result[key] = dict(**metrics(status, ticks), cappedSeconds=float(score_seconds(status, ticks).mean()))
        if key == 'normal':
            assert counts.sum() == ticks.sum()
            result['ticksByPedal'] = counts.tolist()
    return result


def pedals():
    points = json.loads(Path('runs/compression.json').read_text())['points']
    team, channel, saved = load_driver(DEMO)
    rows = [dict(arch='demo', seed=saved['seed'], **pedal_probe(team, channel))]
    for point in points:
        path = MODELS / model_name(point['arch'], point['seed'], 'base', point)
        team, channel, _ = load_driver(path)
        rows.append(dict(arch=point['arch'], seed=point['seed'], **pedal_probe(team, channel)))
    dump(Path('runs/pedals.json'), dict(firstSeed=PEDAL_START, roads=PEDAL_ROADS, edges=EDGES, points=rows))
    print(f'Pedal interventions complete: {len(rows)} drivers', flush=True)


@torch.no_grad()
def embedding():
    # For z = Wx+b, tanh(tanh(e*z)/e) approaches tanh(z). This is an
    # expressivity control, not an initialization that PPO was given.
    epsilon = .01
    with Path('runs/width-study.csv').open() as f:
        direct = [p for p in csv.DictReader(f) if p['width'] == '0']
    rows = []
    for p in direct:
        path = STOCK_MODELS / model_name('0', p['seed'], 'base', p)
        source, channel, _ = load_driver(path)
        if source.car != 'stock' or source.driver.width != 0:
            raise ValueError(f'Expected a direct stock driver: {path}')
        pair = Team(channel, 2, car=source.car).eval()
        hidden, output = pair.driver.local, pair.driver.mean
        hidden.weight.copy_(epsilon * source.driver.mean.weight)
        hidden.bias.copy_(epsilon * source.driver.mean.bias)
        output.weight.copy_(torch.eye(2) / epsilon)
        output.bias.zero_()
        original = play(source, channel, first_seed=REPORT)
        embedded = play(pair, channel, first_seed=REPORT)
        rows.append(dict(seed=int(p['seed']), checkpoint=str(path), original=metrics(*original),
                         embedded=metrics(*embedded), changedOutcome=int(np.count_nonzero(original[0] != embedded[0]))))
    dump(Path('runs/width-embedding.json'), dict(epsilon=epsilon, firstSeed=REPORT, roads=REPORT_SIZE, points=rows))
    print(f'Embedded {len(rows)} direct drivers into two hidden units')


if __name__ == '__main__':
    torch.set_num_threads(1)
    pedals()
    embedding()
