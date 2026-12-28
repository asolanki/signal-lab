"""Compare a 600 m straight to the same start ending in a hidden hairpin.

Run `make native` and `OMP_NUM_THREADS=1 python straight_probe.py` after
compact_study.py publish. The course override is diagnostic, not training data.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compact_study import MODELS as COMPACT_MODELS
from sprint_study import MODELS as SPRINT_MODELS
from frontier import metrics, model_name
from train import Channel, FINISHED, TICKS_PER_SECOND, Team, VALIDATION_SEED_START, drive_stages

BEFORE = 25  # The 20 m range sensors still cannot reach the corner.
MPH = 40 / .44704  # The local speed sensor is in units of 40 m/s.


def race(team, channel, entries):
    track = np.empty((len(entries), 2), np.float32)
    gates = np.abs(entries[1:]) - BEFORE
    straight = np.full(len(gates), np.nan)
    hairpin = np.full(len(gates), np.nan)
    early_brake = np.zeros(len(gates), dtype=bool)
    top = 0.

    def observe(env, active):
        nonlocal top
        env.lib.rally_batch_track(env.handle, track)
        speed = env.driver[:, 7] * MPH
        if active[0]:
            top = max(top, float(speed[0]))
            cross = np.isnan(straight) & (track[0, 0] >= gates)
            straight[cross] = speed[0]
        # env.actions is the previous tick's applied control (zero at reset).
        # Require the entire braking tick to be upstream of the 25 m gate.
        early_brake[:] |= active[1:] & (track[1:, 0] < gates) & (env.actions[1:, 1] < -.05)
        cross = active[1:] & np.isnan(hairpin) & (track[1:, 0] >= gates)
        hairpin[cross] = speed[1:][cross]

    # Initial random roads are fully overwritten, including the first packet.
    seeds = np.full(len(entries), VALIDATION_SEED_START, np.uint32)
    status, ticks = drive_stages(team, channel, seeds, observe, entries=entries)
    paired = np.isfinite(straight) & np.isfinite(hairpin)
    delta = straight[paired] - hairpin[paired]
    return dict(straightSeconds=float(ticks[0] / TICKS_PER_SECOND) if status[0] == FINISHED else None,
                peakMPH=top, paired=int(paired.sum()),
                slowerBeforeSight=int((delta > .1).sum()),
                brakedBeforeGate=int(early_brake[paired].sum()),
                meanEarlySlowdownMPH=float(delta.mean()) if len(delta) else None,
                hairpins=metrics(status[1:], ticks[1:]))


@torch.no_grad()
def probe(point, entries, models):
    arch, seed = point['arch'], point['seed']
    path = point['checkpoint'] if 'checkpoint' in point else models / model_name(arch, seed, 'base', point)
    saved = torch.load(path, weights_only=True)
    team, channel = Team.from_checkpoint(saved), Channel(**saved['channel'])
    result = dict(arch=arch, seed=seed, **race(team, channel, entries))
    if team.sender is not None:
        # Orient both bits by their effect on pedal at fixed observations.
        # They can change steering too. Keep the real packet cadence and delay.
        team.sender.logits.weight.zero_()
        go = 1. if team.driver.mean.weight[1, -1] > 0 else -1.
        for key, bias in [('alwaysGo', go), ('alwaysCaution', -go)]:
            team.sender.logits.bias.fill_(bias)
            result[key] = race(team, channel, entries)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training-starts', action='store_true', help='use every original opening length, 65–100 m')
    parser.add_argument('--sprint', action='store_true', help='use sprint_study.py checkpoints instead of classic')
    args = parser.parse_args()
    # Both signs. Vary the corner phase relative to the one-second radio clock.
    distances = range(65, 101) if args.training_starts else range(120, 221, 5)
    entries = np.array([0] + [d * side for d in distances for side in (-1, 1)], np.int32)
    prefix = 'sprint-' if args.sprint else ''
    suffix = '-starts' if args.training_starts else ''
    output = Path(f'runs/{prefix}straight{suffix}.json')
    torch.set_num_threads(1)
    source = Path('runs/sprint.json' if args.sprint else 'runs/compact-study.json')
    study = json.loads(source.read_text())
    models = SPRINT_MODELS if args.sprint else COMPACT_MODELS
    points = [probe(p, entries, models) for p in study['points']]
    report = dict(car=study['car'], entries=entries.tolist(), beforeTurnM=BEFORE, points=points)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Compared {len(points)} policies on one straight and {len(entries) - 1} matched hairpins')
