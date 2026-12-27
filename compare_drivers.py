"""Compare checkpoints on the same development stages, separate from selection and final test."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

from train import (Channel, DEFAULT_TIME_PENALTY, FINISHED, OUTCOMES, Team, VALIDATION_EPISODES,
                   VALIDATION_SEED_START, drive_stages, score_seconds)


class Telemetry:
    """Measure straight speed and the road at the last decision, before auto-reset."""

    def __init__(self, count):
        self.track = np.empty((count, 2), np.float32)
        self.last = np.empty_like(self.track)
        self.speed_sum = np.zeros(count)
        self.straight_ticks = np.zeros(count, np.int32)

    def __call__(self, env, running):
        env.lib.rally_batch_track(env.handle, self.track)
        self.last[running] = self.track[running]
        straight = running & (self.track[:, 1] < 0.001)
        speed = np.hypot(40 * env.driver[straight, 7], 10 * env.driver[straight, 8])
        self.speed_sum[straight] += speed
        self.straight_ticks[straight] += 1


def measure(path, seeds):
    saved = torch.load(path, weights_only=True, map_location='cpu')
    channel = Channel(**saved['channel'])
    team = Team.from_checkpoint(saved)
    telemetry = Telemetry(len(seeds))
    status, ticks = drive_stages(team, channel, seeds, telemetry)
    mph = telemetry.speed_sum / telemetry.straight_ticks / 0.44704
    params = (path, saved.get('time_penalty', DEFAULT_TIME_PENALTY), saved['seed'], saved['updates'])
    return params, status, score_seconds(status, ticks), mph, telemetry.last


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoints', nargs='+', type=Path)
    paths = parser.parse_args().checkpoints
    start = VALIDATION_SEED_START + VALIDATION_EPISODES
    seeds = np.arange(start, start + 256, dtype=np.uint32)
    results = [measure(path, seeds) for path in paths]
    shared = np.logical_and.reduce([status == FINISHED for _, status, *_ in results])
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['checkpoint', 'penalty', 'seed', 'update', 'finishes', 'roads', 'capped_s',
                     'shared_finishes', 'shared_s', 'shared_straight_mph', 'offroad',
                     'offroad_radius_under_30m', 'median_exit_m'])
    for params, status, scores, mph, last in results:
        crashed = status == OUTCOMES.index('offroad')
        # sin(turn per metre) for the generator's integer-radius arcs, not the car's trajectory.
        tight = last[:, 1] > np.sin(1 / 29.5)
        writer.writerow([*params, (status == FINISHED).sum(), len(seeds), round(scores.mean(), 4), shared.sum(),
                         round(scores[shared].mean(), 4) if shared.any() else '',
                         round(mph[shared].mean(), 4) if shared.any() else '',
                         crashed.sum(), (crashed & tight).sum(),
                         round(float(np.median(last[crashed, 0])), 1) if crashed.any() else ''])


if __name__ == '__main__':
    main()
