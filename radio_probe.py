"""After handoff.py publish: python radio_probe.py > runs/handoff-radio.csv"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

from frontier import model_name
from handoff import MODELS, REPORT
from reliability import roads
from train import Channel, LOCAL_DIM, Team, drive_stages

FIRST_ROAD = REPORT + 2**17


def bend_ahead(preview):
    # Coordinates are (right, forward) in units of 140 m. Measure the strongest
    # signed curvature at 5 m intervals from 20 to 60 m. Positive means left.
    xy = preview[:, :-1].reshape(len(preview), -1, 2)
    v = np.diff(xy[:, 3:14], axis=1) * (140 / 5)
    k = (v[:, :-1, 0] * v[:, 1:, 1] - v[:, :-1, 1] * v[:, 1:, 0]) / 5
    return k[np.arange(len(k)), np.abs(k).argmax(1)]


def probe(point):
    path = MODELS / model_name(point['arch'], point['seed'], point['reward'], point)
    saved = torch.load(path, weights_only=True)
    team, channel = Team.from_checkpoint(saved), Channel(**saved['channel'])
    rare = int(np.argmin(point['symbols']))  # defined on the earlier reporting set
    counts = np.zeros(6, dtype=int)
    actions = np.zeros(4)

    def observe(env, active):
        due = active & (env.due != 0)
        if due.any():
            preview = env.preview(due)
            original = env.symbols[due] == rare
            curve = bend_ahead(preview)
            tight = np.abs(curve) > 1/30
            # Reflect only lateral coordinates; preserve distances and speed.
            reflected = torch.from_numpy(preview[tight])
            reflected[:, :-1:2].neg_()
            other = team.sender.messages(reflected).argmax(-1).numpy() == rare
            left = np.where(curve[tight] > 0, original[tight], other)
            right = np.where(curve[tight] > 0, other, original[tight])
            counts[:] += [len(left), left.sum(), right.sum(), (left != right).sum(),
                          (~tight).sum(), original[~tight].sum()]

        # Same visited states, two counterfactual controls. Never feed a modified
        # observation back into the simulator or intervene during radio startup.
        received = active & (env.driver[:, LOCAL_DIM:].sum(1) > 0)
        if received.any():
            obs = torch.from_numpy(env.driver[received])
            d = team.driver
            obs[:, LOCAL_DIM + rare], obs[:, LOCAL_DIM + 1 - rare] = 1, 0
            warning = d.controls(d.features(obs))
            obs[:, LOCAL_DIM + rare], obs[:, LOCAL_DIM + 1 - rare] = 0, 1
            change = warning - d.controls(d.features(obs))
            actions[:] += [len(obs), change[:, 0].abs().sum().item(), change[:, 1].sum().item(),
                           (change[:, 1] < 0).sum().item()]

    drive_stages(team, channel, roads(FIRST_ROAD, 512), observe)
    return [point['seed'], rare, *counts, int(actions[0]), *(actions[1:] / actions[0])]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['seed', 'rare_bit', 'tight_pairs', 'rare_left', 'rare_right', 'mirror_flips',
                     'other_packets', 'rare_other', 'control_ticks', 'mean_abs_steer_delta',
                     'mean_pedal_delta', 'fraction_pedal_lower'])
    for point in json.loads(Path('web/handoff.json').read_text())['points']:
        if 'shuffled' in point:
            writer.writerow(probe(point))
