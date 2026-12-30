"""Record frozen cars on one hidden hairpin for the article's replay.

make native; OMP_NUM_THREADS=1 uv run --locked --group search hairpin_trace.py
Straight for 220 m, then a 20 m radius right-hand hairpin. No training.
"""
import json
from pathlib import Path

import numpy as np
import torch

from offset_probe import controller, policies
from scratch import deploy
from straight_probe import MPH
from train import FINISHED, OUTCOMES, TICKS_PER_SECOND, VALIDATION_SEED_START, drive_stages

ENTRY, RADIUS, ARC, HALF_WIDTH = 220, 20, 60, 5
CLIP_M = 300  # Stop once every finisher has left the hairpin and every other car has crashed.


def road():
    steps = np.arange(CLIP_M + 240)
    angle = np.clip(steps + .5 - ENTRY, 0, ARC) / RADIUS
    xy = np.cumsum(np.column_stack((np.sin(angle), -np.cos(angle))), axis=0)
    return np.vstack(([0, 0], xy)).round(2).tolist()


def trace(name, label, team, channel):
    rows, pedals = [], []
    pose, track = np.empty((1, 3), np.float32), np.empty((1, 2), np.float32)
    clip = None

    def record(env, active):
        nonlocal clip
        env.lib.rally_batch_poses(env.handle, pose)
        env.lib.rally_batch_track(env.handle, track)
        bit = -1 if name == 'solo' or not env.driver[0, 11:13].any() else int(env.driver[0, 12])
        # env.actions still holds the previous tick's controls.
        pedals.append(float(env.actions[0, 1]))
        rows.append([*map(float, pose[0]), float(env.driver[0, 7]) * MPH, bit, float(env.driver[0, 10])])
        if clip is None and track[0, 0] >= CLIP_M:
            clip = len(rows)

    status, ticks = drive_stages(team, channel, np.array([VALIDATION_SEED_START], np.uint32),
                                 record, entries=np.array([ENTRY], np.int32))
    pedals = pedals[1:] + pedals[-1:]
    # x, y, heading, mph, pedal, received bit, front wheels as a share of full lock.
    path = [[round(x, 2), round(y, 2), round(a, 3), round(v, 1), round(p, 2), b, round(w, 2)]
            for (x, y, a, v, b, w), p in zip(rows, pedals)]
    return dict(id=name, label=label, outcome=OUTCOMES[status[0]],
                seconds=float(ticks[0] / TICKS_PER_SECOND),
                path=path), clip if status[0] == FINISHED else len(rows)


def scene(cars):
    traces, clips = zip(*(trace(*car) for car in cars))
    end = max(clips)
    for t in traces:
        t['path'] = t['path'][:end]
    return dict(ticks=end, cars=traces)


def main():
    torch.set_num_threads(1)
    study = json.loads(Path('runs/scratch-curriculum.json').read_text())
    picks = {p['arm']: deploy(p['pick']['weights']).tolist() for p in study['points'] if p['seed'] == 107}
    pair = scene([('solo', 'Solo', *controller('solo', picks['solo'])),
                  ('radio', 'With co-driver', *controller('joint', picks['joint']))])
    frozen = policies()
    offset = scene([('solo', 'Solo #28', *controller('solo', frozen['solo'])),
                    ('radio', 'Radio', *controller('original', frozen['original'])),
                    ('edited', '−0.212 removed', *controller('zeroed', frozen['zeroed']))])

    # The replay must show the same runs the article reports.
    probes = json.loads(Path('runs/offset-probe.json').read_text())['probes']
    for car, key in zip(offset['cars'][1:], ('original', 'zeroed')):
        expected = next(a for a in probes[key]['approaches'] if a['entry'] == ENTRY)
        assert car['outcome'] == expected['outcome']
        assert abs(car['path'][expected['firstZeroTick']][3] - expected['firstZeroMPH']) < .06
    assert all(c['outcome'] == OUTCOMES[FINISHED] for c in pair['cars'])

    data = dict(hz=TICKS_PER_SECOND, halfWidth=HALF_WIDTH, road=road(),
                scenes=dict(pair=pair, offset=offset))
    Path('web/hairpin.json').write_text(json.dumps(data, separators=(',', ':'), ensure_ascii=False) + '\n')
    for name, s in data['scenes'].items():
        print(name, s['ticks'], [(c['label'], c['outcome'], c['seconds'], max(r[3] for r in c['path'])) for c in s['cars']])


if __name__ == '__main__':
    main()
