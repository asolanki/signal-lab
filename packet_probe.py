"""After the forward study: OMP_NUM_THREADS=1 uv run packet_probe.py.

For each Y policy compare Y vs straight-line distance at the *same* cutoff.
Swap just the first disputed packet, in both directions. Later decisions are
live, so consequences of the altered action can change subsequent messages.
"""

from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from governor import sources
from raw_sender import RADIO, actor
from speed_study import frozen
from train import (FINISHED, MAP_RANGE, OUTCOMES, TICKS_PER_DECISION, TICKS_PER_SECOND,
                   VALIDATION_SEED_START, drive_stages)


ENTRIES = np.array([d*s for d in range(120, 221, 5) for s in (-1, 1)], np.int32)
DELAY = RADIO.delay * TICKS_PER_SECOND // 1000


def probe(pick):
    weights = pick['selections']['4x1']['weights']
    y, channel = actor(weights, 'y')
    chord, _ = actor(weights, 'chord')
    seeds = np.full(len(ENTRIES), VALIDATION_SEED_START, np.uint32)
    first = np.full(len(seeds), -1, np.int32)
    track = np.empty((len(seeds), 2), np.float32)
    rows = [dict(seed=pick['seed'], entry=int(entry)) for entry in ENTRIES]
    tick = 0

    def record(env, active):
        nonlocal tick
        pending = active & (first < 0) & (env.due != 0)
        if pending.any():
            frame = env.preview(pending)
            alt = chord.sender.greedy(torch.from_numpy(frame)).numpy()
            changed = alt != env.symbols[pending]
            if changed.any():
                indices = np.flatnonzero(pending)[changed]
                first[indices] = tick
                env.lib.rally_batch_track(env.handle, track)
                for i, (x, fwd) in zip(indices, frame[changed, -3:-1].astype(float)*MAP_RANGE):
                    rows[i].update(sentTick=tick, progress=float(track[i, 0]),
                                   forwardM=float(fwd), distanceM=float(np.hypot(x, fwd)),
                                   thresholdM=weights[10]*MAP_RANGE, yBit=int(env.symbols[i]))
        tick += 1

    def intervene(env, active):
        nonlocal tick
        # One packet occupies the receiver's two one-hot columns for a full second.
        age = tick - first - DELAY
        swap = active & (first >= 0) & (age >= 0) & (age < TICKS_PER_DECISION)
        if swap.any():
            packet = env.driver[swap, 11:13]
            assert (packet.sum(axis=1) == 1).all()
            env.driver[swap, 11:13] = packet[:, ::-1]
        tick += 1

    for key, team, observe in [('y', y, record), ('distance', chord, None),
                               ('yOneDistance', y, intervene), ('distanceOneY', chord, intervene)]:
        tick = 0
        status, _ = drive_stages(team, channel, seeds, observe, entries=ENTRIES)
        for row, outcome in zip(rows, status):
            row[key] = bool(outcome == FINISHED)
            if outcome != FINISHED:
                row[key + 'Failure'] = OUTCOMES[outcome]
    return rows


if __name__ == '__main__':
    torch.set_num_threads(1)
    rows = [row for p in frozen(sources(), 'forward', 'y') for row in probe(p)]
    Path('runs/packet-probe.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
    keys = ('y', 'distance', 'yOneDistance', 'distanceOneY')
    print('Finishes:', keys, Counter(tuple(r[k] for k in keys) for r in rows))
    lost = [r for r in rows if r['y'] and not r['distance']]
    print('First disagreement relative to the 60 m arc:', Counter(
        'approach' if r['progress'] < abs(r['entry']) else
        'exit straight' if r['progress'] >= abs(r['entry']) + 60 else 'in turn' for r in lost))
