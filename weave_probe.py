"""Where, and why, do #28's radio cars leave the road on the hidden-hairpin courses?

make native; OMP_NUM_THREADS=1 uv run --locked --group search weave_probe.py
Frozen weights, development roads. Edits change only the bit the driver receives.
"""
import json
from pathlib import Path

import numpy as np
import torch

from hairpin_trace import ARC
from offset_probe import ENTRIES, START, policies
from raw_sender import actor
from reliability import roads
from speed_study import dump
from train import FINISHED, LOCAL_DIM, VALIDATION_SEED_START, drive_stages

COURSES = ENTRIES[1:]
SAMPLE = 4096
ZERO, ONE = LOCAL_DIM, LOCAL_DIM + 1


def drive(weights, *, entries=None, seeds=None, edit=None):
    """Return outcomes plus each car's last progress and centreline bend."""
    if seeds is None:
        seeds = np.full(len(entries), VALIDATION_SEED_START, np.uint32)
    track = np.empty((len(seeds), 2), np.float32)
    last = np.empty_like(track)

    def observe(env, active):
        env.lib.rally_batch_track(env.handle, track)
        last[active] = track[active]
        if edit is not None:
            edit(env.driver, active, track[:, 0] - np.abs(entries) >= ARC)

    status, _ = drive_stages(*actor(weights, 'chord'), seeds, observe, entries=entries)
    return status == FINISHED, last


def locate(weights, edit=None):
    finished, last = drive(weights, entries=COURSES, edit=edit)
    past = last[:, 0] - np.abs(COURSES)
    return dict(finished=int(finished.sum()), lostInHairpin=int((~finished & (past < ARC)).sum()),
                lostAfterExit=int((~finished & (past >= ARC)).sum()))


def withhold_boost(driver, active, exited):
    go = active & exited & (driver[:, ONE] == 1)
    driver[go, ONE], driver[go, ZERO] = 0, 1


def silence_zero(when):
    # With both slots empty the zero-bit offset adds nothing.
    def edit(driver, active, exited):
        driver[active & (exited == when) & (driver[:, ZERO] == 1), ZERO] = 0
    return edit


def main():
    torch.set_num_threads(1)
    weights = policies()
    lock = json.loads(Path('runs/ten-lock.json').read_text())
    two = next(c for c in lock['choices'] if (c['seed'], c['arm']) == (28, 'two'))
    seeds = roads(START, SAMPLE)
    finished, last = drive(weights['zeroed'], seeds=seeds)
    report = dict(
        courses=len(COURSES), hairpinM=ARC,
        archived=locate(weights['original']),
        edited=locate(weights['zeroed']),
        editedNoBoostAfterExit=locate(weights['zeroed'], withhold_boost),
        offsetOnlyUntilExit=locate(weights['original'], silence_zero(True)),
        offsetOnlyAfterExit=locate(weights['original'], silence_zero(False)),
        twoNumberRestarts=[locate(c['weights']) for c in two['candidates'][1:]],
        editedRandomRoads=dict(firstSeed=int(START), roads=SAMPLE, misses=int((~finished).sum()),
                               endedOnStraight=int((~finished & (last[:, 1] < .001)).sum())))
    dump(Path('runs/weave-probe.json'), report)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
