"""Development only: measure all screened #28 policies, even those rejected by validation.

Run after ten_numbers.py diagnose, before final. No new selection, training or test roads.
"""
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import torch

from ten_numbers import (ARMS, FINAL, LOCK, PRIMARY, SOLO, STARTS, diagnose, dump,
                         finalists, protocol)


if __name__ == '__main__':
    if FINAL.exists():
        raise SystemExit('Study frozen')
    parent = finalists()[PRIMARY][SOLO]
    candidates = {row['arm']: row['candidates'][1:] for row in json.loads(LOCK.read_text())['choices']
                  if row['seed'] == PRIMARY and row['arm'] != SOLO}
    jobs = []
    for restart in range(STARTS):
        group = {SOLO: parent}
        for arm in ARMS[1:]:
            point = candidates[arm][restart]
            assert point['restart'] == restart
            group[arm] = point
        jobs.append((PRIMARY, group))
    with ProcessPoolExecutor(max_workers=STARTS, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        rows = [dict(restart=i, **result) for i, result in enumerate(pool.map(diagnose, jobs))]
    dump(Path('runs/ten-screened.json'), dict(protocol=protocol(), points=rows))
