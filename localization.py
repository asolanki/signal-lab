"""CHORD radio sensitivity to stationary, world-space GPS errors.

make native; OMP_NUM_THREADS=1 uv run --locked --group search localization.py
counts which of #31's packets a 1.5 m error changes. Development roads only.
"""

from math import exp, log, sqrt

import numpy as np

from raw_sender import actor
from train import FAILURE_SECONDS, MAP_RANGE, drive_stages


def _errors(seeds, cep, noise_seed):
    # One independent stream per road, not per batch row or surviving car.
    # Draw a full timeout's worth of 1 Hz samples in one call per stream.
    noise = np.empty((int(FAILURE_SECONDS), len(seeds), 2), np.float32)
    for i, seed in enumerate(seeds):
        rng = np.random.default_rng([int(seed), noise_seed])
        noise[:, i] = rng.standard_normal((len(noise), 2), dtype=np.float32)

    # The radial median of two independent Gaussian axes is sigma * sqrt(2 ln 2).
    sigma = np.float32(cep / sqrt(2 * log(2)))
    rho = exp(-1 / 5)
    noise[1:] *= sqrt(1 - rho**2)
    state = noise[0]  # stationary from the very first packet
    yield state * sigma
    for innovation in noise[1:]:
        state *= rho
        state += innovation
        yield state * sigma


def replay(weights, seeds, cep, noise_seed):
    """Return stage outcomes and ticks with navigator-only CEP50 in metres."""
    if not np.isfinite(cep) or cep < 0:
        raise ValueError('CEP50 must be finite and nonnegative')
    seeds = np.ascontiguousarray(seeds, dtype=np.uint32)
    errors = _errors(seeds, cep, noise_seed) if cep else None
    return drive_stages(*actor(weights, 'chord'), seeds, position_errors=errors)


def flips(weights, seeds, cep, noise_seed):
    """Compare every sent bit with the bit an exact position would have sent."""
    exact = None
    counts = dict(straight=0, straightFlipped=0, bend=0, falseGo=0, falseCaution=0)

    def compare(env, active):
        nonlocal exact
        due = active & (env.due != 0)
        if not due.any():
            return
        if exact is None:
            exact = np.zeros_like(env._planner_buffer), np.zeros_like(env.actions)
        env.lib.rally_batch_localize(env.handle, exact[1], exact[0])
        distance = np.hypot(exact[0][due, -3], exact[0][due, -2], dtype=np.float64)
        go, sent = distance >= weights[10], env.symbols[due] == 1
        clear = distance * MAP_RANGE >= MAP_RANGE - .001
        counts['straight'] += int(clear.sum())
        counts['straightFlipped'] += int((clear & (go != sent)).sum())
        counts['bend'] += int((~clear).sum())
        counts['falseGo'] += int((~clear & ~go & sent).sum())
        counts['falseCaution'] += int((~clear & go & ~sent).sum())

    outcome, _ = drive_stages(*actor(weights, 'chord'), seeds, compare,
                              position_errors=_errors(seeds, cep, noise_seed))
    return outcome, counts


if __name__ == '__main__':
    from reliability import roads
    from ten_numbers import finalists, protocol
    from train import FINISHED

    study = protocol()
    outcome, counts = flips(finalists()[31]['three']['weights'], roads(*study['probe']),
                            1.5, study['noiseSeed'])
    print(dict(misses=int((outcome != FINISHED).sum()), **counts))
