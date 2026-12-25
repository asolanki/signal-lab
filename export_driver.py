"""Export a local actor and its native validation outcomes, never the critic or trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import Batch, Channel, Team, OUTCOMES, VALIDATION_EPISODES, VALIDATION_SEED_START


@torch.no_grad()
def export(checkpoint):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    channel = Channel(**saved["channel"])
    if channel.mode != "local":
        raise ValueError("The browser driver takes exactly eleven local observations")
    team = Team(channel)
    team.load_state_dict(saved["team"])
    driver = team.eval().driver
    count = VALIDATION_EPISODES
    seeds = np.arange(VALIDATION_SEED_START, VALIDATION_SEED_START + count, dtype=np.uint32)
    status = np.zeros(count, np.uint8)
    ticks = np.zeros(count, np.int32)
    with Batch(count, channel) as env:
        env.reset(seeds)
        while (active := status == 0).any():
            env.listen()
            features = driver.features(torch.from_numpy(env.driver))
            env.step(driver.controls(features).numpy(), seeds)
            ticks[active] += 1
            status[active] = env.status[active]
    return {
        "update": saved["updates"],
        "layers": [{"w": layer.weight.tolist(), "b": layer.bias.tolist()} for layer in (driver.local, driver.mean)],
        "stages": [{"seed": int(seed), "status": OUTCOMES[s], "ticks": int(t)}
                   for seed, s, t in zip(seeds, status, ticks)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(export(args.checkpoint), separators=(",", ":"), allow_nan=False) + "\n")
