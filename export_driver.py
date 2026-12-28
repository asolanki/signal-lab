"""Export a local actor and its native validation outcomes, never the critic or trajectories."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train import CARS, Channel, Team, OUTCOMES, VALIDATION_EPISODES, VALIDATION_SEED_START, drive_stages


@torch.no_grad()
def export(checkpoint, *, car=None):
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    channel = Channel(**saved["channel"])
    team = Team.from_checkpoint(saved)
    if car is not None:
        team.car = car
    if channel.mode != "local" or team.driver.residual:
        raise ValueError("The 3D viewer expects a local driver without a residual path")
    driver = team.driver
    layers = (driver.mean,) if driver.local is None else (driver.local, driver.mean)
    count = VALIDATION_EPISODES
    seeds = np.arange(VALIDATION_SEED_START, VALIDATION_SEED_START + count, dtype=np.uint32)
    status, ticks = drive_stages(team, channel, seeds)
    return {
        "update": saved["updates"],
        "car": team.car,
        "roadProfile": team.road_profile,
        "layers": [{"w": layer.weight.tolist(), "b": layer.bias.tolist()} for layer in layers],
        "stages": [{"seed": int(seed), "status": OUTCOMES[s], "ticks": int(t)}
                   for seed, s, t in zip(seeds, status, ticks)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--car", choices=CARS, help="replay the frozen policy in a different car")
    args = parser.parse_args()
    args.output.write_text(json.dumps(export(args.checkpoint, car=args.car), separators=(",", ":"), allow_nan=False) + "\n")
