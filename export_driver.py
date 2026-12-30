"""Export a replay actor and native validation outcomes, never the critic or trajectories."""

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
    return replay(team, channel, update=saved["updates"], layers=[
        {"w": layer.weight.tolist(), "b": layer.bias.tolist()} for layer in layers])


def export_forward(report):
    from frontier import fastest
    from raw_sender import actor

    study = json.loads(report.read_text())
    points = [p["validation"] for p in study["points"] if p["arm"] == "y" and p["budget"] == "4x1"]
    choice = fastest(points, study["floor"], study["validationRoads"])
    w = choice["weights"]
    team, channel = actor(w, "y")
    # Expand the tied left/right coefficients and the two delayed one-hot inputs.
    steer = [0, w[0], w[1], 0, -w[1], -w[0], 0, 0, 0, 0, 0, 0, 0]
    pedal = [w[2], w[3], w[4], w[5], w[4], w[3], w[2], w[6], 0, 0, 0, w[8], w[9]]
    return replay(team, channel, cutoff=w[10], layers=[{"w": [steer, pedal], "b": [0, w[7]]}])


def replay(team, channel, **model):
    count = VALIDATION_EPISODES
    seeds = np.arange(VALIDATION_SEED_START, VALIDATION_SEED_START + count, dtype=np.uint32)
    status, ticks = drive_stages(team, channel, seeds)
    return {
        **model,
        "car": team.car,
        "roadProfile": team.road_profile,
        "stages": [{"seed": int(seed), "status": OUTCOMES[s], "ticks": int(t)}
                   for seed, s, t in zip(seeds, status, ticks)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--car", choices=CARS, help="replay the frozen policy in a different car")
    parser.add_argument("--forward-only", action="store_true", help="export the validation-selected Y threshold team")
    args = parser.parse_args()
    if args.forward_only and args.car:
        parser.error("--forward-only uses the study car")
    model = export_forward(args.checkpoint) if args.forward_only else export(args.checkpoint, car=args.car)
    args.output.write_text(json.dumps(model, separators=(",", ":"), allow_nan=False) + "\n")
