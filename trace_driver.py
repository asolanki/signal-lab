"""Inspect one decision from the replay's exported policy. No sampling or updates."""

import json
from pathlib import Path

import numpy as np

from train import Batch, Channel


def vector(values):
    return " ".join(f"{v:+.5f}" for v in values.tolist())


def main():
    model = json.loads(Path("web/alpine/driver.json").read_text())
    seed = model["stages"][0]["seed"]
    with Batch(1, Channel("local", 0, 0), car=model["car"], road_profile=model.get("roadProfile", "classic")) as env:
        env.reset(np.array([seed], dtype=np.uint32))
        env.listen()
        x = env.driver[0]

    print(f"Stage 01 | PPO update {model['update']} | road seed {seed}")
    print("Road rays, left to right:     ", vector(x[:7]))
    print("Speed, lateral, yaw, steering:", vector(x[7:]))
    for layer in model["layers"][:-1]:
        x = np.tanh(np.asarray(layer["w"]) @ x + layer["b"])
        print("Hidden activations:", vector(x))
    head = model["layers"][-1]
    for name, row, bias in zip(("Steering", "Pedal"), head["w"], head["b"], strict=True):
        weights = np.asarray(row)
        dot = weights @ x
        print(f"\n{name} weights: {vector(weights)}")
        print(f"tanh(dot + bias) = tanh({dot:.6f} {bias:+.6f}) = {np.tanh(dot + bias):.6f}")


if __name__ == "__main__":
    main()
