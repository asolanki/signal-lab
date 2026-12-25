"""Inspect one untrained decision from the starting line. No sampling or updates."""

import numpy as np
import torch

from train import Batch, Channel, Team


def vector(values):
    return " ".join(f"{v:+.5f}" for v in values.tolist())


@torch.no_grad()
def main():
    torch.manual_seed(0)
    channel = Channel("local", 0, 0)
    driver = Team(channel).driver
    with Batch(1, channel) as env:
        env.reset(np.array([42], dtype=np.uint32))
        env.listen()
        x = torch.from_numpy(env.driver[0])
        hidden = driver.features(x)
        controls = driver.controls(hidden)

    print("Stage 42 | untrained local driver | seed 0")
    print("Road rays, left to right:     ", vector(x[:7]))
    print("Speed, lateral, yaw, steering:", vector(x[7:]))
    w, b = driver.local.weight[0], driver.local.bias[0]
    print("\nFirst hidden neuron weights:", vector(w))
    print(f"tanh(dot(weights, sensors) + bias) = tanh({w @ x:.6f} {b:+.6f}) = {hidden[0]:.6f}")
    print("All eight activations:", vector(hidden))
    for i, name in enumerate(("Steering", "Pedal")):
        w, b = driver.mean.weight[i], driver.mean.bias[i]
        print(f"\n{name} weights: {vector(w)}")
        print(f"tanh(dot(weights, activations) + bias) = tanh({w @ hidden:.6f} {b:+.6f}) = {controls[i]:.6f}")


if __name__ == "__main__":
    main()
