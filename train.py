"""PPO for a direct 11-to-2 driver with optional preview or a discrete radio.

    python train.py --checkpoint checkpoints/direct.pt
    python train.py --from-driver checkpoints/direct.pt --mode waypoint --distance 60
    python train.py --checkpoint checkpoints/direct.pt --eval 200
"""

import argparse
import ctypes
import json
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.distributions import Bernoulli, Categorical, Normal
from torch.nn.functional import mse_loss

ROOT = Path(__file__).resolve().parent

# Bit budgets each mode accepts, in the native ABI's mode order.
BITS = {"local": (0,), "learned": (1, 2, 4), "brake": (1,), "pace": (2, 4), "full": (0,), "delayed": (0,),
        "random": (1,)}
# The compact radio shares the native packet clock, delay and reset behavior.
SIGNED_MODES = {"waypoint": "learned", "random-signed": "random", "brake-signed": "learned"}
MODES = (*BITS, *SIGNED_MODES)
MAP_SPACING, MAP_RANGE = 5, 140
POWERS = (60, 120, 180, 240)
CARS = {"stock": 0, "high-limit": 1, "boost": 2, **{f"{kw}kw": kw for kw in POWERS}}
DEFAULT_CAR = "180kw"
ROAD_PROFILES = {"classic": 0, "sprint": 1}
DELAYS = (0, 100, 200, 400)
OUTCOMES = ("running", "finished", "offroad", "timeout", "stalled")
RUNNING, FINISHED = 0, 1

LOCAL_DIM, PLANNER_DIM = 11, 59
DRIVER_WIDTH, SENDER_WIDTH = 0, 8
TICKS_PER_SECOND, TICKS_PER_DECISION, FAILURE_SECONDS = 20, 20, 60.0
TRAIN_SEEDS = (0, 2**30)
EVAL_SEED_START = 2**30
VALIDATION_SEED_START = 2**31  # checkpoint selection must not see the final test stages
VALIDATION_EPISODES, PLATEAU_CHECKS = 64, 5
MIN_FINISH_RATE, MIN_GAIN_SECONDS = 0.5, 0.25

LEARNING_RATE, EPOCHS, MINIBATCHES = 3e-4, 4, 4
CLIP, VALUE_COEF, SENDER_ENTROPY_COEF, MAX_GRAD_NORM = 0.2, 0.5, 0.01, 0.5
GAMMA, LAMBDA = 0.995, 0.95
REWARD_SCALE = 0.1  # keep critic targets near unit scale
DEFAULT_TIME_PENALTY = 0.01


class Channel(NamedTuple):
    mode: str
    bits: int
    delay: int
    distance: int = 0
    sender_speed: bool = False
    near_distance: int = 0

    @property
    def waypoints(self):
        return (self.near_distance, self.distance) if self.near_distance else (self.distance,)

    @classmethod
    def resolve(cls, mode, bits, delay, distance=0, sender_speed=False, near_distance=0):
        if mode == "waypoint":
            if distance not in range(MAP_SPACING, MAP_RANGE + 1, MAP_SPACING):
                raise ValueError("waypoint mode needs --distance in 5 m steps from 5 to 140")
            if near_distance not in range(0, distance, MAP_SPACING):
                raise ValueError("--near-distance must be a 5 m sample before --distance")
        elif distance or sender_speed or near_distance:
            raise ValueError("--distance, --near-distance and --sender-speed require waypoint mode")
        if mode in SIGNED_MODES:
            if bits != 1:
                raise ValueError(f"{mode} mode needs one bit")
            return cls(mode, bits, delay, distance, sender_speed, near_distance)
        allowed = BITS[mode]
        if len(allowed) == 1:
            bits = allowed[0]
        elif bits not in allowed:
            raise ValueError(f"{mode} mode needs --bits from {allowed}, got {bits}")
        return cls(mode, bits, 0 if mode in ("local", "full") else delay)


def load_native():
    path = ROOT / "build" / "librally.so"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run `make native` first")
    lib = ctypes.CDLL(str(path))

    def array(dtype, ndim):
        return np.ctypeslib.ndpointer(dtype, ndim=ndim, flags="C_CONTIGUOUS")

    handle, matrix = ctypes.c_void_p, array(np.float32, 2)
    seeds, flags = array(np.uint32, 1), array(np.uint8, 1)
    signatures = {
        "create": (handle, [ctypes.c_int] * 4 + [ctypes.c_float] + [ctypes.c_int] * 3),
        "track": (None, [handle, matrix]),
        "poses": (None, [handle, matrix]),
        "localize": (None, [handle, matrix, matrix]),
        "openings": (None, [handle, array(np.int32, 1)]),
        "approach": (None, [ctypes.c_int, seeds, ctypes.c_int, ctypes.c_int, array(np.float32, 1)]),
        "free": (None, [handle]),
        "reset": (None, [handle, seeds, matrix, flags]),
        "course": (None, [handle, array(np.int32, 1), matrix, flags]),
        "warnings": (None, [handle, array(np.int32, 1)]),
        "listen": (None, [handle, array(np.int32, 1), matrix]),
        "step": (None, [handle, matrix, seeds, array(np.float32, 1), flags, matrix, flags]),
        "search": (ctypes.c_int, [handle, ctypes.c_int, matrix, ctypes.c_int, seeds, ctypes.c_int,
                                  array(np.float32, 3)]),
    }
    signatures["govern"] = signatures["search"]
    signatures["raw"] = (ctypes.c_int, signatures["search"][1] + [ctypes.c_int, ctypes.c_int])
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, f"rally_batch_{name}")
        function.restype, function.argtypes = restype, argtypes
    return lib


def hairpin_seeds(candidates, *, radius, approach, road_profile="classic"):
    """Keep roads with an integer-radius bend at least this tight after a straight."""
    peak = np.empty(len(candidates), np.float32)
    load_native().rally_batch_approach(len(candidates), candidates, approach, ROAD_PROFILES[road_profile], peak)
    return candidates[peak > np.sin(1 / (radius + 0.5))]


class Batch:
    """The native simulator. Its arrays are overwritten in place by every call.

    Each tick is listen() then step(); step() restarts finished episodes from next_seeds.
    A planner row is only refreshed when that env's decision is due.
    """

    def __init__(self, n, channel, time_penalty=DEFAULT_TIME_PENALTY, strong_finish=False, *,
                 car=DEFAULT_CAR, road_profile="classic"):
        self.lib = load_native()
        self.road_profile = road_profile
        self.signed = channel.mode in SIGNED_MODES
        self.scripted = channel.mode == "brake-signed"
        native = SIGNED_MODES.get(channel.mode, channel.mode)
        self.handle = self.lib.rally_batch_create(
            n, MODES.index(native), channel.bits, channel.delay, time_penalty, strong_finish, CARS[car],
            ROAD_PROFILES[road_profile]
        )
        if not self.handle:
            raise ValueError(f"the native simulator rejected {n} envs with {channel}")
        self._planner_buffer = np.zeros((n, PLANNER_DIM), np.float32)
        self._columns = None
        self.planner_dim = PLANNER_DIM
        if channel.mode == "waypoint":
            columns = [2 * (d // MAP_SPACING) + axis for d in channel.waypoints for axis in (0, 1)]
            if channel.sender_speed:
                columns.append(PLANNER_DIM - 1)
            self._columns = np.array(columns, dtype=np.intp)
            self.planner_dim = len(columns)
        # C always writes a full row. Expose only the relevant columns, without a copy.
        stride = LOCAL_DIM + (PLANNER_DIM if channel.mode in ("full", "delayed") else 16) + 1
        self._driver_buffer = np.empty((n, stride), np.float32)
        self.driver = self._driver_buffer[:, :driver_dim(channel)]
        self.actions = np.zeros((n, 2), np.float32)
        self.symbols = np.zeros(n, np.int32)
        self.rewards = np.zeros(n, np.float32)
        self.due = np.zeros(n, np.uint8)
        self.status = np.zeros(n, np.uint8)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.lib.rally_batch_free(self.handle)
        self.handle = None

    def reset(self, seeds):
        self.lib.rally_batch_reset(self.handle, seeds, self._planner_buffer, self.due)

    def openings(self):
        """Metres to the first turn (600 for straight-only). Evaluation only."""
        lengths = np.empty(len(self.status), dtype=np.int32)
        self.lib.rally_batch_openings(self.handle, lengths)
        return lengths

    def set_course(self, entries):
        """Override the fresh reset's road and first snapshot, for diagnostics only."""
        if entries.shape != self.status.shape:
            raise ValueError("one signed turn distance is required per stage")
        self.lib.rally_batch_course(self.handle, entries, self._planner_buffer, self.due)

    def localize(self, errors):
        """Recompute the radio's last waypoint from world-space XY errors in metres."""
        if errors.shape != self.actions.shape:
            raise ValueError("one XY position error is required per stage")
        self.lib.rally_batch_localize(self.handle, errors, self._planner_buffer)

    def preview(self, due):
        """Gather only the requested snapshot features for cars transmitting now."""
        if self._columns is None:
            return self._planner_buffer[due]
        return self._planner_buffer[np.flatnonzero(due)[:, None], self._columns]

    def listen(self, *, shuffle=None, running=None):
        if self.scripted:
            self.lib.rally_batch_warnings(self.handle, self.symbols)
        if shuffle is not None and self.due.any():
            due = running & (self.due != 0)
            self.symbols[due] = shuffle.permutation(self.symbols[due])
        self.lib.rally_batch_listen(self.handle, self.symbols, self._driver_buffer)
        if self.signed:
            # (0,0) in flight, (1,0) for bit 0, (0,1) for bit 1.
            symbols = self._driver_buffer[:, LOCAL_DIM:LOCAL_DIM + 2]
            np.subtract(symbols[:, 1], symbols[:, 0], out=symbols[:, 0])

    def step(self, actions, next_seeds):
        self.actions[:] = actions
        self.lib.rally_batch_step(
            self.handle, self.actions, next_seeds, self.rewards, self.status, self._planner_buffer, self.due
        )


def driver_dim(channel):
    if channel.mode == "local":
        return LOCAL_DIM
    if channel.mode in SIGNED_MODES:
        return LOCAL_DIM + 1
    if channel.mode in ("learned", "random"):
        # Only the emitted one-hot symbol, not the age clock or unused categories.
        # Before first delivery all symbol inputs are zero.
        return LOCAL_DIM + (1 << channel.bits)
    if channel.mode == "full":
        # Current speed is already local, and the live map's age is always zero.
        return LOCAL_DIM + PLANNER_DIM - 1
    if channel.mode == "delayed":
        return LOCAL_DIM + PLANNER_DIM + 1  # snapshot speed and age both matter
    return LOCAL_DIM + 16 + 1  # one-hot symbol and age


class Exploration(NamedTuple):
    """Where to inject noise and how much of the learned standard deviation to use."""

    squash: bool = False
    scale: float = 1.0

    def action(self, sample):
        # In the original mode the simulator clips the Gaussian draw.
        return sample.tanh() if self.squash else sample


def checkpoint_width(saved):
    # Early checkpoints have no width metadata. A direct actor has no local layer.
    local = saved["team"].get("driver.local.weight")
    return 0 if local is None else local.shape[0]


@torch.no_grad()
def constrain_direct(head, *, symmetric=False, keep=None):
    """Project a direct actor and its gradients. Adam starts with zero moments.

    Reflection swaps the ray pairs, negates slip, yaw, wheel and steering, and
    preserves speed and pedal. Only one member of each tied pair counts toward
    the budget. Keep the pedal bias for the same calibration as the control.
    """
    weight, bias = head.weight, head.bias
    if weight.shape != (2, LOCAL_DIM):
        raise ValueError("constraints require a direct local actor")
    size = 12 if symmetric else 24
    if keep is not None and not 1 <= keep <= size:
        raise ValueError(f"keep must be between 1 and {size}")

    mask = torch.ones((2, LOCAL_DIM + 1), dtype=torch.bool, device=weight.device)
    if symmetric:
        reflection = torch.tensor([6, 5, 4, 3, 2, 1, 0, 7, 8, 9, 10], device=weight.device)
        sign = weight.new_tensor([[-1] * 8 + [1] * 3, [1] * 8 + [-1] * 3])

        def project(w):
            return (w + sign * w.index_select(1, reflection)) * 0.5

        weight.copy_(project(weight))
        # For ranking, represent each pair by its left coefficient.
        mask[0, [3, 4, 5, 6, 7, 11]] = False
        mask[1, [4, 5, 6, 8, 9, 10]] = False
    if keep is not None and keep < size:
        magnitude = torch.cat((weight, bias[:, None]), dim=1).abs()
        magnitude[~mask] = torch.inf
        magnitude[1, -1] = torch.inf
        drop = magnitude.flatten().argsort(stable=True)[:size - keep]
        mask.view(-1)[drop] = False
    if symmetric:
        mask[:, 4:7] = mask[:, :3].flip(1)

    weights, biases = mask[:, :-1], mask[:, -1]
    weight.mul_(weights)
    bias.mul_(biases)
    weight.register_hook(lambda grad: (project(grad) if symmetric else grad) * weights)
    bias.register_hook(lambda grad: grad * biases)


class Driver(nn.Module):
    """Memoryless System 1. Width zero feeds sensors straight into the control head."""

    def __init__(self, obs_dim, width, *, residual=False):
        super().__init__()
        self.width = width
        self.residual = residual
        self.local = nn.Linear(LOCAL_DIM, width) if width else None
        self.mean = nn.Linear(width or LOCAL_DIM, 2)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))
        # Training only: value prediction does not compete for actor units.
        self.critic_local = nn.Linear(LOCAL_DIM, 64)
        self.critic = nn.Sequential(nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.orthogonal_(self.mean.weight, 0.01)
        nn.init.zeros_(self.mean.bias)
        if residual:
            if not width or obs_dim != LOCAL_DIM:
                raise ValueError("residual requires a hidden local driver")
            # Same initial function and RNG state as the plain MLP. The linear
            # path starts at zero and shares its output bias and calibration.
            self.mean.in_features += LOCAL_DIM
            self.mean.weight = nn.Parameter(nn.functional.pad(self.mean.weight.detach(), (0, LOCAL_DIM)))
        # Split the input weights so masking the preview preserves the same
        # initialization for every shared parameter at a given seed.
        extra = obs_dim - LOCAL_DIM
        if not width and extra:
            # Extend the direct head only after initializing the shared weights.
            self.mean.in_features = obs_dim
            self.mean.weight = nn.Parameter(nn.functional.pad(self.mean.weight.detach(), (0, extra)))
        self.context = nn.Linear(extra, width, bias=False) if extra and width else None
        self.critic_context = nn.Linear(extra, 64, bias=False) if extra else None

    def features(self, obs):
        if self.local is None:
            return obs
        z = self.local(obs[..., :LOCAL_DIM])
        if self.context is not None:
            z = z + self.context(obs[..., LOCAL_DIM:])
        hidden = torch.tanh(z)
        return torch.cat((hidden, obs), dim=-1) if self.residual else hidden

    def controls(self, hidden):
        return torch.tanh(self.mean(hidden))

    def value(self, obs):
        z = self.critic_local(obs[..., :LOCAL_DIM])
        if self.critic_context is not None:
            z = z + self.critic_context(obs[..., LOCAL_DIM:])
        return self.critic(z).squeeze(-1)

    def distribution(self, obs, exploration):
        hidden = self.features(obs)
        center = self.mean(hidden) if exploration.squash else self.controls(hidden)
        std = self.log_std.exp()
        if exploration.scale != 1.0:
            std = std * exploration.scale
        return Normal(center, std)

    def forward(self, obs, exploration=Exploration()):
        return self.distribution(obs, exploration), self.value(obs)


class Sender(nn.Module):
    """One affine Bernoulli decision over sparse inputs or a full-map categorical policy."""

    def __init__(self, channel, temperature=1.):
        super().__init__()
        self.binary = channel.mode == "waypoint"
        self.temperature = temperature
        scale = None
        if self.binary:
            # Each straight-ahead point should read (0, 1). The speed column
            # already holds snapshot speed / 40 and must not be rescaled.
            factors = [MAP_RANGE / d for d in channel.waypoints for _ in (0, 1)]
            if channel.sender_speed:
                factors.append(1.)
            if any(f != 1 for f in factors):
                scale = torch.tensor(factors)
            inputs = len(factors)
            self.trunk = nn.Identity()
            self.logits = nn.Linear(inputs, 1)
        else:
            inputs = PLANNER_DIM
            self.trunk = nn.Sequential(nn.Linear(inputs, SENDER_WIDTH), nn.Tanh())
            self.logits = nn.Linear(SENDER_WIDTH, 2**channel.bits)
        self.register_buffer("scale", scale, persistent=False)
        self.critic = nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.orthogonal_(self.logits.weight, 0.01)
        nn.init.zeros_(self.logits.bias)

    def normalize(self, planner):
        return planner if self.scale is None else planner * self.scale

    def messages(self, planner):
        return self.logits(self.trunk(self.normalize(planner)))

    def greedy(self, planner):
        logits = self.messages(planner)
        return logits.squeeze(-1) >= 0 if self.binary else logits.argmax(-1)

    def forward(self, planner):
        inputs = self.normalize(planner)
        logits = self.logits(self.trunk(inputs))
        # Collection and PPO both use this distribution. Greedy evaluation
        # above uses the raw sign, invariant to positive temperature.
        if self.temperature != 1.:
            logits = logits / self.temperature
        policy = Bernoulli(logits=logits.squeeze(-1)) if self.binary else Categorical(logits=logits)
        return policy, self.critic(inputs).squeeze(-1)


class Team(nn.Module):
    """The networks share a reward, never features or gradients."""

    def __init__(self, channel, width=DRIVER_WIDTH, *, car=DEFAULT_CAR, road_profile="classic",
                 sender_temperature=1., residual=False):
        super().__init__()
        self.car = car
        self.road_profile = road_profile
        self.driver = Driver(driver_dim(channel), width, residual=residual)
        self.sender = Sender(channel, sender_temperature) if channel.mode in ("learned", "waypoint") else None

    @classmethod
    def from_checkpoint(cls, saved):
        channel = Channel(**saved["channel"])
        team = cls(channel, checkpoint_width(saved), car=saved.get("car", "stock"),
                   road_profile=saved.get("road_profile", "classic"),
                   sender_temperature=saved.get("sender_temperature", 1.), residual=saved.get("residual", False))
        team.load_state_dict(saved["team"])
        return team.eval()

    def start_from_driver(self, checkpoint):
        """Transfer the local policy, critic and exploration scale, not optimizer history."""
        if checkpoint["channel"]["mode"] != "local":
            raise ValueError("--from-driver requires a local-only checkpoint")
        weights = {key.removeprefix("driver."): value for key, value in checkpoint["team"].items()}
        if checkpoint_width(checkpoint) != self.driver.width:
            raise ValueError("--from-driver requires the same driver width")
        if checkpoint.get("residual", False) != self.driver.residual:
            raise ValueError("--from-driver requires the same residual architecture")
        scale = checkpoint.get("exploration", {}).get("scale", 1.0)
        if scale != 1.0:
            weights["log_std"] = weights["log_std"] + float(np.log(scale))
        if self.driver.critic_context is not None:
            # At handoff, no new observation can change a decision. Both paths can learn.
            if self.driver.context is not None:
                weights["context.weight"] = torch.zeros_like(self.driver.context.weight)
            else:
                extra = self.driver.mean.in_features - LOCAL_DIM
                weights["mean.weight"] = nn.functional.pad(weights["mean.weight"], (0, extra))
            weights["critic_context.weight"] = torch.zeros_like(self.driver.critic_context.weight)
        self.driver.load_state_dict(weights)


def score_seconds(status, ticks):
    return np.where(status == FINISHED, ticks / TICKS_PER_SECOND, FAILURE_SECONDS)


class Rollout:
    """Advance exactly horizon ticks. The final value bootstraps the next decision."""

    def __init__(self, env, team, horizon, seed, hairpin_fraction=0.0, *, sender_rng=None):
        self.sender_rng = sender_rng
        n = len(env.status)
        self.env, self.team = env, team
        self.exploration = Exploration()
        self.rng = np.random.default_rng(seed)
        self.hairpin_fraction = hairpin_fraction
        if hairpin_fraction:
            # Independent RNG so practice does not advance the ordinary seed stream.
            self.practice = self.rng.spawn(1)[0]
            pool = self.practice.integers(*TRAIN_SEEDS, 16384, dtype=np.uint32)
            self.hairpins = hairpin_seeds(pool, radius=21, approach=0, road_profile=env.road_profile)
        self.ticks = np.zeros(n, np.int64)
        shape = (horizon, n)
        self.obs = torch.zeros(*shape, env.driver.shape[1])
        self.action = torch.zeros(*shape, 2)
        self.logp, self.reward, self.done = (torch.zeros(shape) for _ in range(3))
        self.value = torch.zeros(horizon + 1, n)
        if team.sender is not None:
            self.planner = torch.zeros(*shape, env.planner_dim)
            self.due = torch.zeros_like(self.value, dtype=torch.bool)
            self.symbol = torch.zeros(shape, dtype=torch.float32 if team.sender.binary else torch.int64)
            self.symbol_logp, self.sender_value = torch.zeros(shape), torch.zeros_like(self.value)
        env.reset(self.draw_seeds(n))
        self.next_seeds = self.draw_seeds(n)

    def draw_seeds(self, count):
        seeds = self.rng.integers(*TRAIN_SEEDS, count, dtype=np.uint32)
        if self.hairpin_fraction and count:
            replace = self.practice.random(count) < self.hairpin_fraction
            seeds[replace] = self.practice.choice(self.hairpins, size=replace.sum())
        return seeds

    def send(self, t, bootstrap=False):
        """At the rollout boundary only estimate value; no sender action is committed."""
        self.due[t] = torch.from_numpy(self.env.due)
        due = self.due[t]
        if due.any():
            planner = torch.from_numpy(self.env.preview(due.numpy()))
            policy, value = self.team.sender(planner)
            if self.team.sender.binary:
                symbol = torch.bernoulli(policy.probs, generator=self.sender_rng)
            else:
                symbol = torch.multinomial(policy.probs, 1, generator=self.sender_rng).squeeze(-1)
            self.sender_value[t, due] = value
            self.env.symbols[due.numpy()] = symbol.numpy()
            if not bootstrap:
                self.planner[t, due] = planner
                self.symbol[t, due] = symbol
                self.symbol_logp[t, due] = policy.log_prob(symbol)

    @torch.no_grad()
    def collect(self):
        """Fill the buffers and return (status, score) for every episode that ended."""
        env, driver = self.env, self.team.driver
        ended = []
        for t in range(len(self.obs)):
            if self.team.sender is not None:
                self.send(t)
            env.listen()
            self.obs[t] = torch.from_numpy(env.driver)
            policy, self.value[t] = driver(self.obs[t], self.exploration)
            # Keep the latent draw. The fixed tanh Jacobian cancels in the PPO
            # ratio, and inverting an action rounded to ±1 would be singular.
            self.action[t] = policy.sample()
            self.logp[t] = policy.log_prob(self.action[t]).sum(-1)
            env.step(self.exploration.action(self.action[t]).numpy(), self.next_seeds)

            done = env.status != RUNNING
            self.reward[t] = torch.from_numpy(env.rewards)
            self.done[t] = torch.from_numpy(done)
            self.next_seeds[done] = self.draw_seeds(done.sum())
            self.ticks += 1
            ended += zip(env.status[done], score_seconds(env.status[done], self.ticks[done]))
            self.ticks[done] = 0

        # Zero-delay drivers need a provisional symbol to estimate the next value.
        # The next rollout replaces it at this same tick before taking any action.
        if self.team.sender is not None:
            self.send(len(self.obs), bootstrap=True)
        env.listen()
        self.value[-1] = driver.value(torch.from_numpy(env.driver))
        return ended


def gae(reward, done, value, acts):
    """Advantages that decay by lambda once per action, not once per tick.

    acts marks the ticks where the network chose something; it and value have one more row than reward.
    Between choices lambda is 1, which cancels the values there and leaves the discounted reward.
    """
    lam = torch.where(acts[1:], LAMBDA, 1.0)
    advantage = torch.zeros_like(reward)
    carry = torch.zeros_like(reward[0])
    for t in reversed(range(len(reward))):
        alive = 1 - done[t]
        delta = reward[t] + GAMMA * alive * value[t + 1] - value[t]
        carry = advantage[t] = delta + GAMMA * lam[t] * alive * carry
    return advantage


def normalize(x):
    return (x - x.mean()) / (x.std(correction=0) + 1e-8)


def policy_loss(logp, old_logp, advantage):
    ratio = (logp - old_logp).exp()
    return -torch.min(ratio * advantage, ratio.clamp(1 - CLIP, 1 + CLIP) * advantage).mean()


def update(team, optimizer, roll):
    """PPO on the shared reward: one driver term per tick, one sender term per decision."""
    reward, done = REWARD_SCALE * roll.reward, roll.done
    advantage = gae(reward, done, roll.value, torch.ones_like(roll.value, dtype=torch.bool))
    target = advantage + roll.value[:-1]
    advantage = normalize(advantage)
    if team.sender is not None:
        due = roll.due[:-1]
        # The sender's baseline reads only what the sender sees, so it cannot absorb the symbol's effect.
        # Off its decisions the driver's estimate of the same return stands in; it only matters where the
        # rollout stops mid-packet.
        sender_value = torch.where(roll.due, roll.sender_value, roll.value)
        sender_advantage = gae(reward, done, sender_value, roll.due)
        sender_target = sender_advantage + sender_value[:-1]
        sender_advantage[due] = normalize(sender_advantage[due])

    for _ in range(EPOCHS):
        # Keep whole horizons together so every sender minibatch contains decisions.
        for envs in torch.randperm(reward.shape[1]).chunk(MINIBATCHES):
            policy, value = team.driver(roll.obs[:, envs], roll.exploration)
            logp = policy.log_prob(roll.action[:, envs]).sum(-1)
            loss = policy_loss(logp, roll.logp[:, envs], advantage[:, envs])
            loss = loss + VALUE_COEF * mse_loss(value, target[:, envs])
            if team.sender is not None:
                chose = due[:, envs]
                policy, value = team.sender(roll.planner[:, envs][chose])
                logp = policy.log_prob(roll.symbol[:, envs][chose])
                old_logp = roll.symbol_logp[:, envs][chose]
                loss = loss + policy_loss(logp, old_logp, sender_advantage[:, envs][chose])
                loss = loss + VALUE_COEF * mse_loss(value, sender_target[:, envs][chose])
                loss = loss - SENDER_ENTROPY_COEF * policy.entropy().mean()
            optimizer.zero_grad()
            loss.backward()
            for network in team.children():
                nn.utils.clip_grad_norm_(network.parameters(), MAX_GRAD_NORM)
            optimizer.step()


class Validation:
    """Select the lowest capped time, but require meaningful progress to reset patience."""

    def __init__(self):
        self.best = self.reference = float("inf")
        self.stale = 0

    def record(self, score, finish_rate):
        improved = score < self.best
        self.best = min(self.best, score)
        if finish_rate < MIN_FINISH_RATE:
            self.stale = 0
        elif score <= self.reference - MIN_GAIN_SECONDS:
            self.reference = score
            self.stale = 0
        else:
            self.stale += 1
        return improved

    @property
    def plateau(self):
        return self.stale >= PLATEAU_CHECKS


def train(args, channel, path, parent):
    torch.manual_seed(args.seed)
    team = Team(channel, args.width, car=args.car, road_profile=args.road_profile,
                sender_temperature=args.sender_temperature, residual=args.residual)
    sender_rng = None
    if parent is not None:
        team.start_from_driver(parent)
        # Match road draws, driver noise and minibatch permutations across branches.
        # Neither creating the sender nor sampling its packets may advance these streams.
        seed = np.random.SeedSequence([args.seed, 1])
        torch.manual_seed(args.seed)
        if team.sender is not None:
            sender_rng = torch.Generator().manual_seed(args.seed + 2**32 + 1)
    else:
        seed = args.seed
    if args.symmetric or args.keep_weights:
        constrain_direct(team.driver.mean, symmetric=args.symmetric, keep=args.keep_weights)
    validation = Validation()
    stop_on_plateau = channel.mode == "local" and not args.from_driver and not args.fixed_budget
    optimizer = torch.optim.Adam(team.parameters(), lr=args.lr, eps=1e-5)
    path.parent.mkdir(parents=True, exist_ok=True)
    if args.snapshots:
        args.snapshots.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with Batch(args.envs, channel, args.time_penalty, args.strong_finish,
               car=team.car, road_profile=team.road_profile) as env:
        roll = Rollout(env, team, args.horizon, seed, args.hairpin_fraction, sender_rng=sender_rng)
        for number in range(1, args.updates + 1):
            started = time.perf_counter()
            fraction = (number - 1) / max(1, args.updates - 1)
            if args.final_lr is not None:
                optimizer.param_groups[0]["lr"] = args.lr + fraction * (args.final_lr - args.lr)
            # Hold the scale fixed across both sampling and all PPO epochs.
            roll.exploration = Exploration(args.squash, (1 - fraction) + fraction * args.final_noise_scale)
            ended = roll.collect()
            update(team, optimizer, roll)
            line = f"update {number}/{args.updates}  reward/tick {roll.reward.mean():.4f}  episodes {len(ended)}"
            if ended:
                status, scores = zip(*ended)
                line += f"  finished {np.mean(np.equal(status, FINISHED)):.0%}  score {np.mean(scores):.1f}s"
            print(f"{line}  ticks/s {roll.reward.numel() / (time.perf_counter() - started):.0f}", flush=True)
            if number % args.validate_every and number != args.updates:
                continue
            result = evaluate(team, channel, VALIDATION_EPISODES, seed_start=VALIDATION_SEED_START)
            score, rate = result["mean_score_seconds"], result["finish_rate"]
            improved = validation.record(score, rate)
            if improved or args.snapshots:
                checkpoint = {
                    "channel": channel._asdict(), "seed": args.seed, "updates": number,
                    "team": team.state_dict(), "validation": result,
                    "time_penalty": args.time_penalty, "hairpin_fraction": args.hairpin_fraction,
                    "strong_finish": args.strong_finish, "width": args.width, "car": team.car,
                    "road_profile": team.road_profile,
                    "sender_temperature": args.sender_temperature,
                    "residual": args.residual, "symmetric": args.symmetric, "keep_weights": args.keep_weights,
                    "lr": args.lr, "final_lr": args.final_lr, "budget": args.updates,
                    "exploration": roll.exploration._asdict(), "final_noise_scale": args.final_noise_scale,
                    "from_driver": str(args.from_driver) if args.from_driver else None,
                }
                if args.snapshots:
                    torch.save(checkpoint, args.snapshots / f"{path.stem}-u{number}.pt")
                if improved:
                    torch.save(checkpoint, partial)
                    partial.replace(path)
            print(f"validation {number}  finished {rate:.1%}  score {score:.3f}s"
                  f"  best {validation.best:.3f}s", flush=True)
            if stop_on_plateau and validation.plateau:
                print(f"validation plateau at update {number}")
                break
        else:
            print("update budget reached" + (" without a validation plateau" if stop_on_plateau else ""))
    print(f"best checkpoint: {path}")


@torch.no_grad()
def drive_stages(team, channel, seeds, observe=None, *, sample=None, shuffle=None, entries=None,
                 position_errors=None):
    """Optional shuffle permutes simultaneous packets among still-active cars, before delay."""
    episodes = len(seeds)
    outcome = np.zeros(episodes, np.uint8)
    ticks = np.zeros(episodes, np.int64)
    driver = team.driver
    with Batch(episodes, channel, car=team.car, road_profile=team.road_profile) as env:
        env.reset(seeds)
        if entries is not None:
            env.set_course(entries)
        running = outcome == RUNNING
        while running.any():
            if team.sender is not None and env.due.any():
                due = running & (env.due != 0)
                if due.any():
                    if position_errors is not None:
                        # Still-running stages share the same 1 Hz packet clock.
                        env.localize(next(position_errors))
                    env.symbols[due] = team.sender.greedy(torch.from_numpy(env.preview(due))).numpy()
            env.listen(shuffle=shuffle, running=running)
            if observe is not None:
                observe(env, running)
            obs = torch.from_numpy(env.driver)
            if sample is None:
                actions = driver.controls(driver.features(obs))
            else:
                actions = sample.action(driver.distribution(obs, sample).sample())
            env.step(actions.numpy(), seeds)
            ticks[running] += 1
            outcome[running] = env.status[running]
            running = outcome == RUNNING
    return outcome, ticks


def evaluate(team, channel, episodes, *, seed_start=EVAL_SEED_START):
    seeds = np.arange(seed_start, seed_start + episodes, dtype=np.uint32)
    outcome, ticks = drive_stages(team, channel, seeds)
    return {
        "episodes": episodes,
        "mean_score_seconds": float(score_seconds(outcome, ticks).mean()),
        "finish_rate": float((outcome == FINISHED).mean()),
        "outcomes": {name: int((outcome == code).sum()) for code, name in enumerate(OUTCOMES) if code != RUNNING},
    }


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main():
    parser = argparse.ArgumentParser(description="Train or evaluate one rally channel mode.")
    parser.add_argument("--mode", choices=MODES, help="default: local. brake-signed: one scripted bit/s "
                        "on the same signed channel as waypoint (brake is the original 2.5 Hz demo).")
    parser.add_argument("--car", choices=CARS, help="Rally2 wheel power (default 180kw), 124 MPH; "
                        "stock: 89.5 MPH; high-limit/boost: 224 MPH. Evaluation uses the checkpoint car by default.")
    parser.add_argument("--road-profile", choices=ROAD_PROFILES,
                        help="classic (default), or sprint: longer straights and 10%% straight-only stages; "
                             "inherits the checkpoint profile when resuming or evaluating")
    parser.add_argument("--bits", type=int, choices=(0, 1, 2, 4), help="default: 2; fixed except in learned/pace")
    parser.add_argument("--distance", type=int, help="waypoint lookahead, in metres along the road (5:5:140)")
    parser.add_argument("--sender-speed", action="store_true", default=None, help="append speed at packet capture to waypoint XY")
    parser.add_argument("--sender-temperature", type=float, default=1., help="waypoint sampling temperature during PPO (default 1)")
    parser.add_argument("--near-distance", type=int, help="prepend another waypoint closer than --distance, in metres")
    parser.add_argument("--delay", type=int, choices=DELAYS, help="milliseconds, default: 400; unused by local/full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, choices=(0, 2, 3, 4, 6, 8, 16),
                        help="driver hidden units (default: 0 for direct control, or inferred from checkpoint)")
    parser.add_argument("--residual", action="store_true", help="learn a direct skip around the local hidden layer")
    parser.add_argument("--symmetric", action="store_true", help="tie reflected steering and pedal coefficients")
    parser.add_argument("--keep-weights", type=positive, help="keep pedal bias and largest remaining donor coefficients")
    parser.add_argument("--strong-finish", action="store_true", help="train with +25/-15 instead of +10/-5")
    parser.add_argument("--time-penalty", type=float, default=DEFAULT_TIME_PENALTY,
                        help="training reward subtracted every 50 ms, including the terminal tick (default: 0.01)")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="initial Adam learning rate")
    parser.add_argument("--final-lr", type=float, help="decay linearly to this rate over the update budget")
    parser.add_argument("--squash", action="store_true", help="sample driver noise before tanh instead of after")
    parser.add_argument("--final-noise-scale", type=float, default=1.0,
                        help="linearly scale learned driver standard deviations from 1 to this fraction")
    parser.add_argument("--fixed-budget", action="store_true", help="disable plateau stopping for matched runs")
    parser.add_argument("--hairpin-fraction", type=float, default=0.0,
                        help="fraction of training resets drawn from roads with 20–21 m radius turns")
    parser.add_argument("--snapshots", type=Path, help="also save every validation checkpoint in this directory")
    parser.add_argument("--envs", type=positive, default=64)
    parser.add_argument("--horizon", type=positive, default=128, help="trained ticks per env per update")
    parser.add_argument("--updates", type=positive, default=1000, help="update cap; solo pretraining stops on plateau")
    parser.add_argument("--validate-every", type=positive, default=25, metavar="N", help="updates between validation checks")
    parser.add_argument("--checkpoint", type=Path, help="save best validation checkpoint here, or load it for --eval")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--eval", type=positive, metavar="N", help="score a checkpoint on N held-out test stages")
    operation.add_argument("--from-driver", type=Path, help="fine-tune a local checkpoint for a fixed update budget")
    args = parser.parse_args()
    # Inherit the width for both evaluation and transfer. Only evaluation inherits the channel.
    source = args.checkpoint if args.eval else args.from_driver
    saved = torch.load(source, weights_only=True) if source else None
    default_bits = 1 if args.mode in SIGNED_MODES else 2
    base = Channel(**saved["channel"]) if args.eval and saved else Channel("local", default_bits, 400)
    flags = (args.mode, args.bits, args.delay, args.distance, args.sender_speed, args.near_distance)
    try:
        channel = Channel.resolve(*(default if flag is None else flag for flag, default in zip(flags, base)))
    except ValueError as error:
        parser.error(str(error))
    suffix = "-tune" if args.from_driver else ""
    if args.car is None:
        args.car = saved.get("car", "stock") if args.eval and saved else DEFAULT_CAR
    if args.car != "stock":
        suffix += f"-{args.car}"
    if args.road_profile is None:
        args.road_profile = saved.get("road_profile", "classic") if saved else "classic"
    if args.road_profile != "classic":
        suffix += f"-{args.road_profile}"
    if channel.distance:
        suffix += "".join(f"-{d}m" for d in channel.waypoints)
        if channel.sender_speed:
            suffix += "-speed"
    if args.sender_temperature != 1.:
        if channel.mode != "waypoint" or not np.isfinite(args.sender_temperature) or args.sender_temperature <= 0:
            parser.error("--sender-temperature must be positive, finite and used with waypoint mode")
        suffix += f"-temp{args.sender_temperature}"
    inferred = checkpoint_width(saved) if saved else DRIVER_WIDTH
    if saved and args.width is not None and args.width != inferred:
        parser.error(f"checkpoint has a {inferred}-unit driver")
    if args.width is None:
        args.width = inferred
    if saved and saved.get("residual", False):
        args.residual = True
    if args.residual:
        if not args.width or channel.mode != "local" or (saved and not saved.get("residual", False)):
            parser.error("--residual requires a hidden local driver and a matching source if supplied")
        suffix += "-residual"
    if args.symmetric or args.keep_weights:
        if args.width or channel.mode != "local" or args.eval:
            parser.error("direct constraints are training options for width 0 local drivers")
        if args.symmetric:
            suffix += "-symmetric"
        if args.keep_weights:
            if not args.from_driver or args.keep_weights > (12 if args.symmetric else 24):
                parser.error("--keep-weights requires a donor and cannot exceed its independent coefficient count")
            suffix += f"-keep{args.keep_weights}"
    if args.width != 8:  # Original eight-unit files have no width suffix.
        suffix += f"-w{args.width}"
    if args.strong_finish:
        suffix += "-strong"
    if not 0 < args.final_noise_scale <= 1:
        parser.error("--final-noise-scale must be in (0, 1]")
    if args.squash:
        suffix += "-squash"
    if args.final_noise_scale != 1.0:
        suffix += f"-noise{args.final_noise_scale}"
    if not 0 <= args.hairpin_fraction <= 1:
        parser.error("--hairpin-fraction must be between 0 and 1")
    if not np.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive and finite")
    if args.final_lr is not None and not 0 <= args.final_lr <= args.lr:
        parser.error("--final-lr must be between zero and --lr")
    if not np.isfinite(args.time_penalty) or args.time_penalty < 0:
        parser.error("--time-penalty must be finite and nonnegative")
    if args.time_penalty != DEFAULT_TIME_PENALTY:
        suffix += f"-p{args.time_penalty}"
    name = f"{channel.mode}-{channel.bits}b-{channel.delay}ms-s{args.seed}{suffix}.pt"
    path = args.checkpoint or ROOT / "checkpoints" / name

    if not args.eval:
        if channel.mode in ("learned", "waypoint") and args.horizon < TICKS_PER_DECISION:
            parser.error(f"--horizon must be at least {TICKS_PER_DECISION}, so every env makes a sender decision")
        if args.from_driver and path.resolve() == args.from_driver.resolve():
            parser.error("use a separate output checkpoint to preserve the pretrained driver")
        train(args, channel, path, saved)
        return
    saved = saved or torch.load(path, weights_only=True)
    if channel != Channel(**saved["channel"]):
        parser.error(f"{path} was trained with {saved['channel']}, not {channel._asdict()}")
    team = Team.from_checkpoint(saved)
    team.car = args.car
    team.road_profile = args.road_profile
    result = {"checkpoint": str(path), "car": team.car, "road_profile": team.road_profile,
              **saved["channel"], "seed": saved["seed"], "updates": saved["updates"],
              "width": team.driver.width, "strong_finish": saved.get("strong_finish", False)}
    print(json.dumps(result | evaluate(team, channel, args.eval), indent=2))


if __name__ == "__main__":
    main()
