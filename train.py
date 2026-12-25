"""PPO reference for the rally experiment: an eight-unit driver and an optional symbol sender.

    python train.py --checkpoint checkpoints/driver.pt
    python train.py --from-driver checkpoints/driver.pt --mode full
    python train.py --checkpoint checkpoints/driver.pt --eval 200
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
from torch.distributions import Categorical, Normal
from torch.nn.functional import mse_loss

ROOT = Path(__file__).resolve().parent

# Bit budgets each mode accepts, in the native ABI's mode order.
BITS = {"local": (0,), "learned": (1, 2, 4), "brake": (1,), "pace": (2, 4), "full": (0,), "delayed": (0,)}
MODES = tuple(BITS)
DELAYS = (0, 100, 200, 400)
OUTCOMES = ("running", "finished", "offroad", "timeout", "stalled")
RUNNING, FINISHED = 0, 1

LOCAL_DIM, PLANNER_DIM, HIDDEN_DIM = 11, 59, 8
TICKS_PER_SECOND, TICKS_PER_DECISION, FAILURE_SECONDS = 20, 8, 60.0
TRAIN_SEEDS = (0, 2**30)
EVAL_SEED_START = 2**30
VALIDATION_SEED_START = 2**31  # checkpoint selection must not see the final test stages
VALIDATION_EPISODES, PLATEAU_CHECKS = 64, 5
MIN_FINISH_RATE, MIN_GAIN_SECONDS = 0.5, 0.25

LEARNING_RATE, EPOCHS, MINIBATCHES = 3e-4, 4, 4
CLIP, VALUE_COEF, SENDER_ENTROPY_COEF, MAX_GRAD_NORM = 0.2, 0.5, 0.01, 0.5
GAMMA, LAMBDA = 0.995, 0.95
REWARD_SCALE = 0.1  # keep critic targets near unit scale


class Channel(NamedTuple):
    mode: str
    bits: int
    delay: int

    @classmethod
    def resolve(cls, mode, bits, delay):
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
        "create": (handle, [ctypes.c_int] * 4),
        "free": (None, [handle]),
        "reset": (None, [handle, seeds, matrix, flags]),
        "listen": (None, [handle, array(np.int32, 1), matrix]),
        "step": (None, [handle, matrix, seeds, array(np.float32, 1), flags, matrix, flags]),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, f"rally_batch_{name}")
        function.restype, function.argtypes = restype, argtypes
    return lib


class Batch:
    """The native simulator. Its arrays are overwritten in place by every call.

    Each tick is listen() then step(); step() restarts finished episodes from next_seeds.
    A planner row is only refreshed when that env's decision is due.
    """

    def __init__(self, n, channel):
        self.lib = load_native()
        self.handle = self.lib.rally_batch_create(n, MODES.index(channel.mode), channel.bits, channel.delay)
        if not self.handle:
            raise ValueError(f"the native simulator rejected {n} envs with {channel}")
        self.planner = np.zeros((n, PLANNER_DIM), np.float32)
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
        self.lib.rally_batch_reset(self.handle, seeds, self.planner, self.due)

    def listen(self):
        self.lib.rally_batch_listen(self.handle, self.symbols, self._driver_buffer)

    def step(self, actions, next_seeds):
        self.actions[:] = actions
        self.lib.rally_batch_step(
            self.handle, self.actions, next_seeds, self.rewards, self.status, self.planner, self.due
        )


def driver_dim(channel):
    if channel.mode == "local":
        return LOCAL_DIM
    if channel.mode == "full":
        # Current speed is already local, and the live map's age is always zero.
        return LOCAL_DIM + PLANNER_DIM - 1
    if channel.mode == "delayed":
        return LOCAL_DIM + PLANNER_DIM + 1  # snapshot speed and age both matter
    return LOCAL_DIM + 16 + 1  # one-hot symbol and age


class Driver(nn.Module):
    """System 1: one hidden layer, no persistent state between ticks."""

    def __init__(self, obs_dim):
        super().__init__()
        self.local = nn.Linear(LOCAL_DIM, HIDDEN_DIM)
        self.mean = nn.Linear(HIDDEN_DIM, 2)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))
        # Training only: value prediction does not compete for the eight actor units.
        self.critic_local = nn.Linear(LOCAL_DIM, 64)
        self.critic = nn.Sequential(nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        nn.init.orthogonal_(self.mean.weight, 0.01)
        nn.init.zeros_(self.mean.bias)
        # Split the input weights so masking the preview preserves the same
        # initialization for every shared parameter at a given seed.
        extra = obs_dim - LOCAL_DIM
        self.context = nn.Linear(extra, HIDDEN_DIM, bias=False) if extra else None
        self.critic_context = nn.Linear(extra, 64, bias=False) if extra else None

    def features(self, obs):
        z = self.local(obs[..., :LOCAL_DIM])
        if self.context is not None:
            z = z + self.context(obs[..., LOCAL_DIM:])
        return torch.tanh(z)

    def controls(self, hidden):
        return torch.tanh(self.mean(hidden))

    def value(self, obs):
        z = self.critic_local(obs[..., :LOCAL_DIM])
        if self.critic_context is not None:
            z = z + self.critic_context(obs[..., LOCAL_DIM:])
        return self.critic(z).squeeze(-1)

    def forward(self, obs):
        policy = Normal(self.controls(self.features(obs)), self.log_std.exp())
        return policy, self.value(obs)


class Sender(nn.Module):
    """System 2: maps the road ahead and the speed to one of 2^bits symbols."""

    def __init__(self, bits):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(PLANNER_DIM, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh())
        self.logits = nn.Linear(128, 2**bits)
        self.value = nn.Linear(128, 1)
        nn.init.orthogonal_(self.logits.weight, 0.01)
        nn.init.zeros_(self.logits.bias)

    def forward(self, planner):
        features = self.trunk(planner)
        return self.logits(features), self.value(features).squeeze(-1)


class Team(nn.Module):
    """The networks share a reward, never features or gradients. Only learned mode has a sender."""

    def __init__(self, channel):
        super().__init__()
        self.driver = Driver(driver_dim(channel))
        self.sender = Sender(channel.bits) if channel.mode == "learned" else None

    def start_from_driver(self, checkpoint):
        """Transfer the local policy, critic and exploration scale, not optimizer history."""
        if checkpoint["channel"]["mode"] != "local":
            raise ValueError("--from-driver requires a local-only checkpoint")
        weights = {key.removeprefix("driver."): value for key, value in checkpoint["team"].items()}
        if self.driver.context is not None:
            # At handoff, no new observation can change a decision. Both paths can learn.
            weights["context.weight"] = torch.zeros_like(self.driver.context.weight)
            weights["critic_context.weight"] = torch.zeros_like(self.driver.critic_context.weight)
        self.driver.load_state_dict(weights)


def score_seconds(status, ticks):
    return np.where(status == FINISHED, ticks / TICKS_PER_SECOND, FAILURE_SECONDS)


class Rollout:
    """Advance exactly horizon ticks. The final value bootstraps the next decision."""

    def __init__(self, env, team, horizon, seed):
        n = len(env.status)
        self.env, self.team = env, team
        self.rng = np.random.default_rng(seed)
        self.ticks = np.zeros(n, np.int64)
        shape = (horizon, n)
        self.obs = torch.zeros(*shape, env.driver.shape[1])
        self.action = torch.zeros(*shape, 2)
        self.logp, self.reward, self.done = (torch.zeros(shape) for _ in range(3))
        self.value = torch.zeros(horizon + 1, n)
        if team.sender is not None:
            self.planner = torch.zeros(*shape, PLANNER_DIM)
            self.due = torch.zeros_like(self.value, dtype=torch.bool)
            self.symbol = torch.zeros(shape, dtype=torch.int64)
            self.symbol_logp, self.sender_value = torch.zeros(shape), torch.zeros_like(self.value)
        env.reset(self.draw_seeds(n))
        self.next_seeds = self.draw_seeds(n)

    def draw_seeds(self, count):
        return self.rng.integers(*TRAIN_SEEDS, count, dtype=np.uint32)

    def send(self, t, bootstrap=False):
        """At the rollout boundary only estimate value; no sender action is committed."""
        self.due[t] = torch.from_numpy(self.env.due)
        due = self.due[t]
        if due.any():
            planner = torch.from_numpy(self.env.planner)[due]
            logits, value = self.team.sender(planner)
            policy = Categorical(logits=logits)
            symbol = policy.sample()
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
            policy, self.value[t] = driver(self.obs[t])
            self.action[t] = policy.sample()
            self.logp[t] = policy.log_prob(self.action[t]).sum(-1)
            env.step(self.action[t].numpy(), self.next_seeds)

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
            policy, value = team.driver(roll.obs[:, envs])
            logp = policy.log_prob(roll.action[:, envs]).sum(-1)
            loss = policy_loss(logp, roll.logp[:, envs], advantage[:, envs])
            loss = loss + VALUE_COEF * mse_loss(value, target[:, envs])
            if team.sender is not None:
                chose = due[:, envs]
                logits, value = team.sender(roll.planner[:, envs][chose])
                policy = Categorical(logits=logits)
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


def train(args, channel, path):
    torch.manual_seed(args.seed)
    team = Team(channel)
    if args.from_driver:
        team.start_from_driver(torch.load(args.from_driver, weights_only=True))
        # Use the same new training seed stream across fine-tuning branches.
        seed = np.random.SeedSequence([args.seed, 1])
    else:
        seed = args.seed
    validation = Validation()
    stop_on_plateau = channel.mode == "local" and not args.from_driver
    optimizer = torch.optim.Adam(team.parameters(), lr=LEARNING_RATE, eps=1e-5)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with Batch(args.envs, channel) as env:
        roll = Rollout(env, team, args.horizon, seed)
        for number in range(1, args.updates + 1):
            started = time.perf_counter()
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
            if improved:
                checkpoint = {
                    "channel": channel._asdict(), "seed": args.seed, "updates": number,
                    "team": team.state_dict(), "validation": result,
                    "from_driver": str(args.from_driver) if args.from_driver else None,
                }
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
def evaluate(team, channel, episodes, *, seed_start=EVAL_SEED_START):
    """Play `episodes` held-out stages greedily, once each.

    Every stage gets its own env and is played to its end, so quick crashes are not over-counted.
    """
    seeds = np.arange(seed_start, seed_start + episodes, dtype=np.uint32)
    outcome = np.zeros(episodes, np.uint8)
    ticks = np.zeros(episodes, np.int64)
    driver = team.driver
    with Batch(episodes, channel) as env:
        env.reset(seeds)
        running = outcome == RUNNING
        while running.any():
            due = env.due.astype(bool)
            if due.any():
                logits, _ = team.sender(torch.from_numpy(env.planner[due]))
                env.symbols[due] = logits.argmax(-1).numpy()
            env.listen()
            hidden = driver.features(torch.from_numpy(env.driver))
            env.step(driver.controls(hidden).numpy(), seeds)
            ticks[running] += 1
            outcome[running] = env.status[running]
            running = outcome == RUNNING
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
    parser.add_argument("--mode", choices=MODES, help="default: local (driver only)")
    parser.add_argument("--bits", type=int, choices=(0, 1, 2, 4), help="default: 2; fixed by local/brake/full/delayed")
    parser.add_argument("--delay", type=int, choices=DELAYS, help="milliseconds, default: 400; unused by local/full")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--envs", type=positive, default=64)
    parser.add_argument("--horizon", type=positive, default=128, help="trained ticks per env per update")
    parser.add_argument("--updates", type=positive, default=1000, help="update cap; solo pretraining stops on plateau")
    parser.add_argument("--validate-every", type=positive, default=25, metavar="N", help="updates between validation checks")
    parser.add_argument("--checkpoint", type=Path, help="save best validation checkpoint here, or load it for --eval")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--eval", type=positive, metavar="N", help="score a checkpoint on N held-out test stages")
    operation.add_argument("--from-driver", type=Path, help="fine-tune a local checkpoint for a fixed update budget")
    args = parser.parse_args()
    # An explicit checkpoint supplies its own channel; flags may repeat it but not contradict it.
    saved = torch.load(args.checkpoint, weights_only=True) if args.eval and args.checkpoint else None
    base = Channel(**saved["channel"]) if saved else Channel("local", 2, 400)
    flags = (args.mode, args.bits, args.delay)
    try:
        channel = Channel.resolve(*(default if flag is None else flag for flag, default in zip(flags, base)))
    except ValueError as error:
        parser.error(str(error))
    suffix = "-tune" if args.from_driver else ""
    name = f"{channel.mode}-{channel.bits}b-{channel.delay}ms-s{args.seed}{suffix}.pt"
    path = args.checkpoint or ROOT / "checkpoints" / name

    if not args.eval:
        if channel.mode == "learned" and args.horizon < TICKS_PER_DECISION:
            parser.error(f"--horizon must be at least {TICKS_PER_DECISION}, so every env makes a sender decision")
        if args.from_driver and path.resolve() == args.from_driver.resolve():
            parser.error("use a separate output checkpoint to preserve the pretrained driver")
        train(args, channel, path)
        return
    saved = saved or torch.load(path, weights_only=True)
    if channel != Channel(**saved["channel"]):
        parser.error(f"{path} was trained with {saved['channel']}, not {channel._asdict()}")
    team = Team(channel)
    team.load_state_dict(saved["team"])
    result = {"checkpoint": str(path), **saved["channel"], "seed": saved["seed"], "updates": saved["updates"]}
    print(json.dumps(result | evaluate(team, channel, args.eval), indent=2))


if __name__ == "__main__":
    main()
