import unittest

import numpy as np
import torch

from reliability import set_pedal
from train import Batch, Channel, Exploration, GAMMA, LAMBDA, Rollout, Team, Validation, constrain_direct, gae, hairpin_seeds


class ActionDistribution(unittest.TestCase):
    def test_squashing_sends_bounded_actions_but_scores_the_original_draw(self):
        channel = Channel("local", 0, 0)
        with torch.random.fork_rng(devices=[]), torch.no_grad(), Batch(4, channel) as env:
            torch.manual_seed(6)
            team = Team(channel)
            team.driver.mean.bias[:] = torch.tensor([12., -0.7])
            roll = Rollout(env, team, 1, seed=7)
            roll.exploration = Exploration(squash=True)
            roll.collect()
            latent = roll.action[0]
            self.assertTrue((latent[:, 0] > 1).all())
            torch.testing.assert_close(torch.from_numpy(env.actions), latent.tanh())
            dist = team.driver.distribution(roll.obs[0], roll.exploration)
            self.assertTrue((dist.mean[:, 0] > 10).all())
            torch.testing.assert_close(roll.logp[0], dist.log_prob(latent).sum(-1))
            self.assertTrue(torch.isfinite(roll.logp).all())

    def test_annealing_changes_noise_not_the_greedy_driver(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            channel = Channel("local", 0, 0)
            team = Team(channel)
            obs = torch.randn(8, 11)
            default, _ = team.driver(obs)
            reduced, _ = team.driver(obs, Exploration(scale=0.1))
            torch.testing.assert_close(reduced.mean, default.mean)
            torch.testing.assert_close(reduced.stddev, default.stddev * 0.1)
            target = Team(channel)
            target.start_from_driver({"channel": channel._asdict(), "team": team.state_dict(),
                                      "exploration": {"scale": 0.1}})
            transferred, _ = target.driver(obs)
            torch.testing.assert_close(transferred.stddev, reduced.stddev)


class HairpinPractice(unittest.TestCase):
    def test_sprint_long_hairpins_and_straights_survive_checkpoint_and_autoreset(self):
        seeds = np.arange(256, dtype=np.uint32)
        channel = Channel("local", 0, 0)
        with torch.random.fork_rng(devices=[]):
            saved = {"team": Team(channel).state_dict(), "channel": channel._asdict()}
            classic = Team.from_checkpoint(saved)
            sprint = Team.from_checkpoint(dict(saved, road_profile="sprint"))
        with Batch(len(seeds), channel, road_profile=classic.road_profile) as env:
            env.reset(seeds)
            self.assertTrue(np.all((65 <= env.openings()) & (env.openings() <= 100)))
        with Batch(len(seeds), channel, road_profile=sprint.road_profile) as env:
            env.reset(seeds)
            lengths = env.openings()
            self.assertTrue((lengths == 600).any())
            self.assertTrue(((lengths > 175) & (lengths <= 320)).any())
            tight = hairpin_seeds(seeds, radius=24, approach=200, road_profile=sprint.road_profile)
            self.assertTrue(tight.size)
            self.assertFalse((lengths[tight] == 600).any())
            # A stall resets every car on the same tick, with different seeds.
            brake = np.zeros_like(env.actions)
            brake[:, 1] = -1
            replacements = seeds[::-1].copy()
            for _ in range(100):
                env.step(brake, replacements)
                if env.status.any():
                    break
            np.testing.assert_array_equal(env.openings(), lengths[::-1])

    def test_tight_turns_and_minimum_approach(self):
        # Measured 21 m and 20 m corners from the earlier development run.
        roads = np.array([2147483800, 2147483896], dtype=np.uint32)
        np.testing.assert_array_equal(hairpin_seeds(roads, radius=21, approach=0), roads)
        self.assertIn(roads[1], hairpin_seeds(roads, radius=20, approach=0))
        self.assertEqual(len(hairpin_seeds(roads, radius=21, approach=200)), 0)


class TimePenalty(unittest.TestCase):
    def test_cost_includes_crash_tick_and_survives_autoreset(self):
        seeds = np.array([42], dtype=np.uint32)
        action = np.array([[1, 1]], dtype=np.float32)
        local = Channel("local", 0, 0)
        with Batch(1, local, 0.01) as low, Batch(1, local, 0.03) as high:
            low.reset(seeds)
            high.reset(seeds)
            crashes = 0
            for _ in range(100):
                low.step(action, seeds)
                high.step(action, seeds)
                self.assertEqual(low.status[0], high.status[0])
                self.assertAlmostEqual(low.rewards[0] - high.rewards[0], 0.02, places=5)
                if low.status[0]:
                    crashes += 1
                    if crashes == 2:
                        break
            self.assertEqual(crashes, 2)


class TemporalCredit(unittest.TestCase):
    def test_rewards_cross_silent_ticks_but_not_resets(self):
        # A message at t=0 should receive the reward at t=8 (400 ms latency).
        # The two driver values between decisions are arbitrary and must cancel.
        reward = torch.zeros(12, 1)
        reward[8] = 1
        reward[11] = 100
        done = torch.zeros_like(reward)
        done[9] = 1
        value = torch.zeros(13, 1)
        value[1] = 5
        value[7] = -3
        due = torch.zeros_like(value, dtype=torch.bool)
        due[[0, 8, 10]] = True
        adv = gae(reward, done, value, due)
        self.assertAlmostEqual(adv[8].item(), 1)
        self.assertAlmostEqual(adv[0].item(), LAMBDA * GAMMA**8, places=5)


class DriverVisibility(unittest.TestCase):
    def test_different_bends_behind_identical_straights(self):
        seeds = np.arange(4, dtype=np.uint32)
        local, full = Channel("local", 0, 0), Channel("full", 0, 0)
        with Batch(len(seeds), local) as near, Batch(len(seeds), full) as far:
            for env in (near, far):
                env.reset(seeds)
                env.listen()
            sensors = torch.from_numpy(near.driver)
            preview = torch.from_numpy(far.driver)
            torch.testing.assert_close(sensors, sensors[0].expand_as(sensors))
            self.assertFalse(torch.equal(preview, preview[0].expand_as(preview)))

            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(3)
                a = Team(local).driver
                torch.manual_seed(3)
                b = Team(full).driver
            # With future geometry masked, neither actor nor critic should
            # distinguish these stages or know which input mode was selected.
            preview[:, 11:] = 0
            policy_a, value_a = a(sensors)
            policy_b, value_b = b(preview)
            torch.testing.assert_close(policy_a.mean, policy_b.mean)
            torch.testing.assert_close(value_a, value_b)


class DriverConstraints(unittest.TestCase):
    def test_fine_tuning_and_calibration_cannot_break_reflection_or_regrow_weights(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            obs = torch.randn(15, 11)
            mirror = torch.cat((obs[:, :7].flip(1), obs[:, 7:8], -obs[:, 8:]), dim=1)
            for symmetric, keep in ((True, 12), (True, 10), (True, 8), (False, 12)):
                head = Team(Channel("local", 0, 0)).driver.mean
                with torch.no_grad():
                    head.bias.copy_(torch.tensor([.3, .001]))
                original = head(obs).detach()
                flipped = head(mirror).detach()
                constrain_direct(head, symmetric=symmetric, keep=keep)
                if symmetric and keep == 12:
                    expected = (original + flipped * torch.tensor([-1., 1.])) / 2
                    torch.testing.assert_close(head(obs), expected)
                active = head.weight.detach() != 0
                independent = active.sum().item() + head.bias.count_nonzero().item()
                if symmetric:
                    independent -= active[:, 4:7].sum().item()
                self.assertEqual(independent, keep)
                optimizer = torch.optim.Adam(head.parameters(), lr=.01)
                for _ in range(3):
                    optimizer.zero_grad()
                    head(obs).square().mean().backward()
                    optimizer.step()
                set_pedal(head, head.weight[1], head.bias[1].item(), 2.5, -.05)
                self.assertTrue((head.weight[~active] == 0).all())
                if symmetric:
                    torch.testing.assert_close(head(mirror), head(obs) * torch.tensor([-1., 1.]))

    def test_residual_starts_matched_and_calibration_scales_both_paths_on_reload(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            local = Channel("local", 0, 0)
            obs = torch.randn(12, 11)
            torch.manual_seed(19)
            plain = Team(local, 3)
            initial_rng = torch.get_rng_state()
            torch.manual_seed(19)
            team = Team(local, 3, residual=True)
            self.assertTrue(torch.equal(initial_rng, torch.get_rng_state()))
            before, value = plain.driver(obs)
            actual, critic = team.driver(obs)
            torch.testing.assert_close(actual.mean, before.mean)
            torch.testing.assert_close(critic, value)
            head = team.driver.mean
            head.weight[1, 3 + 7] = -.5
            expected = plain.driver.mean(plain.driver.features(obs))
            expected[:, 1] = 1.75 * (expected[:, 1] - .5 * obs[:, 7] - .025)
            set_pedal(head, head.weight[1], head.bias[1].item(), 1.75, -.025)
            loaded = Team.from_checkpoint({"channel": local._asdict(), "residual": True, "team": team.state_dict()})
            torch.testing.assert_close(loaded.driver(obs)[0].mean, expected.tanh())


class DriverHandoff(unittest.TestCase):
    def test_direct_actor_preserves_bounded_controls_through_reload_and_radio_handoff(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            local = Channel("local", 0, 0)
            source = Team(local, 0)
            obs = torch.randn(8, 11)
            weight = torch.randn(2, 11)
            bias = torch.tensor([0.3, -0.2])
            source.driver.mean.weight.copy_(weight)
            source.driver.mean.bias.copy_(bias)
            saved = {"channel": local._asdict(), "team": source.state_dict()}
            restored = Team.from_checkpoint(saved)
            driving, value = restored.driver(obs)
            expected = (obs @ weight.T + bias).tanh()
            torch.testing.assert_close(driving.mean, expected)
            team = Team(Channel("learned", 1, 400), 0)
            team.start_from_driver(saved)
            for bit in ([1., 0.], [0., 1.]):
                augmented = torch.cat((obs, torch.tensor(bit).expand(8, -1)), -1)
                policy, estimate = team.driver(augmented)
                torch.testing.assert_close(policy.mean, expected)
                torch.testing.assert_close(estimate, value)

    def test_wide_and_team_checkpoints_reproduce_greedy_actions(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(19)
            for width, channel in [(16, Channel('local', 0, 0)), (8, Channel('learned', 1, 400))]:
                source = Team(channel, width)
                loaded = Team.from_checkpoint({'channel': channel._asdict(), 'team': source.state_dict()})
                obs = torch.randn(5, 11 if width == 16 else 13)
                before = source.driver.controls(source.driver.features(obs))
                after = loaded.driver.controls(loaded.driver.features(obs))
                torch.testing.assert_close(before, after)
                if source.sender is not None:
                    road = torch.randn(5, 59)
                    torch.testing.assert_close(source.sender.messages(road), loaded.sender.messages(road))

    def test_unseen_context_initially_preserves_policy_and_value(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(4)
            local = Channel("local", 0, 0)
            obs = torch.randn(4, 11)
            for width in (0, 8):
                source = Team(local, width)
                checkpoint = {"channel": local._asdict(), "team": source.state_dict()}
                policy, value = source.driver(obs)
                for channel in (local, Channel("full", 0, 0), Channel("learned", 1, 400), Channel("random", 1, 400)):
                    target = Team(channel, width)
                    target.start_from_driver(checkpoint)
                    with Batch(len(obs), channel) as env:
                        extended = torch.randn(*env.driver.shape)
                    extended[:, :11] = obs
                    new_policy, new_value = target.driver(extended)
                    torch.testing.assert_close(new_policy.mean, policy.mean)
                    torch.testing.assert_close(new_policy.stddev, policy.stddev)
                    torch.testing.assert_close(new_value, value)

    def test_waypoint_is_one_xy_pair_and_the_receiver_sees_only_a_delayed_sign(self):
        seeds = np.arange(12, dtype=np.uint32)
        for distance in (5, 20, 60, 140):
            channel = Channel.resolve("waypoint", 1, 400, distance)
            with Batch(len(seeds), channel) as env, Batch(len(seeds), Channel("full", 0, 0)) as full:
                env.reset(seeds)
                full.reset(seeds)
                full.listen()
                start = 11 + 2 * (distance // 5)
                np.testing.assert_allclose(env.preview(env.due), full.driver[:, start:start+2])
                for tick in range(29):
                    env.symbols[:] = int(tick >= 20)
                    env.listen()
                    self.assertEqual(env.driver.shape, (len(seeds), 12))
                    np.testing.assert_array_equal(env.driver[:, -1], 0 if tick < 8 else -1 if tick < 28 else 1)
                    env.step(env.actions, seeds)

    def test_waypoint_bernoulli_tracks_geometry_after_reload(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            for distance in (20, 60, 140):
                channel = Channel.resolve("waypoint", 1, 400, distance)
                team = Team(channel)
                team.sender.logits.weight.copy_(torch.tensor([[1., -2.]]))
                team.sender.logits.bias.fill_(1.)
                saved = {"team": team.state_dict(), "channel": channel._asdict()}
                sender = Team.from_checkpoint(saved).sender
                xy = torch.tensor([[0., 1.], [.5, .5]]) * (distance / 140)
                policy, _ = sender(xy)
                torch.testing.assert_close(policy.probs, torch.tensor([-1., .5]).sigmoid())
                torch.testing.assert_close(sender.greedy(xy), torch.tensor([False, True]))

    def test_temperature_changes_packet_likelihood_but_not_greedy_decisions(self):
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            channel = Channel.resolve("waypoint", 1, 400, 140, True)
            team = Team(channel)
            team.sender.logits.weight.copy_(torch.tensor([[.01, 0., 0.]]))
            team.sender.logits.bias.zero_()
            saved = {"channel": channel._asdict(), "team": team.state_dict(), "sender_temperature": .01}
            sharp = Team.from_checkpoint(saved).sender
            preview = torch.tensor([[-1., 0., .5], [1., 0., .5]])
            policy, _ = sharp(preview)
            torch.testing.assert_close(policy.probs, torch.tensor([-1., 1.]).sigmoid())
            torch.testing.assert_close(team.sender(preview)[0].probs, torch.tensor([-.01, .01]).sigmoid())
            torch.testing.assert_close(sharp.greedy(preview), team.sender.greedy(preview))

    def test_speed_comes_from_the_same_snapshot_as_each_waypoint(self):
        seeds = np.arange(5, dtype=np.uint32)
        mask = np.array([False, True, False, False, True])
        action = np.zeros((len(seeds), 2), np.float32)
        action[:, 1] = np.linspace(-1, 1, len(seeds))
        for near in (0, 60):
            channel = Channel.resolve("waypoint", 1, 400, 140, True, near)
            with Batch(len(seeds), channel) as env, Batch(len(seeds), Channel("full", 0, 0)) as full:
                env.reset(seeds)
                full.reset(seeds)
                for _ in range(20):
                    env.step(action, seeds)
                    full.step(action, seeds)
                full.listen()
                raw = full.driver[mask, 11:]
                # FULL exposes speed once, as the eighth local sensor.
                expected = np.column_stack((raw[:, 56:58], full.driver[mask, 7]))
                if near:
                    expected = np.column_stack((raw[:, 24:26] * (140 / 60), expected))
                snapshot = env.preview(mask)
                with torch.random.fork_rng(devices=[]), torch.no_grad():
                    team = Team(channel)
                    team.sender.logits.weight.copy_(torch.arange(1, expected.shape[1] + 1))
                    team.sender.logits.bias.fill_(-1.)
                    loaded = Team.from_checkpoint({"channel": channel._asdict(), "team": team.state_dict()})
                    logits = loaded.sender.messages(torch.from_numpy(snapshot)).numpy().ravel()
                    np.testing.assert_allclose(logits, expected @ np.arange(1, expected.shape[1] + 1) - 1, atol=1e-6)
                env.step(action, seeds)
                # A later tick may change the speed but not the already captured packet.
                np.testing.assert_array_equal(env.preview(mask), snapshot)

    def test_waypoint_cannot_be_an_off_grid_or_nonexistent_sample(self):
        for distance in (-5, 0, 21, 145):
            with self.assertRaises(ValueError):
                Channel.resolve("waypoint", 1, 400, distance)
        for near in (-5, 61, 140, 145):
            with self.assertRaises(ValueError):
                Channel.resolve("waypoint", 1, 400, 140, True, near)
        with self.assertRaises(ValueError):
            Channel.resolve("local", 0, 0, sender_speed=True)

    def test_matched_handoff_replays_first_rollout_with_identical_exploration(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2)
            local = Channel("local", 0, 0)
            source = Team(local)
            checkpoint = {"channel": local._asdict(), "team": source.state_dict()}
            reference = None
            for channel in (local, Channel("random", 1, 400), Channel("learned", 1, 400),
                            Channel("random-signed", 1, 400), Channel("brake-signed", 1, 400),
                            Channel("waypoint", 1, 400, 60)):
                team = Team(channel)
                team.start_from_driver(checkpoint)
                torch.manual_seed(8)
                with Batch(8, channel) as env:
                    roll = Rollout(env, team, 128, seed=8, sender_rng=torch.Generator().manual_seed(9))
                    roll.collect()
                    if reference is None:
                        reference = roll
                    else:
                        torch.testing.assert_close(roll.action, reference.action, atol=0, rtol=0)
                        torch.testing.assert_close(roll.reward, reference.reward, atol=0, rtol=0)
                        torch.testing.assert_close(roll.value, reference.value, atol=0, rtol=0)

    def test_scripted_bit_is_permuted_before_latency_and_held_for_one_second(self):
        # Identical approaches, but one driver accelerates while the other coasts.
        # Full throttle alone can yield unanimous warnings at each clock edge.
        seeds = np.arange(64, dtype=np.uint32).repeat(2)
        active = np.ones(len(seeds), dtype=bool)
        active[0] = False
        rng = np.random.default_rng(37)
        action = np.zeros((len(seeds), 2), np.float32)
        action[::2, 1] = 1
        with Batch(len(seeds), Channel("brake-signed", 1, 0)) as live, \
             Batch(len(seeds), Channel("brake-signed", 1, 400)) as delayed:
            live.reset(seeds)
            delayed.reset(seeds)
            packets = []
            mixed = False
            for tick in range(49):
                live.listen()
                delayed.listen(shuffle=rng, running=active)
                np.testing.assert_array_equal(live.driver[:, :11], delayed.driver[:, :11])
                if tick % 20 == 0:
                    original = live.driver[:, -1]
                    sent = 2 * delayed.symbols - 1
                    np.testing.assert_array_equal(np.sort(sent[active]), np.sort(original[active]))
                    self.assertEqual(sent[0], original[0])
                    if tick == 40:
                        self.assertTrue(np.any(original[::2] > original[1::2]))
                    mixed |= bool(np.any(sent != original))
                    packets.append(sent)
                expected = 0 if tick < 8 else packets[(tick - 8) // 20]
                np.testing.assert_array_equal(delayed.driver[:, -1], expected)
                live.step(action, seeds)
                delayed.step(action, seeds)
            self.assertTrue(mixed)

    def test_coin_matches_delivery_and_replays_across_batch_orders(self):
        def packets(seeds):
            with Batch(len(seeds), Channel("random", 1, 400)) as env:
                env.reset(seeds)
                trace = []
                for t in range(48):
                    env.listen()
                    trace.append(env.driver[:, 11:].copy())
                    env.step(env.actions, seeds)
                return np.array(trace)

        seeds = np.arange(32, dtype=np.uint32)
        history = packets(seeds)
        np.testing.assert_array_equal(history[:8], 0)
        np.testing.assert_array_equal(history[8:].sum(-1), 1)
        for start in (8, 28):
            np.testing.assert_array_equal(history[start:start+20], np.broadcast_to(history[start], (20, 32, 2)))
        self.assertTrue((history[8] != history[28]).any())
        np.testing.assert_array_equal(history, packets(seeds[::-1].copy())[:, ::-1])

    def test_bootstrap_does_not_skip_a_message_at_the_rollout_boundary(self):
        with torch.random.fork_rng(devices=[]):
            channel = Channel("learned", 1, 400)
            torch.manual_seed(7)
            with Batch(2, channel) as env:
                team = Team(channel)
                # Keep both cars on the starting straight through both packets:
                # crashing resets the radio clock independently for that car.
                torch.nn.init.zeros_(team.driver.mean.weight)
                roll = Rollout(env, team, 20, seed=0)
                roll.exploration = Exploration(scale=0.01)
                roll.collect()
                self.assertFalse(roll.obs[:8, :, 11:].any())
                self.assertTrue((roll.obs[8:, :, 11:].sum(-1) == 1).all())
                first = roll.symbol[0].clone()
                roll.collect()
                self.assertTrue(roll.due[0].all())
                self.assertFalse(roll.due[1:20].any())
                self.assertEqual(roll.obs.shape[-1], 13)
                received = roll.obs[:, :, 11:].argmax(-1)
                torch.testing.assert_close(received[:8], first.expand(8, -1))
                torch.testing.assert_close(received[8:], roll.symbol[0].expand(12, -1))


class Plateau(unittest.TestCase):
    def test_failure_floor_is_not_convergence(self):
        validation = Validation()
        for _ in range(12):
            validation.record(60, 0)
        self.assertFalse(validation.plateau)

    def test_small_gains_accumulate_but_do_not_extend_training_forever(self):
        validation = Validation()
        for score in (40, 39.9, 39.8, 39.7, 39.6):
            self.assertTrue(validation.record(score, 0.8))
        for _ in range(3):
            validation.record(40.1, 0.8)
        self.assertFalse(validation.plateau)
        validation.record(40.1, 0.8)
        self.assertTrue(validation.plateau)
        self.assertEqual(validation.best, 39.6)


if __name__ == '__main__':
    unittest.main()
