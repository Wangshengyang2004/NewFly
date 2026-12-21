# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Lock down the deterministic Q-critic recipe independently of state-value SHAC."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import warp as wp

from experiments.quadrotor import EnvironmentQuadrotor, PolicyQuadrotor, cli
from experiments.quadrotor.shac_q import QSHAC, reference_returns


class TestQSHAC(unittest.TestCase):
    def test_timeout_bootstrap_observation(self):
        """Bootstrap time limits from the last state while retaining legacy replay."""
        import torch

        wp.init()
        torch.set_num_threads(1)
        actor = PolicyQuadrotor.create(features=(8,), hidden=(8,), distribution="tanh_normal")
        env = EnvironmentQuadrotor(2, profile="hover", max_episode_steps=1, auto_reset=True, device="cpu")
        state = torch.zeros(2, 13)
        state[:, 3] = 1
        state[:, :3] = torch.tensor([[1, 0, 2], [-1, 0, 2]])
        env.reset(state=state)
        saved = env.state_dict()
        observation, _, terminal, timeout, info = env.step(actor(env.get_observation()))
        self.assertTrue(bool(timeout.all()))
        self.assertFalse(bool(terminal.any()))
        expected = {"reset": observation, "terminal": info["terminal_observation"]}
        self.assertFalse(torch.equal(expected["reset"]["state"], expected["terminal"]["state"]))
        for mode in ("reset", "terminal"):
            env.load_state_dict(saved)
            learner = QSHAC(
                actor,
                env.get_observation(),
                {
                    "critic_hidden": (8,),
                    "critic_learning_rate": 0.001,
                    "critic_discount": 0.99,
                    "trace_lambda": 0.95,
                    "timeout_bootstrap": mode,
                },
            )
            observed = []
            hook = learner.target.register_forward_pre_hook(
                lambda module, inputs, observed=observed: observed.append(inputs[0]["state"].detach().clone())
            )
            learner.rollout(
                actor,
                env,
                env.get_observation(),
                horizon=1,
                discount=0.998,
                stochastic=False,
                checkpoint_actor=False,
                sum_rewards=True,
            )
            hook.remove()
            torch.testing.assert_close(observed[0], expected[mode]["state"], rtol=0, atol=0)

    def test_critic_trains_actor_features(self):
        """Fit shared actor features while keeping its action head outside the critic optimizer."""
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(137)
        actor = PolicyQuadrotor.create(features=(8,), hidden=(8,), distribution="tanh_normal")
        obs = {"state": torch.randn(8, 13)}
        learner = QSHAC(
            actor,
            obs,
            {
                "critic_hidden": (8,),
                "critic_learning_rate": 0.001,
                "critic_iterations": 2,
                "critic_microbatch_size": 8,
                "target_tau": 0.005,
            },
        )
        features = actor.state_extractor[0].weight.detach().clone()
        head = actor._mean_layer.weight.detach().clone()
        action = actor(obs).detach().clone()
        learner.buffer = (obs, action, torch.ones(8), torch.ones(8, dtype=torch.bool))
        learner.bootstrap_mean = 0.0
        learner.reward_loss = 0.0
        learner.update()
        self.assertFalse(torch.equal(actor.state_extractor[0].weight, features))
        torch.testing.assert_close(actor._mean_layer.weight, head, rtol=0, atol=0)
        self.assertFalse(torch.equal(actor(obs).detach(), action))
        self.assertIs(learner.critic.state, actor.state_extractor)
        self.assertIsNot(learner.target.state, actor.state_extractor)

    def test_reference_returns(self):
        """Match reference golden values at a true terminal and a time limit."""
        import torch

        rewards = torch.tensor([[1.0, -2.0], [3.0, 4.0], [5.0, -6.0]])
        values = torch.tensor([[2.0, 3.0], [7.0, 11.0], [13.0, 17.0]])
        done = torch.tensor([[False, False], [True, True], [False, False]])
        terminal = torch.tensor([[False, False], [True, False], [False, False]])
        actual = reference_returns(rewards, values, done, terminal)
        torch.testing.assert_close(actual, torch.tensor([[3.9204998, 12.152545], [3.0, 14.89], [17.87, 10.83]]))

    def test_stopped_bootstrap(self):
        """Changing target Q changes actor loss but never actor gradients."""
        import torch

        wp.init()
        torch.set_num_threads(1)
        torch.manual_seed(42)
        actor = PolicyQuadrotor.create(features=(8,), hidden=(8,), distribution="tanh_normal")
        env = EnvironmentQuadrotor(2, profile="hover", device="cpu")
        saved = env.state_dict()
        learner = QSHAC(
            actor,
            env.get_observation(),
            {
                "critic_hidden": (8,),
                "critic_learning_rate": 0.001,
                "critic_iterations": 2,
                "critic_microbatch_size": 3,
                "target_tau": 0.005,
                "critic_discount": 0.99,
                "trace_lambda": 0.95,
            },
        )

        def objective():
            env.load_state_dict(saved)
            return learner.rollout(
                actor,
                env,
                env.get_observation(),
                horizon=4,
                discount=0.997,
                stochastic=False,
                checkpoint_actor=False,
                sum_rewards=True,
            )

        target_action_differences = []
        hook = learner.target.register_forward_pre_hook(
            lambda module, inputs: target_action_differences.append(float((inputs[1] - actor(inputs[0])).abs().max()))
        )
        loss = objective()
        hook.remove()
        self.assertGreater(max(target_action_differences), 0)
        reward_loss = learner.reward_loss
        gradient = torch.autograd.grad(loss, actor._mean_layer.bias)[0]
        original = actor._mean_layer.bias.detach().clone()
        with torch.no_grad():
            for head in learner.target.heads:
                head[-1].weight.zero_()
                head[-1].bias.zero_()
        vals = []
        for delta in (0.001, -0.001):
            with torch.no_grad():
                actor._mean_layer.bias.copy_(original)
                actor._mean_layer.bias[0] += delta
            vals.append(float(objective().detach()))
        self.assertAlmostEqual(float(gradient[0]), (vals[0] - vals[1]) / 0.002, delta=0.001)
        with torch.no_grad():
            actor._mean_layer.bias.copy_(original)
            for head in learner.target.heads:
                head[-1].weight.fill_(0.3)
                head[-1].bias.add_(100)
        changed = objective()
        self.assertAlmostEqual(learner.reward_loss, reward_loss, delta=0.0001)
        changed_gradient = torch.autograd.grad(changed, actor._mean_layer.bias)[0]
        self.assertGreater(abs(float((changed - loss).detach())), 10)
        torch.testing.assert_close(changed_gradient, gradient, rtol=0, atol=0)
        self.assertTrue(all(p.grad is None for p in learner.target.parameters()))
        before = [p.detach().clone() for p in learner.target.parameters()]
        sources = [p.detach().clone() for p in learner.critic.parameters()]
        for group in learner.optimizer.param_groups:
            group["lr"] = 0
        metric = learner.update()
        self.assertEqual(metric["actor_reward_loss"], learner.reward_loss)
        self.assertGreaterEqual(metric["critic_loss"], 0)
        self.assertTrue(all(int(s["step"]) == 2 for s in learner.optimizer.state.values()))
        for actual, initial, source in zip(learner.target.parameters(), before, sources, strict=True):
            expected = initial.lerp(source, 0.005).lerp(source, 0.005)
            torch.testing.assert_close(actual, expected)

    def test_cli_resume(self):
        """Persist the Q formulation and resume both critics and optimizers."""
        import torch

        for optimizer in ("adam", "muon"):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                argv = [
                    "quadrotor",
                    "train",
                    "--optimizer",
                    optimizer,
                    "--algorithm",
                    "shac_q",
                    "--profile",
                    "hover",
                    "--sum-rewards",
                    "--num-envs",
                    "2",
                    "--horizon",
                    "4",
                    "--updates",
                    "2",
                    "--critic-hidden",
                    "8",
                    "--critic-iterations",
                    "2",
                    "--validation-envs",
                    "2",
                    "--validation-steps",
                    "8",
                    "--eval-interval",
                    "1",
                    "--checkpoint",
                    str(root / "policy.pt"),
                    "--output",
                    str(root),
                ]
                with patch("sys.argv", argv):
                    cli.main()
                argv[argv.index("--updates") + 1] = "3"
                with patch("sys.argv", [*argv, "--resume"]):
                    cli.main()
                saved = torch.load(root / "training-state.pt", weights_only=False)
                self.assertEqual(saved["update"], 3)
                self.assertEqual(saved["settings"]["algorithm"], "shac_q")
                self.assertEqual(saved["settings"]["shac"]["critic_discount"], 0.99)
