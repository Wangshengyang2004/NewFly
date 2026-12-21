# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify amended and entropy-regularized actor gradients and recovery."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import warp as wp

from experiments.quadrotor import EnvironmentQuadrotor, PolicyQuadrotor, cli
from experiments.quadrotor.abpt import ABPT, VisitedStates
from experiments.quadrotor.sapo import SAPO
from experiments.quadrotor.shac_q import QSHAC


def settings(**overrides):
    """Use small real critics with explicit algorithm settings."""
    return {
        "critic_hidden": (8,),
        "critic_learning_rate": 0.001,
        "critic_iterations": 2,
        "critic_batches": 1,
        "critic_microbatch_size": 3,
        "target_tau": 0.005,
        "critic_discount": 0.99,
        "trace_lambda": 0.95,
        "zero_weight": 0.5,
        "state_capacity": 4,
        "state_seed": 19,
        "initial_temperature": 0.01,
        "temperature_learning_rate": 0.001,
        **overrides,
    }


class TestAnalyticAlgorithms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        wp.init()
        torch.set_num_threads(1)

    def test_attached_q_ablation(self):
        """Changing only bootstrap attachment preserves values and changes gradients."""
        import torch

        torch.manual_seed(42)
        actor = PolicyQuadrotor.create(features=(8,), hidden=(8,), distribution="tanh_normal")
        env = EnvironmentQuadrotor(2, profile="hover", device="cpu")
        initial = env.state_dict()
        rng = torch.get_rng_state()
        learner = QSHAC(actor, env.get_observation(), settings())
        rng = torch.get_rng_state()

        def objective(attached):
            env.load_state_dict(initial)
            torch.set_rng_state(rng)
            learner.settings["attached_bootstrap"] = attached
            return learner.rollout(
                actor,
                env,
                env.get_observation(),
                horizon=4,
                discount=0.99,
                stochastic=False,
                checkpoint_actor=False,
                sum_rewards=True,
            )

        stopped = objective(False)
        grad_stopped = torch.autograd.grad(stopped, actor._mean_layer.bias)[0]
        attached = objective(True)
        grad_attached = torch.autograd.grad(attached, actor._mean_layer.bias)[0]
        torch.testing.assert_close(stopped, attached, rtol=0, atol=0)
        self.assertGreater(float((grad_stopped - grad_attached).abs().max()), 1e-5)
        self.assertTrue(all(parameter.grad is None for parameter in learner.target.parameters()))

    def test_abpt_objective_gradient(self):
        """Both amended terms have the correct numerical actor derivative."""
        import torch

        torch.manual_seed(71)
        actor = PolicyQuadrotor.create(features=(8,), hidden=(8,), distribution="tanh_normal")
        env = EnvironmentQuadrotor(2, profile="hover", max_episode_steps=2, auto_reset=True, device="cpu")
        initial = env.state_dict()
        learner = ABPT(actor, env.get_observation(), settings(state_capacity=0))
        original = actor._mean_layer.bias.detach().clone()

        def objective():
            env.load_state_dict(initial)
            return learner.rollout(
                actor,
                env,
                env.get_observation(),
                horizon=4,
                discount=0.99,
                stochastic=False,
                checkpoint_actor=True,
                sum_rewards=True,
            )

        gradients, losses = [], []
        for mixture in (0.0, 1.0, 0.5):
            learner.settings["zero_weight"] = mixture
            loss = objective()
            losses.append(loss.detach())
            gradient = torch.autograd.grad(loss, actor._mean_layer.bias)[0]
            gradients.append(gradient)
            values = []
            for delta in (0.001, -0.001):
                with torch.no_grad():
                    actor._mean_layer.bias.copy_(original)
                    actor._mean_layer.bias[0] += delta
                values.append(float(objective().detach()))
            with torch.no_grad():
                actor._mean_layer.bias.copy_(original)
            self.assertAlmostEqual(float(gradient[0]), (values[0] - values[1]) / 0.002, delta=0.001)
        torch.testing.assert_close(losses[2], (losses[0] + losses[1]) / 2)
        torch.testing.assert_close(gradients[2], (gradients[0] + gradients[1]) / 2)
        self.assertGreater(float(gradients[1].norm()), 1e-5)
        self.assertTrue(all(parameter.grad is None for parameter in learner.critic.parameters()))

    def test_visited_state_recovery(self):
        """Restore complete scene-local history and resume sampling without rewinding resets."""
        import torch
        from torch.utils._pytree import tree_flatten

        scene = Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/forest_reference.usda"
        env = EnvironmentQuadrotor(2, profile="navigation", task_version="field-v1", scene=str(scene), device="cpu")
        states = []
        for _ in range(3):
            env.step(torch.zeros(2, 4))
            states.append(VisitedStates.capture(env))
        buffer = VisitedStates(2, seed=7)
        buffer.extend(states)
        self.assertEqual(buffer.count, 2)
        saved = buffer.state_dict()
        resumed = VisitedStates(2, seed=0)
        resumed.load_state_dict(saved)
        rng = env.generator.get_state().clone()
        buffer.initialize(env)
        selected = VisitedStates.capture(env)
        torch.testing.assert_close(env.generator.get_state(), rng, rtol=0, atol=0)
        resumed.initialize(env)
        restored = VisitedStates.capture(env)
        for a, b in zip(tree_flatten(selected)[0], tree_flatten(restored)[0], strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        # Each world must receive every field from one and the same stored instant.
        actual, _ = tree_flatten(selected)
        candidates = [tree_flatten(state)[0] for state in states[-2:]]
        for world in range(2):
            self.assertTrue(
                any(
                    all(torch.equal(a[world], b[world]) for a, b in zip(actual, source, strict=True))
                    for source in candidates
                )
            )

    def test_squashed_log_probability(self):
        """Match Torch's transformed density, including the tanh Jacobian."""
        import torch

        actor = PolicyQuadrotor.create(features=(), hidden=(), distribution="tanh_normal")
        with torch.no_grad():
            actor._mean_layer.weight.zero_()
            actor._mean_layer.bias.fill_(0.2)
            actor._std_layer.weight.zero_()
            actor._std_layer.bias.zero_()
        obs = {"state": torch.zeros(3, 13)}
        action, log_prob = actor(obs, deterministic=False, return_log_prob=True)
        std = 0.1 + 0.2 * torch.sigmoid(torch.tensor(2.0))
        density = torch.distributions.TransformedDistribution(
            torch.distributions.Normal(torch.full_like(action, 0.2), std),
            [torch.distributions.TanhTransform(cache_size=1)],
        )
        torch.testing.assert_close(log_prob, density.log_prob(action).sum(-1))
        (-log_prob.mean()).backward()
        self.assertGreater(float(actor._std_layer.bias.grad.norm()), 0)

    def test_sapo_temperature_direction(self):
        """High entropy lowers temperature; critic fitting leaves actor features alone."""
        import torch

        actor = PolicyQuadrotor.create(features=(8,), hidden=(8,), distribution="tanh_normal")
        observation = {"state": torch.randn(4, 13)}
        learner = SAPO(actor, observation, settings())
        before = {key: value.detach().clone() for key, value in actor.state_dict().items()}
        alpha = float(learner.log_alpha.detach().exp())
        learner.buffer = (observation, torch.ones(4), torch.ones(4, dtype=torch.bool))
        learner.entropy = torch.tensor(0.0)
        learner.bootstrap_mean = 0.0
        metric = learner.update()
        self.assertLess(metric["entropy_temperature"], alpha)
        for key, value in actor.state_dict().items():
            torch.testing.assert_close(value, before[key], rtol=0, atol=0)

    def test_sapo_actor_gradient(self):
        """Check the combined entropy/physics/value gradient with fixed sampling noise."""
        import torch

        torch.manual_seed(79)
        actor = PolicyQuadrotor.create(features=(8,), hidden=(8,), distribution="tanh_normal")
        env = EnvironmentQuadrotor(2, profile="hover", max_episode_steps=2, auto_reset=True, device="cpu")
        learner = SAPO(actor, env.get_observation(), settings())
        with torch.no_grad():
            for head in learner.critic.heads:
                head.value[-1].weight.fill_(0.2)
        initial, rng = env.state_dict(), torch.get_rng_state()
        original = actor._mean_layer.bias.detach().clone()

        def objective():
            env.load_state_dict(initial)
            torch.set_rng_state(rng)
            return learner.rollout(
                actor,
                env,
                env.get_observation(),
                horizon=4,
                discount=0.99,
                stochastic=True,
                checkpoint_actor=True,
                sum_rewards=True,
            )

        loss = objective()
        loss.backward()
        gradient = actor._mean_layer.bias.grad.detach().clone()
        self.assertGreater(float(actor._std_layer.bias.grad.norm()), 0)
        self.assertTrue(all(value.grad is None for value in learner.critic.parameters()))
        values = []
        for delta in (0.001, -0.001):
            with torch.no_grad():
                actor._mean_layer.bias.copy_(original)
                actor._mean_layer.bias[0] += delta
            values.append(float(objective().detach()))
        self.assertAlmostEqual(float(gradient[0]), (values[0] - values[1]) / 0.002, delta=0.001)

    def test_cli_recovery(self):
        """Exercise native dynamics, actor updates, critic fitting and full resumption."""
        import torch

        for algorithm in ("abpt", "sapo", "shac_q_grad"):
            with self.subTest(algorithm=algorithm), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                argv = [
                    "quadrotor",
                    "train",
                    "--algorithm",
                    algorithm,
                    "--profile",
                    "hover",
                    "--device",
                    "cpu",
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
                    "--critic-batches",
                    "1",
                    "--validation-envs",
                    "2",
                    "--validation-steps",
                    "8",
                    "--eval-interval",
                    "1",
                    "--checkpoint-actor",
                    "--checkpoint",
                    str(root / "policy.pt"),
                    "--output",
                    str(root),
                ]
                if algorithm != "shac_q_grad":
                    argv.append("--stochastic")
                with patch("sys.argv", argv):
                    cli.main()
                initial = torch.load(root / "training-state.pt", weights_only=True)
                argv[argv.index("--updates") + 1] = "3"
                with patch("sys.argv", [*argv, "--resume"]):
                    cli.main()
                saved = torch.load(root / "training-state.pt", weights_only=True)
                self.assertEqual(saved["update"], 3)
                self.assertEqual(saved["settings"]["algorithm"], algorithm)
                if algorithm == "abpt":
                    self.assertEqual(saved["shac"]["visited"]["count"], 12)
                if algorithm == "sapo":
                    self.assertFalse(torch.equal(initial["shac"]["log_alpha"], saved["shac"]["log_alpha"]))


if __name__ == "__main__":
    unittest.main()
