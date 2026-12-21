# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ∇Mimic (arXiv:2610.41654) and ∇PO (arXiv:2611.39503)."""

import math
import unittest

import torch

from experiments.quadrotor.environment import EnvironmentQuadrotor
from experiments.quadrotor.nabla import NablaLearner, clip_rows_to_median, compute_action_targets
from experiments.quadrotor.policy import PolicyQuadrotor


def _make_settings(**overrides):
    base = {
        "critic_hidden": (32, 32),
        "critic_learning_rate": 1e-3,
        "critic_iterations": 2,
        "critic_batches": 2,
        "critic_buffer_device": "device",
        "trace_lambda": 0.95,
        "target_tau": 0.5,
        "cot_clip": 3.0,
        "target_clip": 3.0,
        "target_steps": 4,
        "target_windows": 2,
        "target_batch": 16,
        "step_rms": 0.1,
        "step_floor": 0.3,
        "target_decay_steps": 100,
        "act_noise": 0.05,
        "ema_decay": 0.99,
        "action_bound": 1.0,
        "critic_activation": "silu",
        "critic_layer_norm": True,
        "critic_grad_clip": 1.0,
    }
    base.update(overrides)
    return base


class TestNabla(unittest.TestCase):
    def test_clip_rows_to_median(self):
        x = torch.randn(6, 4, requires_grad=True)
        y = clip_rows_to_median(x, kappa=2.0)
        self.assertTrue(torch.equal(x, y))

        # Five unit-norm rows and one huge outlier row (norm = 1000).
        grad = torch.zeros_like(x)
        grad[:5, 0] = 1.0
        grad[5, 0] = 1000.0
        y.backward(grad)
        norms = torch.linalg.vector_norm(x.grad, dim=-1)
        # Median over live rows is 1.0, so outlier must clip to 2.0.
        self.assertTrue(torch.allclose(norms[:5], torch.ones(5), atol=1e-6))
        self.assertAlmostEqual(float(norms[5]), 2.0, places=5)

    def test_clip_rows_to_median_preserves_zero_and_zeros_nonfinite(self):
        x = torch.zeros(4, 3, requires_grad=True)
        y = clip_rows_to_median(x, kappa=3.0)
        grad = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0], [1.0, 0.0, 0.0]])
        y.backward(grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(float(x.grad[1].abs().sum()), 0.0)
        self.assertEqual(float(x.grad[2].abs().sum()), 0.0)

    def test_compute_action_targets_scaling_and_bound(self):
        a_pi = torch.tensor([[[0.9, -0.5], [1.5, 0.0]]])
        # Gradient of -J; ascent direction is -grad_a = [[1, 0], [0, 1]] (before clip).
        grad_a = torch.tensor([[[-10.0, 0.0], [0.0, -10.0]]])
        active = torch.tensor([[True, True]])
        targets, weights, stats = compute_action_targets(
            a_pi, grad_a, active, clip_kappa=3.0, step_rms=0.1, action_bound=1.0
        )
        # Positive ascent on clipped [0.9, -0.5] and [1.0, 0.0] clamped to [-1, 1].
        self.assertTrue(torch.all(targets.abs() <= 1.0))
        self.assertGreater(float(targets[0, 0, 0]), 0.9)
        self.assertGreater(float(targets[0, 1, 1]), 0.0)
        self.assertEqual(float(weights.sum()), 2.0)
        self.assertTrue(math.isfinite(stats["nabla_eta"]))
        self.assertEqual(stats["nabla_nonfinite_rows"], 0)

    def test_nabla_mimic_and_po_end_to_end_and_resume(self):
        torch.manual_seed(42)
        env = EnvironmentQuadrotor(profile="hover", num_envs=4, device="cpu")
        obs = env.reset()
        actor = PolicyQuadrotor.create(hidden=(32, 32), device="cpu")

        for variant, cot_clip, act_noise in (("nabla_mimic", 3.0, 0.1), ("nabla_po", 0.0, 0.2)):
            with self.subTest(variant=variant):
                settings = _make_settings(cot_clip=cot_clip, act_noise=act_noise)
                learner = NablaLearner(actor, obs, settings, variant=variant)
                actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)

                obs_cur = env.reset()
                loss = learner.rollout(
                    actor,
                    env,
                    obs_cur,
                    horizon=4,
                    discount=0.99,
                    stochastic=False,
                    checkpoint_actor=False,
                    sum_rewards=True,
                )
                self.assertTrue(torch.isfinite(loss))
                stats = learner.step_actor_targets(actor, actor_opt, loss)
                env.detach()
                critic_stats = learner.update()

                self.assertIn("nabla_reg_loss", stats)
                self.assertTrue(math.isfinite(stats["nabla_reg_loss"]))
                self.assertTrue(math.isfinite(critic_stats["critic_loss"]))
                self.assertEqual(learner.ema_steps, 1)
                self.assertEqual(learner.iteration, 1)

                # Verify exact checkpoint/resume round-trip.
                saved = learner.state_dict()
                restored = NablaLearner(actor, obs, settings, variant=variant)
                restored.load_state_dict(saved)
                self.assertEqual(restored.iteration, learner.iteration)
                self.assertEqual(restored.ema_steps, learner.ema_steps)
                self.assertEqual(len(restored.target_buffer.slots), len(learner.target_buffer.slots))
                for k, v in learner.ema_actor.state_dict().items():
                    self.assertTrue(torch.equal(v, restored.ema_actor.state_dict()[k]))


if __name__ == "__main__":
    unittest.main()
