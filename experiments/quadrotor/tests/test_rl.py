# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PPO and GRPO zero-order learners in NewFly."""

import math
import unittest

import torch

from experiments.quadrotor.environment import EnvironmentQuadrotor
from experiments.quadrotor.policy import PolicyQuadrotor
from experiments.quadrotor.rl import GRPO, PPO, compute_gae, compute_group_advantages


def _make_settings(**overrides):
    base = {
        "critic_hidden": (32, 32),
        "critic_learning_rate": 1e-3,
        "critic_buffer_device": "device",
        "trace_lambda": 0.95,
        "clip_eps": 0.2,
        "entropy_coef": 0.01,
        "ppo_epochs": 2,
        "ppo_minibatches": 2,
        "actor_grad_clip": 0.5,
        "critic_grad_clip": 0.5,
        "group_size": 2,
        "kl_coef": 0.01,
    }
    base.update(overrides)
    return base


class TestRL(unittest.TestCase):
    def test_compute_gae_respects_done_boundaries(self):
        rewards = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        values = torch.tensor([[0.5, 0.5], [1.0, 1.0]])
        next_values = torch.tensor([[1.0, 1.0], [0.0, 0.0]])
        dones = torch.tensor([[True, False], [False, False]])
        adv, ret = compute_gae(rewards, values, next_values, dones, discount=0.9, gae_lambda=0.95)
        # Env 0 resets at t=0 so future advantage does not leak back.
        self.assertAlmostEqual(float(adv[0, 0]), 1.0 + 0.9 * 1.0 - 0.5, places=5)
        # Env 1 carries GAE backward across t=0.
        expected_t1 = 4.0 - 1.0
        expected_t0 = (2.0 + 0.9 * 1.0 - 0.5) + 0.9 * 0.95 * expected_t1
        self.assertAlmostEqual(float(adv[0, 1]), expected_t0, places=5)
        self.assertTrue(torch.allclose(ret, adv + values, atol=1e-6))

    def test_compute_group_advantages_zero_mean_unit_std(self):
        returns = torch.tensor([[1.0, 3.0, 10.0, 20.0]])
        adv = compute_group_advantages(returns, group_size=2)
        self.assertAlmostEqual(float(adv[0, :2].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(adv[0, 2:].mean()), 0.0, places=5)
        self.assertTrue(torch.allclose(adv[0, :2], torch.tensor([-1.0, 1.0]), atol=1e-4))
        self.assertTrue(torch.allclose(adv[0, 2:], torch.tensor([-1.0, 1.0]), atol=1e-4))

    def test_ppo_and_grpo_end_to_end_and_resume(self):
        torch.manual_seed(7)
        env = EnvironmentQuadrotor(profile="hover", num_envs=4, device="cpu")
        obs = env.reset()
        actor = PolicyQuadrotor.create(hidden=(32, 32), device="cpu")

        for cls, name in ((PPO, "ppo"), (GRPO, "grpo")):
            with self.subTest(algorithm=name):
                settings = _make_settings()
                learner = cls(actor, obs, settings)
                actor_opt = torch.optim.Adam(actor.parameters(), lr=1e-3)

                obs_cur = env.reset()
                ret = learner.rollout(actor, env, obs_cur, horizon=4, discount=0.99)
                self.assertTrue(math.isfinite(ret))
                stats = learner.step_update(actor, actor_opt)
                env.detach()

                self.assertTrue(math.isfinite(stats["loss"]))
                self.assertTrue(math.isfinite(stats["gradient_norm"]))

                saved = learner.state_dict()
                restored = cls(actor, obs, settings)
                restored.load_state_dict(saved)


if __name__ == "__main__":
    unittest.main()
