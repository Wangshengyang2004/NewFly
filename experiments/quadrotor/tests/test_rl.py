# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for PPO and GRPO zero-order learners in NewFly."""

import math
import unittest

import torch

from experiments.quadrotor.environment import EnvironmentQuadrotor
from experiments.quadrotor.policy import PolicyQuadrotor
from experiments.quadrotor.rl import (
    GRPO,
    PPO,
    _analytic_gaussian_kl,
    _replicate_group_states,
    _tanh_correction,
    compute_gae,
    compute_group_advantages,
    evaluate_log_prob_and_entropy,
)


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
        "grpo_ref_refresh": 0,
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
        self.assertAlmostEqual(float(adv[0, 0]), 1.0 + 0.9 * 1.0 - 0.5, places=5)
        expected_t1 = 4.0 - 1.0
        expected_t0 = (2.0 + 0.9 * 1.0 - 0.5) + 0.9 * 0.95 * expected_t1
        self.assertAlmostEqual(float(adv[0, 1]), expected_t0, places=5)
        self.assertTrue(torch.allclose(ret, adv + values, atol=1e-6))

    def test_compute_group_advantages_excludes_inactive(self):
        # H2: Inactive zeros must not bias active advantages!
        returns = torch.tensor([1.0, 2.0, 0.0, 0.0])
        valid = torch.tensor([True, True, False, False])
        adv = compute_group_advantages(returns, group_size=4, valid=valid)
        self.assertAlmostEqual(float(adv[0]), -1.0, places=4)
        self.assertAlmostEqual(float(adv[1]), 1.0, places=4)
        self.assertEqual(float(adv[2]), 0.0)
        self.assertEqual(float(adv[3]), 0.0)

    def test_tanh_log_prob_matches_independent_float64_and_actor(self):
        # H6: Compare against independent float64 log(1 - tanh^2) (no circular call to _tanh_correction).
        actor = PolicyQuadrotor.create(hidden=(16,), distribution="tanh_normal", device="cpu")
        obs = {"state": torch.zeros(1, 13)}
        raw = torch.tensor([[0.25, -1.5, 2.0, -0.75]])
        log_prob, _ = evaluate_log_prob_and_entropy(actor, obs, raw)
        with torch.no_grad():
            latent = actor.mu(actor.state_extractor(obs["state"]))
            mean = actor._mean_layer(latent).double()
            lo, hi = actor.configuration["std_bounds"]
            std = (lo + (hi - lo) * torch.sigmoid(actor._std_layer(latent) + 2)).double()
            raw64 = raw.double()
            expected64 = (
                torch.distributions.Normal(mean, std).log_prob(raw64) - torch.log(1.0 - raw64.tanh().pow(2))
            ).sum(-1)
        self.assertTrue(
            torch.isclose(log_prob.double(), expected64, rtol=1e-4, atol=1e-4).all(),
            msg=f"log_prob={log_prob.item()} expected={expected64.item()}",
        )
        # Explicitly verify extreme saturation raw=12.0 stays finite (no log(0) NaN).
        raw_sat = torch.full((1, 4), 12.0)
        sat_lp, _ = evaluate_log_prob_and_entropy(actor, obs, raw_sat)
        self.assertTrue(torch.isfinite(sat_lp).all())
        # Also verify actor's own stochastic return_log_prob is finite.
        torch.manual_seed(123)
        _, actor_lp = actor(obs, deterministic=False, return_log_prob=True)
        self.assertTrue(torch.isfinite(actor_lp).all())

    def test_rejects_deterministic_only_actor(self):
        # M5: Reject actors lacking both std_bounds and log_std_bounds.
        actor = PolicyQuadrotor.create(hidden=(16,), std_bounds=None, log_std_bounds=None, device="cpu")
        env = EnvironmentQuadrotor(profile="hover", num_envs=4, device="cpu")
        obs = env.reset()
        with self.assertRaises(ValueError):
            PPO(actor, obs, _make_settings())
        with self.assertRaises(ValueError):
            GRPO(actor, obs, _make_settings())

    def test_ppo_and_grpo_end_to_end_and_ref_kl_resume(self):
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
                if name == "grpo":
                    self.assertIn("grpo_ref_kl", stats)
                    self.assertGreaterEqual(stats["grpo_ref_kl"], 0.0)

                saved = learner.state_dict()
                restored = cls(actor, obs, settings)
                restored.load_state_dict(saved)
                if name == "grpo":
                    self.assertEqual(restored.ref_updates, learner.ref_updates)
                    for k, v in learner.ref_actor.state_dict().items():
                        self.assertTrue(torch.equal(v, restored.ref_actor.state_dict()[k]))



    def test_grpo_replicates_physical_flight_state_and_preserves_target(self):
        # H1: Verify tuple-valued flight state is actually replicated across group members.
        for num_envs in (2, 4):
            with self.subTest(num_envs=num_envs):
                env = EnvironmentQuadrotor(profile="hover", num_envs=num_envs, device="cpu")
                obs = _replicate_group_states(env, group_size=2)
                state = env.state_dict()
                for g in range(num_envs // 2):
                    i, j = 2 * g, 2 * g + 1
                    for arr in state["flight"]:
                        self.assertTrue(torch.equal(arr[i], arr[j]))
                    self.assertTrue(torch.equal(obs["state"][i], obs["state"][j]))
                if num_envs == 4:
                    # H2: Verify group 1 leader is env 2 (not env 1) and shared target shape is preserved.
                    self.assertEqual(state["tensors"]["target"].shape[-1], 3)
                    self.assertFalse(
                        torch.equal(state["flight"][0][0], state["flight"][0][2]),
                        msg="Expected distinct leader states for group 0 (env 0) and group 1 (env 2)",
                    )

    def test_grpo_analytic_kl_matches_torch_kl_divergence(self):
        # H3: Verify exact analytic KL matches torch.distributions.kl_divergence.
        m1 = torch.randn(8, 4, requires_grad=True)
        s1 = torch.rand(8, 4).clamp_min(0.1)
        m2 = torch.randn(8, 4)
        s2 = torch.rand(8, 4).clamp_min(0.1)
        got = _analytic_gaussian_kl(m1, s1, m2, s2)
        expected = torch.distributions.kl_divergence(
            torch.distributions.Normal(m1, s1), torch.distributions.Normal(m2, s2)
        ).sum(dim=-1)
        self.assertTrue(torch.allclose(got, expected, atol=1e-5))
        self.assertTrue(torch.all(got >= 0.0))
        got.sum().backward()
        self.assertTrue(torch.isfinite(m1.grad).all())

    def test_grpo_analytic_kl_zero_at_identical_params(self):
        m = torch.randn(4, 4)
        s = torch.rand(4, 4).clamp_min(0.1)
        kl = _analytic_gaussian_kl(m, s, m.clone(), s.clone())
        self.assertTrue(torch.allclose(kl, torch.zeros(4), atol=1e-6))

if __name__ == "__main__":
    unittest.main()
