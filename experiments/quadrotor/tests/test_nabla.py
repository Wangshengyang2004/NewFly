# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for ∇Mimic (arXiv:2610.41654) and ∇PO (arXiv:2611.39503)."""

import math
import unittest

import torch

from experiments.quadrotor.environment import EnvironmentQuadrotor
from experiments.quadrotor.nabla import (
    NablaLearner,
    _policy_action_unclamped,
    clip_rows_to_median,
    compute_action_targets,
)
from experiments.quadrotor.policy import PolicyQuadrotor


def _make_settings(**overrides):
    base = {
        "critic_hidden": (32, 32),
        "critic_learning_rate": 1e-3,
        "critic_iterations": 2,
        "critic_batches": 2,
        "critic_buffer_device": "device",
        "critic_microbatch_size": None,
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
    def test_clip_rows_to_median_even_and_outlier(self):
        # M2: Even live count [1, 9] -> exact median is 5.0 (not lower middle 1.0).
        x = torch.zeros(2, 1, requires_grad=True)
        y = clip_rows_to_median(x, kappa=1.0)
        y.backward(torch.tensor([[1.0], [9.0]]))
        self.assertAlmostEqual(float(x.grad[0, 0]), 1.0, places=5)
        self.assertAlmostEqual(float(x.grad[1, 0]), 5.0, places=5)

    def test_clip_rows_to_median_preserves_zero_and_zeros_nonfinite_rows(self):
        x = torch.zeros(4, 3, requires_grad=True)
        y = clip_rows_to_median(x, kappa=3.0)
        grad = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [float("nan"), 1.0, 0.0], [1.0, 0.0, 0.0]])
        y.backward(grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(float(x.grad[1].abs().sum()), 0.0)
        self.assertEqual(float(x.grad[2].abs().sum()), 0.0)

    def test_compute_action_targets_scaling_bound_and_extreme_grad(self):
        a_pi = torch.tensor([[[0.9, -0.5], [1.5, 0.0]]])
        grad_a = torch.tensor([[[-10.0, 0.0], [0.0, -10.0]]])
        active = torch.tensor([[True, False]])
        targets, weights, stats = compute_action_targets(
            a_pi, grad_a, active, clip_kappa=3.0, step_rms=0.1, action_bound=1.0
        )
        # M3: Inactive saturated row MUST remain weight 0!
        self.assertEqual(float(weights[0, 0]), 1.0)
        self.assertEqual(float(weights[0, 1]), 0.0)
        self.assertTrue(torch.all(targets.abs() <= 1.0))
        self.assertGreater(float(targets[0, 0, 0]), 0.9)

        # M3: Extreme finite gradient (1e20) must not overflow float32 RMS -> eta=0.
        big_grad = torch.tensor([[[-1e20, 0.0], [0.0, -1e20]]])
        _, _, big_stats = compute_action_targets(
            torch.zeros(1, 2, 2), big_grad, torch.ones(1, 2, dtype=torch.bool), clip_kappa=3.0, step_rms=0.1
        )
        self.assertGreater(big_stats["nabla_eta"], 0.0)
        self.assertTrue(math.isfinite(big_stats["nabla_eta"]))

    def test_closed_loop_two_step_action_gradient(self):
        # H5 & C1: Exercise actual NablaLearner.rollout with checkpoint_actor False and True.
        from torch import nn

        class _LinearActor(nn.Module):
            def __init__(self):
                super().__init__()
                self.configuration = {"distribution": "normal", "feature_order": ("state",)}
                self.depth_extractor = None
                self.state_extractor = nn.Identity()
                self.mu = nn.Identity()
                self._mean_layer = nn.Linear(13, 4, bias=False)
                with torch.no_grad():
                    self._mean_layer.weight.zero_()
                    self._mean_layer.weight[0, 0] = 0.5

        class _TwoStepEnv:
            num_envs = 1
            device = torch.device("cpu")

            def __init__(self):
                self.step_idx = 0

            def step(self, cmd):
                self.step_idx += 1
                next_state = torch.zeros(1, 13)
                next_state[:, 0] = cmd[:, 0]
                reward = cmd[:, 0] if self.step_idx == 2 else torch.zeros(1)
                obs = {"state": next_state}
                info = {"active": torch.ones(1, dtype=torch.bool), "terminal_observation": obs}
                return obs, reward, torch.zeros(1, dtype=torch.bool), torch.zeros(1, dtype=torch.bool), info

        for checkpoint_actor in (False, True):
            with self.subTest(checkpoint_actor=checkpoint_actor):
                actor = _LinearActor()
                obs = {"state": torch.zeros(1, 13)}
                settings = _make_settings(cot_clip=0.0, act_noise=0.0)
                learner = NablaLearner(actor, obs, settings, variant="nabla_po")
                # Zero target critic so bootstrap does not add to exact 2-step derivative.
                with torch.no_grad():
                    for p in learner.target.parameters():
                        p.zero_()
                loss = learner.rollout(
                    actor,
                    _TwoStepEnv(),
                    obs,
                    horizon=2,
                    discount=1.0,
                    stochastic=False,
                    checkpoint_actor=checkpoint_actor,
                    sum_rewards=True,
                )
                g0, g1 = torch.autograd.grad(loss, learner._last_rollout["deltas"])
                self.assertAlmostEqual(float(-g1[0, 0].item()), 1.0, places=5)
                self.assertAlmostEqual(float(-g0[0, 0].item()), 0.5, places=5)

    def test_real_env_saturated_action_preserves_gradient(self):
        # B1: With the 1e-4 inset in _clamp_ste, gradients survive Warp's inner wp.clamp at saturation.
        env = EnvironmentQuadrotor(profile="hover", num_envs=4, device="cpu", requires_grad=True)
        obs = env.reset(seed=0)
        actor = PolicyQuadrotor.create(hidden=(16,), distribution="normal", device="cpu")
        with torch.no_grad():
            actor._mean_layer.bias.fill_(1.5)
        learner = NablaLearner(actor, obs, _make_settings(cot_clip=0.0, act_noise=0.0), variant="nabla_po")
        loss = learner.rollout(
            actor, env, obs, horizon=6, discount=0.99, stochastic=False, checkpoint_actor=False, sum_rewards=True
        )
        grads = torch.autograd.grad(loss, learner._last_rollout["deltas"])
        self.assertTrue(any(float(g.abs().sum()) > 0.0 for g in grads), msg="Expected nonzero gradient at saturated action")

    def test_ste_clamp_preserves_gradient_outside_bounds(self):
        # H1: Saturated actions (a_pi = 1.2) must still receive nonzero gradient via STE clamp.
        from experiments.quadrotor.nabla import _clamp_ste

        raw = torch.tensor([[1.2, -1.5, 0.3]], requires_grad=True)
        clamped = _clamp_ste(raw, -1.0, 1.0)
        self.assertTrue(torch.allclose(clamped, torch.tensor([[1.0, -1.0, 0.3]])))
        clamped.sum().backward()
        self.assertTrue(torch.equal(raw.grad, torch.ones_like(raw)))

    def test_normal_policy_saturation_recovery_has_gradient(self):
        # H5: Unclamped Normal regression restores nonzero gradient when mean > 1.
        actor = PolicyQuadrotor.create(hidden=(16,), device="cpu")
        with torch.no_grad():
            actor._mean_layer.weight.zero_()
            actor._mean_layer.bias.fill_(1.5)
        obs = {"state": torch.zeros(2, 13)}
        pred = _policy_action_unclamped(actor, obs)
        loss = ((pred - 0.5) ** 2).mean()
        loss.backward()
        self.assertGreater(float(actor._mean_layer.bias.grad.abs().sum()), 0.0)

    def test_nabla_mimic_and_po_end_to_end_saturated_and_resume(self):
        torch.manual_seed(42)
        env = EnvironmentQuadrotor(profile="hover", num_envs=4, device="cpu")
        obs = env.reset()
        actor = PolicyQuadrotor.create(hidden=(32, 32), device="cpu")
        # C2: Force saturated actor mean to verify noisy commands stay inside [-1, 1].
        with torch.no_grad():
            actor._mean_layer.bias.fill_(1.0)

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
                    horizon=6,
                    discount=0.99,
                    stochastic=False,
                    checkpoint_actor=False,
                    sum_rewards=True,
                )
                self.assertTrue(torch.isfinite(loss))
                stats = learner.step_actor_targets(actor, actor_opt, loss)
                env.detach()
                critic_stats = learner.update()

                self.assertTrue(math.isfinite(stats["nabla_reg_loss"]))
                self.assertTrue(math.isfinite(critic_stats["critic_loss"]))
                # H6: eval_actor returns ema_actor when decay > 0.
                self.assertIs(learner.eval_actor(actor), learner.ema_actor)
                settings_no_ema = {**settings, "ema_decay": 0.0}
                no_ema_learner = NablaLearner(actor, obs, settings_no_ema, variant=variant)
                self.assertIs(no_ema_learner.eval_actor(actor), actor)

                saved = learner.state_dict()
                restored = NablaLearner(actor, obs, settings, variant=variant)
                restored.load_state_dict(saved)
                self.assertEqual(restored.iteration, learner.iteration)
                self.assertEqual(restored.ema_steps, learner.ema_steps)
                for k, v in learner.ema_actor.state_dict().items():
                    self.assertTrue(torch.equal(v, restored.ema_actor.state_dict()[k]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for CPU-buffer indexing regression")
    def test_cuda_with_cpu_critic_buffer_and_microbatch(self):
        # H4 & M8: CUDA learner with CPU critic/target storage must not crash.
        env = EnvironmentQuadrotor(profile="hover", num_envs=4, device="cuda:0")
        obs = env.reset()
        actor = PolicyQuadrotor.create(hidden=(16,), device="cuda:0")
        settings = _make_settings(critic_buffer_device="cpu", critic_microbatch_size=4)
        learner = NablaLearner(actor, obs, settings, variant="nabla_mimic")
        opt = torch.optim.Adam(actor.parameters(), lr=1e-3)
        loss = learner.rollout(
            actor, env, obs, horizon=4, discount=0.99, stochastic=False, checkpoint_actor=False, sum_rewards=True
        )
        learner.step_actor_targets(actor, opt, loss)
        env.detach()
        stats = learner.update()
        self.assertTrue(math.isfinite(stats["critic_loss"]))


    def test_ema_first_decay_is_one_tenth(self):
        # L1: Compute warmup decay before incrementing ema_steps -> (1 + 0) / (10 + 0) = 0.1.
        actor = PolicyQuadrotor.create(hidden=(16,), distribution="normal", device="cpu")
        obs = {"state": torch.zeros(2, 13)}
        learner = NablaLearner(actor, obs, _make_settings(ema_decay=0.999), variant="nabla_po")
        with torch.no_grad():
            for p in learner.ema_actor.parameters():
                p.zero_()
            for p in actor.parameters():
                p.fill_(1.0)
        learner._update_ema(actor)
        self.assertEqual(learner.ema_steps, 1)
        for p in learner.ema_actor.parameters():
            self.assertTrue(torch.allclose(p, torch.full_like(p, 0.9), atol=1e-6))

    def test_target_buffer_skips_single_slot_and_preserves_storage_device(self):
        # M6 & L2: capacity == 1 omits slot payload; load_state_dict keeps current storage_device.
        from ..nabla import _ActionTargetBuffer

        buf1 = _ActionTargetBuffer(capacity=1, storage_device="cpu")
        buf1.push({"state": torch.zeros(2, 3, 4)}, torch.zeros(2, 3, 2), torch.ones(2, 3))
        saved1 = buf1.state_dict()
        self.assertEqual(saved1["slots"], [])
        self.assertEqual(saved1["count"], 0)
        self.assertEqual(saved1["cursor"], 0)

        buf2 = _ActionTargetBuffer(capacity=2, storage_device="cpu")
        buf2.push({"state": torch.ones(2, 3, 4)}, torch.zeros(2, 3, 2), torch.ones(2, 3))
        saved2 = buf2.state_dict()
        saved2["storage_device"] = "cuda:9"
        restored = _ActionTargetBuffer(capacity=2, storage_device="cpu")
        restored.load_state_dict(saved2)
        self.assertEqual(restored.storage_device, "cpu")
        self.assertEqual(restored.count, 1)
        self.assertEqual(str(restored.slots[0][1].device), "cpu")

    def test_removed_profiles_raise_clear_error(self):
        # L5: Old removed profile names produce an explicit migration message.
        from ..config import resolve_configuration

        for removed in ("hover_raw", "disturbance"):
            with self.assertRaisesRegex(ValueError, "was removed"):
                resolve_configuration({"profile": removed})


    def test_cli_nabla_defaults_align_with_recipe(self):
        # M3 & M4: nabla_po defaults to horizon=8 even on hover; nabla_mimic defaults to 64;
        # omitted nabla_target_batch defers to ceil(num_envs * horizon / target_steps).
        from ..cli import _create_parser, _training_budget

        for profile in ("hover", "hover_visual", "navigation"):
            _, h_po = _training_budget(profile, algorithm="nabla_po")
            _, h_mimic = _training_budget(profile, algorithm="nabla_mimic")
            self.assertEqual(h_po, 8, msg=f"nabla_po default horizon on {profile}")
            self.assertEqual(h_mimic, 64, msg=f"nabla_mimic default horizon on {profile}")

        parser = _create_parser()
        args = parser.parse_args(["train", "--checkpoint", "dummy.pt", "--algorithm", "nabla_po"])
        self.assertIsNone(args.nabla_target_batch)


if __name__ == "__main__":
    unittest.main()
