# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify trainable task transitions and state actor numerics."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

from experiments.quadrotor import EnvironmentQuadrotor, PolicyQuadrotor
from experiments.quadrotor.config import resolve_configuration
from newton.quadrotor import Quadrotor

ROOT = Path(__file__).parent


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class TestQuadrotorEnvironment(unittest.TestCase):
    """Exercise the policy environment with CPU and available CUDA tensors."""

    def devices(self):
        """Return devices supported by both Torch and Warp."""
        import torch

        return ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])

    def test_reference_task(self):
        """Match frozen disturbance observations, rewards and delayed dynamics."""
        import torch

        reference = np.load(ROOT / "policy_reference.npz")
        for device in self.devices():
            with self.subTest(device=device):
                env = EnvironmentQuadrotor(3, device=device, auto_reset=False, requires_grad=False)
                env.reset(state=torch.as_tensor(reference["initial"], device=device))
                env.wind[:] = torch.as_tensor(reference["wind"], device=device)
                env.reset(state=torch.as_tensor(reference["initial"], device=device))
                for index, action in enumerate(reference["actions"]):
                    np.testing.assert_allclose(
                        env.get_observation()["state"].cpu(), reference["observations"][index], atol=2e-5, rtol=1e-5
                    )
                    _, reward, _, _, _ = env.step(torch.as_tensor(action, device=device))
                    np.testing.assert_allclose(env.state.cpu(), reference["states"][index], atol=2e-4, rtol=1e-5)
                    np.testing.assert_allclose(reward.cpu(), reference["rewards"][index], atol=1e-7, rtol=1e-5)

    def test_complete_memory_gradients(self):
        """Match recurrent Torch steps to a single native tape through delay and motors."""
        import torch

        for device in self.devices():
            with self.subTest(device=device):
                env = EnvironmentQuadrotor(2, profile="hover", device=device, auto_reset=False)
                initial = env.state.detach().clone().requires_grad_()
                actions = torch.full((5, 2, 4), 0.03, device=device, requires_grad=True)
                wind = torch.full((5, 2, 3), 0.02, device=device, requires_grad=True)
                env.reset(state=initial)
                trajectory = [env.state]
                for action, drift in zip(actions, wind, strict=True):
                    env.step(action, wind=drift)
                    trajectory.append(env.state)
                trajectory = torch.stack(trajectory)
                reference = Quadrotor.rollout_torch(env.solver, initial, actions, wind=wind)
                torch.testing.assert_close(trajectory, reference, atol=2e-6, rtol=1e-5)
                weights = torch.linspace(-0.5, 0.7, trajectory.numel(), device=device).reshape_as(trajectory)
                inputs = (initial, actions, wind)
                actual_gradients = torch.autograd.grad((trajectory * weights).sum(), inputs)
                expected_gradients = torch.autograd.grad((reference * weights).sum(), inputs)
                for actual, expected in zip(actual_gradients, expected_gradients, strict=True):
                    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
                before = tuple(value.detach().clone() for value in env.flight)
                env.detach()
                self.assertTrue(all(value.grad_fn is None for value in env.flight))
                for actual, expected in zip(env.flight, before, strict=True):
                    torch.testing.assert_close(actual, expected)

    def test_terminal_and_selective_reset(self):
        """Preserve terminal data and clear complete history only on reset rows."""
        import torch

        for device in self.devices():
            with self.subTest(device=device):
                env = EnvironmentQuadrotor(2, profile="hover", device=device, max_episode_steps=3)
                state = env.state.clone()
                state[0, 2] = 0.05
                env.reset(state=state)
                observation, reward, terminated, truncated, info = env.step(torch.full((2, 4), 0.1, device=device))
                self.assertEqual(terminated.tolist(), [True, False])
                self.assertEqual(truncated.tolist(), [False, False])
                self.assertEqual(info["episode_length"].tolist(), [1, 1])
                self.assertEqual(env.episode_steps.tolist(), [0, 1])
                self.assertTrue(bool((env.flight[3][0] == 0).all()))
                self.assertGreater(float(env.flight[3][1].abs().sum()), 0)
                self.assertFalse(torch.equal(observation["state"][0], info["terminal_observation"]["state"][0]))
                torch.testing.assert_close(reward, info["episode_return"])
                for _ in range(2):
                    _, _, _, truncated, info = env.step(torch.zeros((2, 4), device=device))
                self.assertEqual(truncated.tolist(), [False, True])
                self.assertEqual(info["episode_length"].tolist(), [2, 3])
                self.assertEqual(env.episode_steps.tolist(), [2, 0])

    def test_command_validation(self):
        """Reject invalid commands before mutating flight or retained wind."""
        import torch

        for device in self.devices():
            env = EnvironmentQuadrotor(2, profile="hover", device=device, auto_reset=False, requires_grad=False)
            action = torch.zeros((2, 4), device=device)
            wind = torch.zeros((2, 3), device=device)
            invalid = (
                (action[:, :3], wind, "action must be float32"),
                (action.double(), wind, "action must be float32"),
                (action + float("nan"), wind, "action must be finite"),
                (action + float("inf"), wind, "action must be finite"),
                (action + 1.001, wind, "action must be normalized"),
                (action - 1.001, wind, "action must be normalized"),
                (action, wind[:, :2], "wind must be float32"),
                (action, wind.double(), "wind must be float32"),
                (action, wind + float("nan"), "wind must be finite"),
                (action, wind + float("inf"), "wind must be finite"),
                (action + float("nan"), wind[:, :2], "action must be finite"),
                (action + 1.001, wind + float("nan"), "wind must be finite"),
            )
            for command, drift, message in invalid:
                with self.subTest(device=device, message=message):
                    before = tuple(value.clone() for value in env.flight)
                    retained_wind = env.wind
                    with self.assertRaisesRegex(ValueError, message):
                        env.step(command, wind=drift)
                    self.assertIs(env.wind, retained_wind)
                    self.assertEqual(env.episode_steps.tolist(), [0, 0])
                    for value, expected in zip(env.flight, before, strict=True):
                        torch.testing.assert_close(value, expected, rtol=0, atol=0)
            env.wind[0, 0] = float("nan")
            with self.assertRaisesRegex(ValueError, "wind must be finite"):
                env.step(action)
            env.wind.zero_()
            strided_action = torch.zeros((2, 8), device=device)[:, ::2]
            strided_action[:, 0] = -1
            strided_action[:, 1] = 1
            strided_wind = torch.zeros((2, 6), device=device)[:, ::2]
            env.step(strided_action, wind=strided_wind)
            self.assertEqual(env.episode_steps.tolist(), [1, 1])

    def test_policy_round_trip(self):
        """Retain actor outputs and the resolved task contract across saving."""
        import torch

        actor = PolicyQuadrotor.create(features=(16,), hidden=(12, 8))
        probe = {"state": torch.randn(7, 13)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            configuration = {"profile": "disturbance", "physics_dt": 0.03}
            PolicyQuadrotor.save(path, actor, environment_configuration=configuration)
            loaded = PolicyQuadrotor.load(path)
            self.assertEqual(loaded.environment_configuration, resolve_configuration(configuration))
            torch.testing.assert_close(actor(probe), loaded(probe), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
