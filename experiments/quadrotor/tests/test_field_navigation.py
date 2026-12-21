# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check field reward derivatives and native camera/command history together."""

import importlib.util
import json
import unittest
from pathlib import Path

import warp as wp

from experiments.quadrotor import EnvironmentQuadrotor
from experiments.quadrotor.tasks.field_reward import reward_field


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("pxr"), "Requires Torch and USD")
class TestFieldNavigation(unittest.TestCase):
    def test_benchmark_exit_bounds(self):
        """Apply explicit benchmark boundaries without ending at the training limits."""
        import torch

        wp.init()
        scene = Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/forest_reference.usda"
        env = EnvironmentQuadrotor(
            5,
            profile="navigation",
            scene=str(scene),
            auto_reset=False,
            requires_grad=False,
            collision_reset=False,
            navigation_exit_bounds=((0, -30), (58, 30)),
        )
        state = torch.zeros(5, 13)
        state[:, 3] = 1
        state[:, :3] = torch.tensor([[0.5, 0, 2], [2, 29.5, 2], [58.1, 0, 2], [2, -30, 2], [2, 30, 2]])
        env.reset(state=state)
        _, _, _, _, info = env.step(torch.zeros(5, 4))
        self.assertEqual(info["boundary_exit"].tolist(), [False, False, True, True, False])
        self.assertEqual(info["goal_reached"].tolist(), [False, False, True, False, False])

    def test_uniform_target_speeds(self):
        """Field reset speeds are uniform in speed, rather than in squared speed."""
        import torch

        wp.init()
        scene = Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/forest_reference.usda"
        config = json.loads((Path(__file__).resolve().parents[1] / "configs/navigation_field.json").read_text())
        config.update(scene=str(scene), reset_states=None)
        env = EnvironmentQuadrotor(64, configuration=config, requires_grad=False)
        speeds = []
        for _ in range(64):
            env.reset()
            speeds.append(env.target.norm(dim=1))
        speeds = torch.cat(speeds)
        self.assertAlmostEqual(float(speeds.mean()), 6, delta=0.2)
        self.assertAlmostEqual(float((speeds < 6).float().mean()), 0.5, delta=0.03)

    def test_frozen_reward(self):
        """Match values and gradients captured from the cited historical equations."""
        import torch

        wp.init()
        torch.set_num_threads(1)
        reference = json.loads(Path(__file__).with_name("field_reference.json").read_text())
        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
        for device in devices:
            with self.subTest(device=device):
                inputs = [
                    torch.tensor(reference[name], device=device, requires_grad=True)
                    for name in ("state", "wind", "acceleration", "history")
                ]
                target = torch.tensor(reference["target"], device=device)
                points = torch.tensor(reference["points"], device=device)
                state, wind, acceleration, history = inputs
                actual = reward_field(state, wind, acceleration, target, points, history)
                gradients = torch.autograd.grad(actual.sum(), inputs)
                torch.testing.assert_close(actual, torch.tensor(reference["reward"], device=device))
                for actual, expected in zip(gradients, reference["gradients"], strict=True):
                    torch.testing.assert_close(actual, torch.tensor(expected, device=device))

    def test_native_history_and_camera(self):
        """Use direct native depth and recover command differences across selective resets."""
        import torch

        wp.init()
        scene = Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/forest_reference.usda"
        configuration = {
            "profile": "navigation",
            "task_version": "field-v1",
            "scene": str(scene),
            "physics_dt": 0.005,
            "integrator": "rk4",
            "collision_refine_steps": 0,
            "auto_reset": False,
        }
        env = EnvironmentQuadrotor(2, **configuration)
        state = torch.zeros(2, 13)
        state[:, :3] = torch.tensor([2, 0, 2])
        state[:, 3] = 1
        obs = env.reset(state=state)
        self.assertEqual((env.sensing.height, env.sensing.width), (12, 16))
        raw = env.sensing.depth_image(env.state).clone()
        raw = torch.where(raw == 0, 20.0, raw)
        torch.testing.assert_close(obs["depth"], 1 / (1 + raw.clamp(0.1, 24) / 3))
        first = torch.full((2, 4), 0.05, requires_grad=True)
        second = torch.full((2, 4), 0.1, requires_grad=True)
        env.step(first)
        _, reward, *_ = env.step(second)
        torch.testing.assert_close(env.flight[3][:, :4], first)
        torch.testing.assert_close(env.flight[3][:, 4:8], second)
        gradients = torch.autograd.grad(reward.sum(), (first, second))
        self.assertTrue(all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in gradients))
        env.detach()
        snapshot = env.state_dict()
        recovered = EnvironmentQuadrotor(2, **configuration)
        recovered.load_state_dict(snapshot)
        with torch.no_grad():
            torch.testing.assert_close(env.step(first)[1], recovered.step(first)[1], rtol=0, atol=0)
        history = env.flight[3].clone()
        env.reset(torch.tensor([True, False]), state=state)
        torch.testing.assert_close(env.flight[3][0], torch.zeros_like(history[0]))
        torch.testing.assert_close(env.flight[3][1], history[1])
