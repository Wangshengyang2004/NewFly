# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare native navigation rewards with independent Torch equations."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import warp as wp

from experiments.quadrotor import EnvironmentQuadrotor


def reference_reward(navigation, environment, previous):
    """Evaluate independent equations, including detached obstacle remapping."""
    import torch
    from torch.nn import functional as F

    velocity = environment.state[:, 7:10] + environment.wind
    speed = velocity.norm(dim=1)
    error = (navigation.ema - environment.target).norm(dim=1)
    reward = 0.1 - 0.03 * F.smooth_l1_loss(error, torch.ones_like(error), reduction="none")
    reward = reward - 0.01 * environment.state[:, 10:13].norm(dim=1)
    reward = reward - 0.003 * environment.acceleration.norm(dim=1).pow(1.3)
    w, x, y, z = environment.state[:, 3:7].unbind(dim=1)
    direction = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), dim=1)
    reward = reward + ((velocity / (speed[:, None] + 1e-6)) * direction).sum(dim=1) * speed * 0.004
    position = environment.state[:, :3]
    if navigation.refine_steps:
        dt = torch.arange(navigation.refine_steps, device=environment.device) * (0.03 / navigation.refine_steps)
        positions = position[:, None, :] + velocity[:, None, :] * dt[None, :, None]
        points = navigation.collision_points(positions)
        vector = points - positions.detach()
        distance = vector.norm(dim=-1, keepdim=True) + 1e-6
        unit = vector / distance
        velocity_unit = velocity.detach()[:, None, :] / (speed.detach()[:, None, None] + 1e-6)
        projection = (unit * velocity_unit).sum(dim=-1, keepdim=True)
        vertical = unit - projection * velocity_unit
        vertical = vertical / (vertical.norm(dim=-1, keepdim=True) + 1e-6)
        angle = projection.acos()
        factor = (1 - (distance.clamp(0.3, 2) - 0.3) / 1.7).square()
        increase = (torch.pi / 2 - angle) * 0.9 * (1 - torch.exp(-3 * factor))
        angle = torch.where(
            (angle >= torch.pi / 2) | (distance >= 2), angle, (angle + increase).clamp_max(torch.pi / 2)
        )
        points = (positions.detach() + (angle.cos() * velocity_unit + angle.sin() * vertical) * distance).detach()
        distance = (points - positions).norm(dim=-1)
        clearance = distance - navigation.radius[:, None]
        approach = (-torch.cat((previous[:, None], clearance), dim=1).diff(dim=1).detach() * 33 * 5).clamp_min(0)
    else:
        distance = (navigation.collision_points(environment.state[:, :3]) - position).norm(dim=1)
        clearance = distance - navigation.radius
        approach = ((previous - distance).detach() * 33).clamp_min(0)
    penalty = 7.5 * torch.log(1 + torch.exp(-32 * clearance)) * approach * -0.03
    penalty = penalty - 0.03 * 0.5 * approach * ((3 - clearance).clamp_min(0) / 3).square()
    return reward + (penalty.mean(dim=1) if navigation.refine_steps else penalty), (
        distance[:, -1].clone() if navigation.refine_steps else distance.clone()
    )


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class TestQuadrotorReward(unittest.TestCase):
    """Exercise reward values, memory and gradients on CPU and CUDA."""

    def test_navigation_gradients(self):
        """Preserve reward values and recurrent gradients near an obstacle."""
        import torch
        from pxr import Usd, UsdGeom, UsdPhysics

        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory) / "wall.usda"
            stage = Usd.Stage.CreateNew(str(scene))
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            mesh = UsdGeom.Mesh.Define(stage, "/Wall")
            mesh.CreatePointsAttr(
                [
                    (5, -20, -20),
                    (5, 20, -20),
                    (5, 20, 20),
                    (5, -20, 20),
                    (-20, -20, -20),
                    (20, -20, -20),
                    (20, 20, -20),
                    (-20, 20, -20),
                ]
            )
            mesh.CreateFaceVertexCountsAttr([3, 3, 3, 3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7])
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            stage.GetRootLayer().Save()
            for device in devices:
                env = EnvironmentQuadrotor(8, profile="navigation", scene=str(scene), device=device, auto_reset=False)
                for refine in (0, 5):
                    with self.subTest(device=device, refine=refine):
                        generator = torch.Generator(device=device).manual_seed(31)
                        states = torch.randn((3, 8, 13), device=device, generator=generator) * 0.3
                        states[:, :, 0] += 4.7
                        states[:, :, 2] += 2
                        states[:, :, 3:7] /= states[:, :, 3:7].norm(dim=2, keepdim=True)
                        states[:, :, 7] += 1
                        states[:, 0, 7:13] = 0
                        states.requires_grad_()
                        wind = torch.randn((8, 3), device=device, generator=generator) * 0.1
                        wind[0] = 0
                        wind.requires_grad_()
                        acceleration = torch.randn((8, 3), device=device, generator=generator)
                        acceleration[0] = 0
                        acceleration.requires_grad_()
                        ema = torch.randn((8, 3), device=device, generator=generator)
                        target = torch.randn((8, 3), device=device, generator=generator, requires_grad=True)
                        ema[1] = target[1].detach()
                        ema.requires_grad_()
                        radius = torch.linspace(0.1, 0.3, 8, device=device, requires_grad=True)
                        previous = torch.full((8,), 0.7, device=device, requires_grad=True)
                        env.navigation.refine_steps = refine
                        env.wind, env.acceleration, env.target = wind, acceleration, target
                        env.navigation.radius = radius
                        actual_previous, expected_previous = previous, previous
                        actual_ema, expected_ema = ema, ema
                        actual_rewards, expected_rewards = [], []
                        for state in states:
                            env.flight = (state, *env.flight[1:])
                            actual_ema = 2 / 31 * (state[:, 7:10] + wind) + 29 / 31 * actual_ema
                            env.navigation.ema = actual_ema
                            env.navigation.previous_distance = actual_previous
                            actual_rewards.append(
                                env.navigation.reward(env.state, env.wind, env.acceleration, env.target, env.flight[3])
                            )
                            collision_distance = (
                                env.navigation.collision_points(env.state[:, :3]) - state[:, :3]
                            ).norm(dim=1)
                            torch.testing.assert_close(
                                env.navigation.collision_distance(env.state), collision_distance, atol=3e-6, rtol=2e-5
                            )
                            actual_previous = env.navigation.previous_distance
                            expected_ema = 2 / 31 * (state[:, 7:10] + wind) + 29 / 31 * expected_ema
                            env.navigation.ema = expected_ema
                            expected, expected_previous = reference_reward(env.navigation, env, expected_previous)
                            expected_rewards.append(expected)
                            torch.testing.assert_close(actual_previous, expected_previous, atol=3e-6, rtol=2e-5)
                        actual = torch.stack(actual_rewards)
                        expected = torch.stack(expected_rewards)
                        torch.testing.assert_close(actual, expected, atol=5e-5, rtol=3e-5)
                        weights = torch.linspace(-0.5, 0.7, actual.numel(), device=device).reshape_as(actual)
                        inputs = (states, wind, acceleration, ema, target, radius, previous)
                        actual_gradients = torch.autograd.grad((actual * weights).sum(), inputs, allow_unused=True)
                        expected_gradients = torch.autograd.grad((expected * weights).sum(), inputs, allow_unused=True)
                        for value, reference in zip(actual_gradients, expected_gradients, strict=True):
                            if reference is None:
                                self.assertIsNone(value)
                            else:
                                self.assertTrue(bool(torch.isfinite(value).all()))
                                torch.testing.assert_close(value, reference, atol=2e-4, rtol=3e-4)
                        with torch.no_grad():
                            torch.testing.assert_close(
                                env.navigation.reward(env.state, env.wind, env.acceleration, env.target, env.flight[3]),
                                reference_reward(env.navigation, env, actual_previous)[0],
                                atol=5e-5,
                                rtol=3e-5,
                            )
                        moved = env.state.detach().clone()
                        moved[:, 0] -= 0.2
                        env.flight = (moved, *env.flight[1:])
                        fresh_distance = (env.navigation.collision_points(env.state[:, :3]) - moved[:, :3]).norm(dim=1)
                        torch.testing.assert_close(
                            env.navigation.collision_distance(env.state), fresh_distance, atol=3e-6, rtol=2e-5
                        )


if __name__ == "__main__":
    unittest.main()
