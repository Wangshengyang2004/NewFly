# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check that observing and recording cannot advance episode state."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import warp as wp

from experiments.quadrotor import EnvironmentQuadrotor
from experiments.quadrotor.config import resolve_configuration
from newton import CollisionPipeline, ShapeFlags
from newton.quadrotor import Quadrotor


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("pxr"), "Requires Torch and USD")
class TestLifecycle(unittest.TestCase):
    def test_navigation_snapshot(self):
        """Recover motor, delay, sensor and task state through selective automatic resets."""
        import torch

        wp.init()
        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        scene = Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/forest_reference.usda"
        for device in devices:
            with self.subTest(device=device), torch.no_grad():
                configuration = {
                    "profile": "navigation",
                    "scene": str(scene),
                    "collision_reset": False,
                    "max_episode_steps": 7,
                    "target_speed": [3, 15],
                }
                source = EnvironmentQuadrotor(2, configuration=configuration, device=device, seed=42)
                recovered = EnvironmentQuadrotor(2, configuration=configuration, device=device, seed=99)
                initial = source.state.clone()
                initial[:, :3] = torch.tensor([[2, 0, 2], [2, 10, 2]], device=device)
                initial[:, 3:] = 0
                initial[:, 3] = 1
                source.reset(state=initial)
                action = torch.tensor([[0.15, 0.03, 0.05, 0.02], [0.1, -0.02, 0.04, 0.01]], device=device)
                wind = torch.tensor([[0.1, -0.05, 0.02], [-0.1, 0.01, 0]], device=device)
                for _ in range(3):
                    source.step(action, wind=wind)
                source.reset(torch.tensor([True, False], device=device), state=initial)
                source.step(action)
                source.detach()
                saved = source.state_dict()
                recovered.load_state_dict(saved)
                before = saved["flight"][0].clone()
                resets = torch.zeros(2, device=device, dtype=torch.bool)
                for _ in range(9):
                    actual = recovered.step(action)
                    expected = source.step(action)
                    for key in actual[0]:
                        torch.testing.assert_close(actual[0][key], expected[0][key], rtol=0, atol=0)
                    for value, reference in zip(actual[1:4], expected[1:4], strict=True):
                        torch.testing.assert_close(value, reference, rtol=0, atol=0)
                    resets |= actual[4]["terminal_mask"]
                    for value, reference in zip(
                        (*recovered.flight, *recovered.navigation.memory(), recovered.target),
                        (*source.flight, *source.navigation.memory(), source.target),
                        strict=True,
                    ):
                        torch.testing.assert_close(value, reference, rtol=0, atol=0)
                self.assertTrue(bool(resets.all()))
                torch.testing.assert_close(saved["flight"][0], before, rtol=0, atol=0)
                torch.testing.assert_close(
                    source.generator.get_state(), recovered.generator.get_state(), rtol=0, atol=0
                )

    def test_swept_navigation_collision(self):
        """Detect thin-wall crossings and radius grazes in the correct scene."""
        import torch
        from pxr import Usd, UsdGeom, UsdPhysics

        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        with tempfile.TemporaryDirectory() as directory:
            scenes = []
            for x in (5, 8):
                path = Path(directory) / f"wall-{x}.usda"
                stage = Usd.Stage.CreateNew(str(path))
                UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
                UsdGeom.SetStageMetersPerUnit(stage, 1)
                mesh = UsdGeom.Mesh.Define(stage, "/Wall")
                mesh.CreatePointsAttr(
                    [(x, -1, 1), (x, 1, 1), (x, 1, 3), (x, -1, 3), (0, -30, 0), (60, -30, 0), (60, 30, 0), (0, 30, 0)]
                )
                mesh.CreateFaceVertexCountsAttr([3, 3, 3, 3])
                mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7])
                mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
                stage.GetRootLayer().Save()
                scenes.append(str(path))
            for device in devices:
                with self.subTest(device=device):
                    env = EnvironmentQuadrotor(
                        6,
                        profile="navigation",
                        scenes=scenes,
                        device=device,
                        requires_grad=False,
                        auto_reset=False,
                        collision_reset=True,
                        physics_dt=0.005,
                        integrator="rk4",
                        radius=0.1,
                    )
                    initial = torch.zeros((6, 13), device=device)
                    initial[:, :3] = torch.tensor(
                        [[4.7, 0, 2], [4.7, 0, 2], [4.7, 1.05, 2], [4.7, 1.05, 2], [4.7, 1.15, 2], [8, 0, 2]],
                        device=device,
                    )
                    initial[:, 3] = 1
                    initial[:5, 7] = 20
                    env.reset(state=initial)
                    action = torch.zeros((6, 4), device=device)
                    _, _, terminal, _, info = env.step(action)
                    self.assertGreater(float(env.state[0, 0]), 5.1)
                    self.assertGreater(float(env.navigation.collision_distance(env.state)[0]), env.radius)
                    expected = [True, False, True, False, False, True]
                    self.assertEqual(info["collision"].tolist(), expected)
                    self.assertIsInstance(env.navigation.sensing.collisions.pipeline, CollisionPipeline)
                    self.assertEqual(terminal.tolist(), expected)
                    self.assertFalse(bool(info["clean_goal"].any()))
                    stopped = env.state[[0, 2, 5]].clone()
                    _, _, terminal, _, info = env.step(action)
                    torch.testing.assert_close(env.state[[0, 2, 5]], stopped, rtol=0, atol=0)
                    self.assertFalse(bool(terminal[[0, 2, 5]].any()))
                    self.assertFalse(bool(info["collision"][[0, 2, 5]].any()))

    def test_visual_hover_camera(self):
        """Add actual native depth while preserving the state hover task equations."""
        import torch

        scene = Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/hover_room.usda"
        env = EnvironmentQuadrotor(1, profile="hover_visual", scene=str(scene), requires_grad=False)
        torch.testing.assert_close(env.bounds, torch.tensor([[-30.0, -20.0, 0.0], [30.0, 20.0, 8.0]]))
        state = torch.zeros((1, 13))
        state[:, :3] = torch.tensor([28, 0, 2])
        state[:, 3] = 1
        first = env.reset(state=state)
        self.assertEqual(tuple(first["depth"].shape), (1, 1, 64, 64))
        self.assertTrue(bool(torch.isfinite(first["depth"]).all()))
        self.assertTrue(bool(((first["depth"] >= 0) & (first["depth"] <= 1)).all()))
        self.assertTrue(bool((first["depth"] < 1).any()))
        expected = torch.cat(((env.target - state[:, :3]) / 10, state[:, 3:7], state[:, 7:] / 10), dim=1)
        torch.testing.assert_close(first["state"], expected)
        expected_reward = 0.1 - (state[:, :3] - env.target).norm(dim=1) / 90
        torch.testing.assert_close(env.get_reward(), expected_reward)
        self.assertAlmostEqual(float(first["depth"][0, 0, 32, 32]), 0.19, places=5)
        state[:, 0] += 1
        second = env.reset(state=state)
        self.assertFalse(torch.equal(first["depth"], second["depth"]))
        self.assertAlmostEqual(float(second["depth"][0, 0, 32, 32]), 0.09, places=5)
        state[:, :3] = torch.tensor([28, 0, 3])
        # Pitch the body-forward camera down to the floor, then up to the ceiling.
        for pitch_sign, distance in ((1, 2.9), (-1, 4.9)):
            state[:, 3:7] = torch.tensor([2**-0.5, 0, pitch_sign * 2**-0.5, 0])
            observation = env.reset(state=state)
            self.assertAlmostEqual(float(observation["depth"][0, 0, 32, 32]), distance / 10, places=5)

    def test_native_drone_visual(self):
        """Preserve native flight, depth and collision geometry with detailed USD avatars."""
        import torch
        from pxr import Usd, UsdGeom

        wp.init()
        torch.set_num_threads(1)
        root = Path(__file__).resolve().parents[3]
        asset = root / "newton/examples/assets/quadrotor/mini_quadrotor/asset.usdc"
        stage = Usd.Stage.Open(str(asset))
        self.assertEqual(UsdGeom.GetStageUpAxis(stage), UsdGeom.Tokens.z)
        self.assertEqual(UsdGeom.GetStageMetersPerUnit(stage), 1)
        self.assertEqual(
            stage.GetDefaultPrim().GetVariantSet("color").GetVariantNames(), ["blue", "green", "orange", "red"]
        )
        bounds = (
            UsdGeom.BBoxCache(0, [UsdGeom.Tokens.default_])
            .ComputeWorldBound(stage.GetDefaultPrim())
            .ComputeAlignedRange()
        )
        self.assertGreater(bounds.GetSize()[0], 0.15)
        self.assertLess(bounds.GetSize()[0], 0.3)
        self.assertFalse(stage.GetRootLayer().GetExternalReferences())
        settings = {
            "profile": "hover_visual",
            "scene": str(root / "newton/examples/assets/quadrotor/hover_room.usda"),
            "requires_grad": False,
            "device": "cpu",
        }
        with wp.ScopedDevice("cpu"):
            plain = EnvironmentQuadrotor(2, **settings)
            avatar = EnvironmentQuadrotor(2, visuals=True, **settings)
        self.assertEqual(avatar.model.body_count, plain.model.body_count)
        self.assertGreater(avatar.model.shape_count, plain.model.shape_count + 40)
        for name in ("body_mass", "body_inertia", "body_com"):
            torch.testing.assert_close(
                wp.to_torch(getattr(avatar.model, name)), wp.to_torch(getattr(plain.model, name)), rtol=0, atol=0
            )
        flags, bodies = avatar.model.shape_flags.numpy(), avatar.model.shape_body.numpy()
        for flag, body in zip(flags, bodies, strict=True):
            if body >= 0:
                self.assertTrue(flag & ShapeFlags.VISIBLE)
                self.assertFalse(flag & (ShapeFlags.COLLIDE_SHAPES | ShapeFlags.COLLIDE_PARTICLES))
        colors = avatar.model.shape_color.numpy()
        self.assertTrue((colors[bodies == 0, 0] > 0.5).any())
        self.assertTrue((colors[bodies == 1, 1] > 0.4).any())
        for _ in range(8):
            action = torch.zeros((2, 4))
            actual = avatar.step(action)
            expected = plain.step(action)
            torch.testing.assert_close(avatar.state, plain.state, rtol=0, atol=0)
            for name in ("state", "depth"):
                torch.testing.assert_close(actual[0][name], expected[0][name], rtol=0, atol=0)
            torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)
            torch.testing.assert_close(actual[4]["collision"], expected[4]["collision"], rtol=0, atol=0)

    def test_observation_reads(self):
        """Keep task memory unchanged across repeated observation and reward reads."""
        import torch

        scene = Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/forest_reference.usda"
        env = EnvironmentQuadrotor(
            2, profile="navigation", scene=str(scene), auto_reset=False, task_version="native-v2"
        )
        state = env.state.clone()
        state[:, :3] = torch.tensor([2, 0, 2])
        state[:, 7] = 2
        env.reset(state=state)
        observation, reward, _, _, _ = env.step(torch.full((2, 4), 0.1))
        memory = tuple(value.clone() for value in (env.navigation.ema, env.navigation.previous_distance))
        for _ in range(3):
            observed = env.get_observation()
            actual_reward = env.get_reward()
            for name in observation:
                torch.testing.assert_close(observed[name], observation[name], rtol=0, atol=0)
            torch.testing.assert_close(actual_reward, reward, rtol=0, atol=0)
            for actual, expected in zip((env.navigation.ema, env.navigation.previous_distance), memory, strict=True):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_batch_freeze_and_reset(self):
        """Match independent flights and preserve complete inactive and unreset rows."""
        import torch

        scene = Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/forest_reference.usda"
        wp.init()
        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device), torch.no_grad():
                settings = resolve_configuration(
                    {
                        "profile": "navigation",
                        "scene": str(scene),
                        "auto_reset": False,
                        "task_version": "native-v2",
                        "collision_reset": False,
                    }
                )
                batch = EnvironmentQuadrotor(2, configuration=settings, device=device, requires_grad=False)
                single = EnvironmentQuadrotor(1, configuration=settings, device=device, requires_grad=False)
                initial = batch.state.clone()
                initial[:, :3] = torch.tensor([[59.1, 0, 2], [2, 0, 2]], device=device)
                batch.reset(state=initial)
                single.reset(state=initial[1:])
                batch.navigation.radius.fill_(0.2)
                single.navigation.radius.fill_(0.2)
                action = torch.tensor([[0.1, 0.03, -0.02, 0.01]], device=device)
                batch.step(action.expand(2, -1))
                single.step(action)
                self.assertEqual(batch.active.tolist(), [False, True])
                frozen = tuple(
                    value[0].clone() for value in (*batch.flight, *batch.navigation.memory(), batch.acceleration)
                )
                frozen_length = batch.episode_steps[0].clone()
                frozen_return = batch.episode_returns[0].clone()
                for _ in range(3):
                    observation, reward, terminal, timeout, info = batch.step(action.expand(2, -1))
                    reference, expected_reward, _, _, _ = single.step(action)
                    torch.testing.assert_close(batch.state[1:], single.state, atol=2e-6, rtol=1e-5)
                    torch.testing.assert_close(reward[1:], expected_reward, atol=2e-6, rtol=1e-5)
                    for name in reference:
                        torch.testing.assert_close(observation[name][1:], reference[name], atol=2e-6, rtol=1e-5)
                    self.assertFalse(bool(terminal[0] | timeout[0] | info["goal_reached"][0]))
                    self.assertEqual(float(reward[0]), 0)
                    for actual, expected in zip(
                        (*batch.flight, *batch.navigation.memory(), batch.acceleration), frozen, strict=True
                    ):
                        torch.testing.assert_close(actual[0], expected, rtol=0, atol=0)
                torch.testing.assert_close(batch.episode_steps[0], frozen_length)
                torch.testing.assert_close(batch.episode_returns[0], frozen_return)
                native = Quadrotor.state_from_torch(batch.model, batch.flight)
                torch.testing.assert_close(wp.to_torch(native.body_q)[:, :3], batch.state[:, :3])
                preserved = tuple(
                    value[1].clone() for value in (*batch.flight, *batch.navigation.memory(), batch.acceleration)
                )
                before_observation = batch.get_observation()
                batch.reset(torch.tensor([True, False], device=device), state=initial)
                for actual, expected in zip(
                    (*batch.flight, *batch.navigation.memory(), batch.acceleration), preserved, strict=True
                ):
                    torch.testing.assert_close(actual[1], expected, rtol=0, atol=0)
                for name, expected in before_observation.items():
                    torch.testing.assert_close(batch.get_observation()[name][1], expected[1], rtol=0, atol=0)
                self.assertEqual(batch.active.tolist(), [True, True])
                self.assertEqual(int(batch.episode_steps[0]), 0)
                initial[0, :3] = torch.tensor([2, 29.5, 2], device=device)
                batch.reset(torch.tensor([True, False], device=device), state=initial)
                _, _, terminal, _, info = batch.step(action.expand(2, -1))
                self.assertTrue(bool(terminal[0] & info["escaped"][0] & info["boundary_exit"][0]))
                self.assertFalse(bool(info["success"][0] | info["goal_reached"][0]))

    def test_configuration_contract(self):
        """Resolve timing consistently and reject unsupported numerical semantics."""
        default = resolve_configuration({"profile": "navigation", "integrator": "rk4"})
        current = resolve_configuration({"profile": "navigation", "integrator": "rk4"}, training=True)
        self.assertEqual(default["task_version"], "native-v2")
        self.assertEqual(current["task_version"], "native-v2")
        self.assertEqual(current["integration_version"], "held-force-v1")
        self.assertEqual(resolve_configuration(current), current)
        env = EnvironmentQuadrotor(1, profile="hover", physics_dt=0.005, integrator="rk4")
        replay = EnvironmentQuadrotor(1, configuration=env.configuration)
        self.assertEqual(env.configuration, replay.configuration)
        self.assertEqual(replay.solver.substeps, 6)
        with self.assertRaisesRegex(ValueError, "control_dt=0.03"):
            resolve_configuration({"profile": "navigation", "control_dt": 0.06})
        with self.assertRaisesRegex(ValueError, "integration_version"):
            resolve_configuration({"integration_version": "coupled-rk4"})
