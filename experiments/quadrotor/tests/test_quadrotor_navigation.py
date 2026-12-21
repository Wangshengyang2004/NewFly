# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check native camera coordinates, scene isolation and navigation numerics."""

import builtins
import importlib.util
import json
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import warp as wp

from experiments.quadrotor import EnvironmentQuadrotor, PolicyQuadrotor

ROOT = Path(__file__).parent
ASSET = ROOT.parents[2] / "newton/examples/assets/quadrotor/forest_reference.usda"


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("pxr"), "Torch and USD importers are optional"
)
class TestQuadrotorNavigation(unittest.TestCase):
    """Verify analytical depth, actor gradients and frozen numerical references."""

    def test_navigation_resolved_configuration(self):
        """Match frozen trajectories with explicit physical settings."""
        import torch

        reference = np.load(ROOT / "episode_reference.npz")
        configuration = json.loads((ROOT / "navigation_reference_config.json").read_text())
        configuration["scene"] = str(ASSET)
        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                env = EnvironmentQuadrotor(1, device=device, requires_grad=False, **configuration)
                env.reset(state=torch.as_tensor(reference["initial"], device=device))
                states = []
                for action in reference["actions"]:
                    env.step(torch.as_tensor(action, device=device))
                    states.append(env.state.cpu().numpy().copy())
                np.testing.assert_allclose(states, reference["states"], atol=5e-5, rtol=1e-5)

    def test_planar_camera(self):
        """Measure forward depth along body +X with configured camera pooling."""
        import torch

        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        with tempfile.TemporaryDirectory() as directory:
            from pxr import Usd, UsdGeom, UsdPhysics

            scene = Path(directory) / "wall.usda"
            stage = Usd.Stage.CreateNew(str(scene))
            UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
            UsdGeom.SetStageMetersPerUnit(stage, 1)
            mesh = UsdGeom.Mesh.Define(stage, "/Wall")
            mesh.CreatePointsAttr(
                [
                    (5, 50, -50),
                    (5, -50, -50),
                    (5, -50, 50),
                    (5, 50, 50),
                    (10, 10, -20),
                    (10, -10, -20),
                    (-10, -10, -20),
                    (-10, 10, -20),
                ]
            )
            mesh.CreateFaceVertexCountsAttr([3, 3, 3, 3])
            mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7])
            mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            stage.GetRootLayer().Save()
            for device in devices:
                with self.subTest(device=device):
                    env = EnvironmentQuadrotor(
                        1,
                        profile="navigation_high_res",
                        scene=str(scene),
                        device=device,
                        position_mean=(0, 0, 2),
                        position_half=(0, 0, 0),
                        auto_reset=False,
                    )
                    observation = env.get_observation()
                    # Camera is 0.1 m in front of the body; wall is 5 m from its center.
                    expected = 1 / (1 + 4.9 / 3)
                    np.testing.assert_allclose(observation["depth"].cpu(), expected, atol=2e-6)

                    np.testing.assert_allclose(observation["state"][0, :3].cpu(), [1.2, 0, 0], atol=1e-6)
                    displayed = EnvironmentQuadrotor(
                        1,
                        profile="navigation_high_res",
                        scene=str(scene),
                        device=device,
                        position_mean=(0, 0, 2),
                        position_half=(0, 0, 0),
                        visuals=True,
                    )
                    np.testing.assert_array_equal(
                        displayed.get_observation()["depth"].cpu(), observation["depth"].cpu()
                    )
                    torch.manual_seed(13)
                    actor = PolicyQuadrotor.create(
                        depth={"channel": [8, 16], "kernel_size": 2, "stride": 2, "padding": 1, "layer": [16]},
                        hidden=(16,),
                        features=(16,),
                        device=device,
                        distribution="tanh_normal",
                    )
                    from torch.utils.checkpoint import checkpoint

                    # An exact x=0 start can cross the terminal boundary through
                    # roundoff before the delayed command arrives on the GPU.
                    probe = env.state.detach().clone()
                    probe[:, 0] = 1
                    expected_gradients = None
                    for recompute in (False, True):
                        env.reset(state=probe, seed=173)
                        actor.zero_grad(set_to_none=True)
                        rewards = []
                        for _ in range(4):
                            observed = env.get_observation()
                            action = checkpoint(actor, observed, use_reentrant=False) if recompute else actor(observed)
                            _, reward, _, _, _ = env.step(action)
                            rewards.append(reward)
                        loss = -torch.stack(rewards).mean()
                        loss.backward()
                        gradients = [value.grad.clone() for value in actor.parameters() if value.grad is not None]
                        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
                        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in gradients), 0)
                        if expected_gradients is None:
                            expected_gradients = gradients
                        else:
                            for actual, expected_gradient in zip(gradients, expected_gradients, strict=True):
                                torch.testing.assert_close(actual, expected_gradient, atol=1e-7, rtol=1e-5)
                        env.detach()
                    moved = env.state.detach().clone()
                    moved[:, :3] = torch.tensor((1, 0, 2), device=device)
                    moved[:, 3:7] = torch.tensor((1, 0, 0, 0), device=device)
                    new_observation = env.reset(state=moved)
                    np.testing.assert_allclose(new_observation["depth"].cpu(), 1 / (1 + 3.9 / 3), atol=2e-6)
                    np.testing.assert_allclose(observation["depth"].cpu(), expected, atol=2e-6)

            # Identical poses in different worlds must see only their own wall.
            second = Path(directory) / "far-wall.usda"
            stage.GetRootLayer().Export(str(second))
            far_stage = Usd.Stage.Open(str(second))
            far_mesh = UsdGeom.Mesh(far_stage.GetPrimAtPath("/Wall"))
            points = np.asarray(far_mesh.GetPointsAttr().Get()).copy()
            points[:4, 0] = 8
            far_mesh.GetPointsAttr().Set(points.tolist())
            far_stage.GetRootLayer().Save()
            for device in devices:
                batch = EnvironmentQuadrotor(
                    4,
                    profile="navigation",
                    scenes=[str(scene), str(second)],
                    device=device,
                    position_mean=(0, 0, 2),
                    position_half=(0, 0, 0),
                    requires_grad=False,
                )
                depth = batch.navigation.sensing.depth_image(batch.state)
                for row, distance in enumerate((4.9, 7.9, 4.9, 7.9)):
                    torch.testing.assert_close(depth[row], torch.full_like(depth[row], distance), atol=2e-5, rtol=0)
                distances = batch.navigation.collision_distance(batch.state)
                torch.testing.assert_close(distances, torch.tensor([5.0, 8.0, 5.0, 8.0], device=device))
                self.assertEqual(batch.navigation.sensing.model.world_count, 2)

                retained = batch.get_observation()["depth"]
                snapshot = retained.clone()
                moved = batch.state.detach().clone()
                moved[0, 0], moved[3, 0] = 2, 1
                selected = torch.tensor([True, False, False, True], device=device)
                rendered_views = []
                sensor = batch.navigation.sensing.sensor
                original_update = sensor.update

                def record_work(state, poses, rays, *, views=rendered_views, render=original_update, **kwargs):
                    # Count actual native camera work while still rendering every pixel.
                    views.append(poses.shape[0])
                    return render(state, poses, rays, **kwargs)

                with patch.object(sensor, "update", side_effect=record_work):
                    observation = batch.reset(selected, state=moved)
                    for row, distance in enumerate((2.9, 7.9, 4.9, 6.9)):
                        torch.testing.assert_close(
                            observation["depth"][row],
                            torch.full_like(observation["depth"][row], 1 / (1 + distance / 3)),
                            atol=2e-6,
                            rtol=0,
                        )
                    torch.testing.assert_close(retained, snapshot, atol=0, rtol=0)
                    self.assertEqual(rendered_views, [2], "A partial reset must render only its selected views")
                    batch.reset(torch.zeros_like(selected), state=moved)
                    self.assertEqual(rendered_views, [2], "An empty reset must preserve cached camera images")

    def test_navigation_reward(self):
        """Match frozen nearest points and collision reward gradients."""
        import torch

        reference = np.load(ROOT / "navigation_reference.npz")
        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        for device in devices:
            for refine_steps in (0, 5):
                with self.subTest(device=device, refine_steps=refine_steps):
                    prefix = f"reward_{refine_steps}_"
                    env = EnvironmentQuadrotor(
                        3,
                        profile="navigation_high_res",
                        device=device,
                        scene=str(ASSET),
                        collision_refine_steps=refine_steps,
                    )
                    state = torch.tensor(reference[prefix + "state"], device=device, requires_grad=True)
                    acceleration = torch.tensor(reference[prefix + "acceleration"], device=device, requires_grad=True)
                    env.flight = (state, *env.flight[1:])
                    env.acceleration = acceleration
                    env.navigation.ema = state[:, 7:10].detach().clone()
                    env.navigation.radius.fill_(0.2)
                    env.navigation.previous_distance = torch.tensor(
                        reference[prefix + "previous_distance"], device=device
                    )
                    positions = state[:, :3]
                    if refine_steps:
                        dt = torch.arange(5, device=device) * 0.006
                        positions = positions[:, None, :] + state[:, None, 7:10] * dt[None, :, None]
                    points = env.navigation.collision_points(positions)
                    np.testing.assert_allclose(points.cpu(), reference[prefix + "points"], atol=2e-5)
                    reward = env.navigation.reward(env.state, env.wind, env.acceleration, env.target, env.flight[3])
                    gradients = torch.autograd.grad(reward.sum(), (state, acceleration))
                    np.testing.assert_allclose(reward.detach().cpu(), reference[prefix + "value"], atol=3e-5)
                    np.testing.assert_allclose(
                        gradients[0].cpu(), reference[prefix + "state_gradient"], atol=1e-4, rtol=1e-4
                    )
                    np.testing.assert_allclose(
                        gradients[1].cpu(), reference[prefix + "acceleration_gradient"], atol=1e-6
                    )

    def test_native_usd_workflow(self):
        """Generate and load USD while rejecting legacy asset bridge imports."""
        from pxr import Usd

        original_import = builtins.__import__

        def native_only(name, *args, **kwargs):
            if name.split(".")[0] in ("trimesh", "habitat_sim", "meshio", "openmesh"):
                raise AssertionError(f"Unexpected asset bridge import: {name}")
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch("builtins.__import__", side_effect=native_only):
            generate = runpy.run_module("experiments.quadrotor.tools.scene")["generate"]
            first, second, third = (Path(directory) / name for name in ("first.usda", "second.usda", "third.usda"))
            generate(first, seed=42, density=0.002)
            generate(second, seed=42, density=0.002)
            generate(third, seed=43, density=0.002)
            stages = [Usd.Stage.Open(str(path)) for path in (first, second, third)]
            a, b, c = (stage.GetRootLayer().ExportToString() for stage in stages)
            self.assertEqual(a, b)
            self.assertNotEqual(a, c)
            env = EnvironmentQuadrotor(
                1, profile="navigation_high_res", device="cpu", scene=str(first), requires_grad=False
            )
            self.assertTrue(np.isfinite(env.get_observation()["depth"].numpy()).all())
            self.assertEqual(env.model.shape_count, 2 + int(52 * 52 * 0.002))
            np.testing.assert_allclose(env.bounds.cpu(), [[0, -30, 0], [60, 30, 10]])
            with self.assertRaisesRegex(ValueError, "must be USD"):
                EnvironmentQuadrotor(1, profile="navigation_high_res", scene="legacy.json")
            # Explicit CLI options must also apply when generating a dataset.
            output = Path(directory) / "dataset"
            command = runpy.run_module("experiments.quadrotor.tools.scene")["main"]
            with patch("sys.argv", ["scene", str(output), "--count", "2", "--kind", "forest", "--density", "0"]):
                command()
            for path in output.glob("*.usda"):
                stage = Usd.Stage.Open(str(path))
                metadata = stage.GetRootLayer().customLayerData
                self.assertEqual(metadata["kind"], "forest")
                self.assertEqual(metadata["obstacleCount"], 0)
