# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check recoverable policy training against uninterrupted updates."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import warp as wp

from experiments.quadrotor import EnvironmentQuadrotor, PolicyQuadrotor, cli
from experiments.quadrotor import train as trainer
from experiments.quadrotor.optimization import learning_rate_factor
from experiments.quadrotor.shac import SHAC, lambda_returns


def training_args(**settings):
    """Build complete trainer inputs from the actual CLI defaults."""
    args = cli._create_parser().parse_args(["train", "--checkpoint", "unused.pt"])
    vars(args).update(settings)
    cli._resolve_algorithm_options(args)
    return args


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class TestQuadrotorTraining(unittest.TestCase):
    """Exercise checkpoints with the real differentiable trainer."""

    @classmethod
    def setUpClass(cls):
        """Initialize the shared runtime once for policy and task tests."""
        import torch

        wp.init()
        torch.set_num_threads(1)

    def test_hover_training_defaults(self):
        """Resolve task budgets after config loading and preserve explicit overrides."""
        cases = (
            ("hover_state.json", [], 300, 64, 64),
            ("hover_visual.json", [], 500, 64, 64),
            ("hover_state.json", ["--profile", "hover_heading"], 300, 64, 64),
            ("mixed_navigation.json", [], 50, 24, 64),
            ("mixed_navigation.json", ["--algorithm", "shac_q", "--sum-rewards"], 50, 150, 64),
            ("hover_visual.json", ["--updates", "7", "--horizon", "8", "--num-envs", "2"], 7, 8, 2),
        )
        configs = Path(__file__).resolve().parents[1] / "configs"
        for name, overrides, updates, horizon, count in cases:
            with self.subTest(config=name, overrides=overrides):
                args = cli._create_parser().parse_args(
                    ["train", "--checkpoint", "unused.pt", "--environment-config", str(configs / name), *overrides]
                )
                configuration = json.loads(args.environment_config.read_text())
                profile = args.profile or configuration["profile"]
                actual = cli._training_budget(
                    profile, updates=args.updates, horizon=args.horizon, algorithm=args.algorithm
                )
                self.assertEqual((*actual, args.num_envs), (updates, horizon, count))

    def test_validation_ranking(self):
        """Prefer a successful hold over higher reward and reject incomplete evaluations."""
        failed = {
            "validation_steps": 32,
            "validation_reward": 0.099,
            "validation_survival_fraction": 0.0,
            "validation_hover_fraction": 0.0,
        }
        held = {
            **failed,
            "validation_reward": 0.094,
            "validation_survival_fraction": 1.0,
            "validation_hover_fraction": 1.0,
        }
        regressed = {**held, "validation_reward": 0.098, "validation_hover_fraction": 0.0}
        self.assertGreater(trainer.validation_score(held, 32), trainer.validation_score(failed, 32))
        self.assertGreater(trainer.validation_score(held, 32), trainer.validation_score(regressed, 32))
        self.assertIsNone(trainer.validation_score(held, 64))
        self.assertIsNone(trainer.validation_score({"validation_reward": 1}, 32))

        hovering = {
            "validation_steps": 32,
            "validation_reward": 0.09,
            "validation_survival_fraction": 1.0,
            "validation_clean_goal_fraction": 0.0,
            "validation_progress_m": 0.0,
        }
        navigating = {
            **hovering,
            "validation_reward": -0.1,
            "validation_clean_goal_fraction": 0.5,
            "validation_progress_m": 30.0,
        }
        self.assertGreater(trainer.validation_score(navigating, 32), trainer.validation_score(hovering, 32))

    def test_validation_episode(self):
        """Expose late collisions instead of accepting a short high-reward prefix."""
        import torch

        actor = PolicyQuadrotor.create(features=(8,), hidden=(8,))
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.zero_()
            actor._mean_layer.bias[2] = 0.2
        environment = EnvironmentQuadrotor(
            2,
            profile="hover",
            requires_grad=False,
            auto_reset=False,
            max_episode_steps=256,
            position_half=(0, 0, 0),
        )
        short = trainer.evaluate(actor, environment, 64)
        self.assertEqual(short["validation_survival_fraction"], 1)
        self.assertGreater(short["validation_reward"], 0.08)
        result = trainer.evaluate(actor, environment, 256)
        self.assertGreater(result["validation_collision_fraction"], 0)
        self.assertEqual(result["validation_survival_fraction"], 0)
        self.assertGreater(result["validation_final_position_error_m"], 0.5)
        self.assertEqual(result["validation_steps"], 256)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            PolicyQuadrotor.save(root / "policy.pt", actor, environment_configuration=environment.configuration)
            with patch(
                "sys.argv",
                [
                    "quadrotor",
                    "evaluate",
                    "--checkpoint",
                    str(root / "policy.pt"),
                    "--output",
                    str(root / "play"),
                    "--num-envs",
                    "2",
                    "--steps",
                    "256",
                    "--max-episode-steps",
                    "300",
                ],
            ):
                cli.main()
            replay = json.loads((root / "play/play.json").read_text())
            self.assertGreater(replay["collision_count"], 0)
            self.assertEqual(replay["hover_hold_count"], 0)

    def test_shac_returns(self):
        """Match finite-window TD(lambda) at resets and at lambda endpoints."""
        import torch

        rewards = torch.tensor([[1.0, 1.0], [2.0, 2.0], [100.0, 100.0]], requires_grad=True)
        # Row 0 terminates at t=1; row 1 times out there with pre-reset V=5.
        values = torch.tensor([[3.0, 3.0], [0.0, 5.0], [7.0, 7.0]], requires_grad=True)
        done = torch.tensor([[False, False], [True, True], [False, False]])
        for trace in (0.0, 0.4, 1.0):
            with self.subTest(trace=trace):
                actual = lambda_returns(rewards, values, done, discount=0.9, trace_lambda=trace)
                expected = torch.tensor(
                    [
                        [1 + 0.9 * ((1 - trace) * 3 + trace * 2), 1 + 0.9 * ((1 - trace) * 3 + trace * 6.5)],
                        [2, 6.5],
                        [106.3, 106.3],
                    ]
                )
                torch.testing.assert_close(actual, expected)
                self.assertFalse(actual.requires_grad)

    def test_shac_bootstrap_gradient(self):
        """Differentiate frozen terminal values through actual Newton flights."""
        import torch

        torch.manual_seed(42)
        actor = PolicyQuadrotor.create(features=(), hidden=(), distribution="tanh_normal")
        with torch.no_grad():
            actor._mean_layer.weight.zero_()
            actor._mean_layer.bias.zero_()
        env = EnvironmentQuadrotor(2, profile="hover", max_episode_steps=32, auto_reset=True)
        saved = env.state_dict()
        learner = SHAC(
            actor,
            env.get_observation(),
            {
                "critic_hidden": (),
                "critic_learning_rate": 0.002,
                "critic_iterations": 2,
                "critic_batches": 2,
                "trace_lambda": 0.95,
                "target_tau": 0.6,
            },
        )

        def objective():
            env.load_state_dict(saved)
            return learner.rollout(
                actor,
                env,
                env.get_observation(),
                horizon=8,
                discount=0.99,
                stochastic=False,
                checkpoint_actor=False,
                sum_rewards=True,
            )

        reward_gradient = torch.autograd.grad(objective(), actor._mean_layer.bias)[0]
        with torch.no_grad():
            learner.target.value[-1].weight[0, 7] = 3.0
        loss = objective()
        gradient = torch.autograd.grad(loss, actor._mean_layer.bias)[0]
        self.assertGreater(float((gradient - reward_gradient).norm()), 0.001)
        original = actor._mean_layer.bias.detach().clone()
        results = []
        for delta in (0.001, -0.001):
            with torch.no_grad():
                actor._mean_layer.bias.copy_(original)
                actor._mean_layer.bias[2] += delta
            results.append(float(objective().detach()))
        finite_difference = (results[0] - results[1]) / 0.002
        self.assertAlmostEqual(float(gradient[2]), finite_difference, delta=0.001)
        self.assertTrue(all(parameter.grad is None for parameter in learner.target.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in learner.target.parameters()))
        self.assertFalse(set(map(id, actor.parameters())) & set(map(id, learner.critic.parameters())))

        # A real one-step time limit must bootstrap on its final state, not reset.
        timed = EnvironmentQuadrotor(2, profile="hover", max_episode_steps=1, auto_reset=True)
        state = timed.state.detach().clone()
        state[:, 0] = 2.0
        timed.reset(state=state)
        timed_saved = timed.state_dict()
        with torch.no_grad():
            actor._mean_layer.bias.copy_(original)
            learner.target.value[-1].weight.zero_()
            learner.target.value[-1].weight[0, 0] = 2.0
            reset_obs, reward, terminal, timeout, info = timed.step(actor(timed.get_observation()))
            self.assertTrue(timeout.all() and not terminal.any())
            expected = reward + 0.99 * learner.target(info["terminal_observation"])
            wrong = reward + 0.99 * learner.target(reset_obs)
            self.assertGreater(float((expected - wrong).abs().max()), 0.01)
        timed.load_state_dict(timed_saved)
        learner.rollout(
            actor,
            timed,
            timed.get_observation(),
            horizon=1,
            discount=0.99,
            stochastic=False,
            checkpoint_actor=False,
            sum_rewards=True,
        )
        torch.testing.assert_close(learner.buffer[1], expected)

        # Start outside the room to force true termination through native checks.
        state[:, 0] = 31.0
        timed.reset(state=state)
        with torch.no_grad():
            _, reward, terminal, _, _ = timed.step(actor(timed.get_observation()))
            self.assertTrue(terminal.all())
        timed.reset(state=state)
        learner.rollout(
            actor,
            timed,
            timed.get_observation(),
            horizon=1,
            discount=0.99,
            stochastic=False,
            checkpoint_actor=False,
            sum_rewards=True,
        )
        torch.testing.assert_close(learner.buffer[1], reward)
        self.assertEqual(learner.bootstrap_mean, 0)
        samples, targets, _ = learner.buffer
        before = (learner.critic(samples).detach() - targets).square().mean()
        previous_target = {name: value.clone() for name, value in learner.target.state_dict().items()}
        actor_before = {name: value.clone() for name, value in actor.state_dict().items()}
        metrics = learner.update()
        after = (learner.critic(samples).detach() - targets).square().mean()
        self.assertLess(float(after), float(before))
        self.assertGreater(metrics["critic_gradient_norm"], 0)
        for name, value in learner.target.state_dict().items():
            torch.testing.assert_close(value, 0.4 * previous_target[name] + 0.6 * learner.critic.state_dict()[name])
        for name, value in actor.state_dict().items():
            torch.testing.assert_close(value, actor_before[name], atol=0, rtol=0)

    @unittest.skipUnless(importlib.util.find_spec("pxr"), "Requires USD")
    def test_validation_clean_goal(self):
        """Count a clean navigation finish as survival and a side exit as failure."""
        import torch

        actor = PolicyQuadrotor.create(features=(8,), hidden=(8,))
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.zero_()
        for position, velocity, survived in (((58.99, 28, 3), (5, 0, 0), 1), ((30, 28.99, 3), (0, 5, 0), 0)):
            reset_state = {
                "position": {"mean": position, "half": (0, 0, 0)},
                "orientation": {"mean": (0, 0, 0), "half": (0, 0, 0)},
                "velocity": {"mean": velocity, "half": (0, 0, 0)},
                "angular_velocity": {"mean": (0, 0, 0), "half": (0, 0, 0)},
            }
            environment = EnvironmentQuadrotor(
                1,
                profile="navigation",
                scene=str(
                    Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/forest_reference.usda"
                ),
                requires_grad=False,
                auto_reset=False,
                max_episode_steps=2,
                reset_states=(reset_state,),
            )
            result = trainer.evaluate(actor, environment, 2)
            self.assertGreater(float(environment.state[0, 0 if survived else 1]), 59 if survived else 29)
            self.assertEqual(result["validation_collision_fraction"], 0)
            self.assertEqual(result["validation_survival_fraction"], survived)
            self.assertEqual(result["validation_clean_goal_fraction"], survived)
            self.assertEqual(result["validation_escape_fraction"], 1 - survived)
            self.assertGreater(result["validation_episode_length"], 0)
            self.assertTrue(torch.isfinite(torch.tensor(result["validation_progress_m"])))

    @unittest.skipUnless(importlib.util.find_spec("pxr"), "Requires USD")
    def test_depth_learning_rate(self):
        """Scale actual encoder updates while retaining identical control-head updates."""
        import torch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def run(name, depth_learning_rate):
                torch.manual_seed(42)
                actor = PolicyQuadrotor.create(
                    features=(8,),
                    hidden=(8,),
                    activation="leaky_relu",
                    depth={"channel": [2], "kernel_size": 3, "stride": 16, "padding": 1, "layer": [4]},
                    depth_shape=(1, 64, 64),
                )
                initial = {key: value.clone() for key, value in actor.state_dict().items()}
                args = training_args(
                    num_envs=2,
                    validation_envs=2,
                    device="cpu",
                    seed=42,
                    learning_rate=0.001,
                    depth_learning_rate=depth_learning_rate,
                    horizon=8,
                    eval_interval=1,
                    output=root / name,
                    checkpoint=root / name / "policy.pt",
                    updates=1,
                    resume=False,
                )
                configuration = {
                    "profile": "hover_visual",
                    "scene": str(
                        Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/hover_room.usda"
                    ),
                    "max_episode_steps": 8,
                }
                trainer.train(args, actor, configuration)
                return actor.state_dict(), initial

            standard, initial = run("standard", None)
            slower, _ = run("slower", 0.00001)
            changes = []
            for weights in (standard, slower):
                changes.append(
                    sum(
                        (weights[key] - initial[key]).square().sum()
                        for key in weights
                        if key.startswith("depth_extractor.")
                    ).sqrt()
                )
            self.assertGreater(float(changes[0]), 0)
            self.assertAlmostEqual(float(changes[1] / changes[0]), 0.01, delta=0.0001)
            for key in standard:
                if not key.startswith("depth_extractor."):
                    torch.testing.assert_close(standard[key], slower[key], atol=0, rtol=0)
            saved = torch.load(root / "slower/training-state.pt", weights_only=True)
            self.assertEqual(saved["settings"]["depth_learning_rate"], 0.00001)
            self.assertEqual([group["lr"] for group in saved["optimizer"]["param_groups"]], [0.001, 0.00001])

    def test_log_std_sampling(self):
        """Match reparameterized tanh Gaussian actions and their std gradients."""
        import torch

        torch.manual_seed(27)
        actor = PolicyQuadrotor.create(
            features=(8,), hidden=(8,), distribution="tanh_normal", log_std_bounds=(-10, 2), separate_std=True
        )
        observation = {"state": torch.randn(5, 13)}
        latent = actor.mu(actor.state_extractor(observation["state"]))
        mean = actor._mean_layer(latent)
        std = actor._std_layer(actor.std_mlp(actor.state_extractor(observation["state"]))).clamp(-10, 2).exp()
        torch.manual_seed(91)
        expected = torch.distributions.Normal(mean, std).rsample().tanh()
        torch.manual_seed(91)
        actual = actor(observation, deterministic=False)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual.sum().backward()
        self.assertGreater(float(actor._std_layer.weight.grad.norm()), 0)

    def test_state_preserving_visual_initialization(self):
        """Add trainable vision without changing a fresh state controller's initial actions."""
        import torch

        for hidden in ((8,), ()):
            for feature_order in (("state", "depth"), ("depth", "state")):
                settings = {
                    "features": (8,),
                    "hidden": hidden,
                    "activation": "leaky_relu",
                    "separate_std": True,
                    "log_std_bounds": (-10, 2),
                    "distribution": "tanh_normal",
                }
                torch.manual_seed(42)
                state_actor = PolicyQuadrotor.create(**settings)
                torch.manual_seed(42)
                actor = PolicyQuadrotor.create(
                    **settings,
                    depth={"channel": [2], "kernel_size": 3, "stride": 16, "padding": 1, "layer": [4]},
                    depth_shape=(1, 64, 64),
                    feature_order=feature_order,
                    preserve_state_initialization=True,
                )
                observation = {"state": torch.randn(2, 13), "depth": torch.rand(2, 1, 64, 64)}
                for deterministic in (True, False):
                    torch.manual_seed(7)
                    expected = state_actor(observation, deterministic=deterministic)
                    torch.manual_seed(7)
                    actual = actor(observation, deterministic=deterministic)
                    torch.testing.assert_close(actual, expected)
                self.assertTrue(all(parameter.requires_grad for parameter in actor.parameters()))
                optimizer = torch.optim.Adam(actor.parameters(), lr=0.001)
                for _ in range(2):
                    optimizer.zero_grad()
                    (actor(observation) - 0.2).square().mean().backward()
                    optimizer.step()
                image_gradient = sum(parameter.grad.square().sum() for parameter in actor.depth_extractor.parameters())
                self.assertGreater(float(image_gradient), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            PolicyQuadrotor.save(
                path,
                actor,
                environment_configuration={
                    "profile": "hover_visual",
                    "scene": str(
                        Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/hover_room.usda"
                    ),
                },
            )
            restored = PolicyQuadrotor.load(path)
            self.assertTrue(restored.configuration["preserve_state_initialization"])
            torch.testing.assert_close(actor(observation), restored(observation))

    def test_hover_policy_configuration(self):
        """Train and reload the documented hover actor through the actual CLI."""
        recipe = Path(__file__).resolve().parents[1] / "configs/hover_state_policy.json"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            arguments = [
                "quadrotor",
                "train",
                "--profile",
                "hover",
                "--checkpoint",
                str(root / "policy.pt"),
                "--output",
                str(root),
                "--policy-config",
                str(recipe),
                "--stochastic",
                "--sum-rewards",
                "--discount",
                "0.99",
                "--updates",
                "1",
                "--horizon",
                "4",
                "--num-envs",
                "2",
                "--validation-envs",
                "2",
                "--validation-steps",
                "4",
                "--max-episode-steps",
                "4",
            ]
            with patch("sys.argv", arguments):
                cli.main()
            actor = PolicyQuadrotor.load(root / "policy.pt")
            settings = json.loads((root / "train.json").read_text())
            self.assertEqual(actor.configuration["hidden"], (192, 96))
            self.assertEqual(actor.configuration["distribution"], "tanh_normal")
            self.assertTrue(actor.configuration["separate_std"])
            self.assertEqual(list(actor.configuration["log_std_bounds"]), [-10, 2])
            self.assertTrue(settings["stochastic"] and settings["sum_rewards"])
            self.assertEqual(settings["discount"], 0.99)
            self.assertEqual(settings["configuration"]["physics_dt"], 0.005)
            self.assertEqual(settings["metrics"][-1]["validation_steps"], 4)
            self.assertGreater(settings["metrics"][-1]["gradient_norm"], 0)
            with patch(
                "sys.argv",
                [
                    "quadrotor",
                    "evaluate",
                    "--checkpoint",
                    str(root / "policy.pt"),
                    "--output",
                    str(root / "evaluation"),
                    "--num-envs",
                    "2",
                    "--steps",
                    "8",
                    "--max-episode-steps",
                    "12",
                ],
            ):
                cli.main()
            evaluation = json.loads((root / "evaluation/play.json").read_text())
            self.assertEqual(evaluation["steps"], 8)
            self.assertEqual(evaluation["timeout_count"], 0)
            self.assertAlmostEqual(evaluation["hover_hold_seconds"], 0.24)
            self.assertGreaterEqual(evaluation["final_mean_position_error_m"], 0)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class TestQuadrotorRecovery(unittest.TestCase):
    """Verify exact actor, critic, optimizer, flight and RNG recovery."""

    @classmethod
    def setUpClass(cls):
        """Initialize the shared runtime once for the recovery matrix."""
        import torch

        wp.init()
        torch.set_num_threads(1)

    def test_stochastic_resume(self):
        """Recompute sampled actions and restore their RNG without changing updates."""
        self.check_resume_training("cpu", stochastic=True)

    def test_shac_resume(self):
        """Resume critic, target, optimizer and sampled actor updates exactly."""
        import torch

        self.check_resume_training("cpu", stochastic=True, algorithm="shac")
        if wp.is_cuda_available() and torch.cuda.is_available() and importlib.util.find_spec("pxr"):
            self.check_resume_training(
                "cuda:0", stochastic=True, visual=True, depth_learning_rate=1e-5, algorithm="shac"
            )

    @unittest.skipUnless(importlib.util.find_spec("pxr"), "Requires USD")
    def test_visual_stochastic_resume(self):
        """Preserve rendered observations and sampled CNN gradients on recomputation."""
        self.check_resume_training("cpu", stochastic=True, visual=True, depth_learning_rate=0.00001)

    def test_resume_training(self):
        """Match resumed weights and optimizer state to uninterrupted training."""
        import torch

        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        for device in devices:
            with self.subTest(device=device):
                self.check_resume_training(device)

    def test_cosine_schedule_resume(self):
        """Change both optimizer rates by sample count and recover without resetting phase."""
        for samples, expected in (
            (0, 1.0),
            (12_000_000, 0.2),
            (24_000_000, 1.0),
            (245_760, 0.9991723345592618),
            (54_067_200, 0.5929631879553199),
        ):
            self.assertAlmostEqual(
                learning_rate_factor(samples, schedule="cosine", final_factor=0.2, half_period_samples=12_000_000),
                expected,
            )
        self.check_resume_training("cpu", algorithm="shac", schedule="cosine")

    def check_resume_training(
        self, device, stochastic=False, visual=False, depth_learning_rate=None, algorithm="bptt", schedule="constant"
    ):
        """Compare saved optimizer updates on one device."""
        import torch

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configuration = {
                "profile": "hover",
                "auto_reset": False,
                "task_version": "native-v2",
                "max_episode_steps": 32,
            }

            if visual:
                configuration.update(
                    profile="hover_visual",
                    scene=str(
                        Path(__file__).resolve().parents[3] / "newton/examples/assets/quadrotor/forest_reference.usda"
                    ),
                )

            def run(name, updates, resume=False, **overrides):
                torch.manual_seed(42)
                actor = PolicyQuadrotor.create(
                    features=(8,),
                    hidden=(8,),
                    device=device,
                    distribution="tanh_normal" if stochastic else "normal",
                    log_std_bounds=(-10, 2) if stochastic else None,
                    separate_std=stochastic,
                    depth={"channel": [2], "kernel_size": 3, "stride": 4, "padding": 1, "layer": [4]}
                    if visual
                    else None,
                    depth_shape=(1, 64, 64),
                    preserve_state_initialization=visual,
                )
                args = training_args(
                    lr_schedule=schedule,
                    lr_half_period_samples=8,
                    num_envs=2,
                    validation_envs=2,
                    device=device,
                    seed=42,
                    learning_rate=0.0001,
                    horizon=4,
                    eval_interval=2,
                    output=root / name,
                    checkpoint=root / name / "policy.pt",
                    updates=updates,
                    resume=resume,
                    stochastic=stochastic,
                    sum_rewards=stochastic,
                    discount=0.99 if stochastic else 1.0,
                    depth_learning_rate=depth_learning_rate,
                    algorithm=algorithm,
                    critic_hidden=(8,),
                    critic_iterations=2,
                    critic_batches=2,
                )
                for key, value in overrides.items():
                    setattr(args, key, value)
                trainer.train(args, actor, configuration)
                return torch.load(args.output / "training-state.pt", map_location="cpu", weights_only=True)

            complete = run("complete", 3)
            recomputed = run("checkpointed", 3, checkpoint_actor=True)
            if algorithm == "shac":
                offloaded = run("offloaded", 3, critic_buffer_device="cpu")
                for key, expected in complete["actor"].items():
                    torch.testing.assert_close(expected, offloaded["actor"][key], atol=0, rtol=0)
                for network in ("critic", "target"):
                    for key, expected in complete["shac"][network].items():
                        torch.testing.assert_close(expected, offloaded["shac"][network][key], atol=0, rtol=0)
                chunked = run("chunked", 3, critic_buffer_device="cpu", critic_microbatch_size=3)
                for key, expected in complete["actor"].items():
                    torch.testing.assert_close(expected, chunked["actor"][key], atol=2e-6, rtol=1e-5)
                for network in ("critic", "target"):
                    for key, expected in complete["shac"][network].items():
                        torch.testing.assert_close(expected, chunked["shac"][network][key], atol=2e-6, rtol=1e-5)
                for key, expected in complete["shac"]["optimizer"]["state"].items():
                    torch.testing.assert_close(
                        expected["step"], chunked["shac"]["optimizer"]["state"][key]["step"], atol=0, rtol=0
                    )
            for key in complete["actor"]:
                torch.testing.assert_close(complete["actor"][key], recomputed["actor"][key], atol=0, rtol=0)
            run("resumed", 2)
            with (root / "resumed/train.jsonl").open("a") as log:
                log.write('{"update": 3, "loss": 999}\n{"update":')
            resumed = run("resumed", 3, resume=True)
            self.assertEqual(resumed["update"], 3)
            if algorithm == "shac":
                for network in ("critic", "target"):
                    for key, expected in complete["shac"][network].items():
                        torch.testing.assert_close(expected, resumed["shac"][network][key], atol=0, rtol=0)
                        torch.testing.assert_close(expected, recomputed["shac"][network][key], atol=0, rtol=0)
                for key, expected in complete["shac"]["optimizer"]["state"].items():
                    for field, value in expected.items():
                        torch.testing.assert_close(
                            value, resumed["shac"]["optimizer"]["state"][key][field], atol=0, rtol=0
                        )
                self.assertGreater(resumed["metrics"][-1]["actor_bootstrap_mean"], 0)
                self.assertGreater(resumed["metrics"][-1]["critic_gradient_norm"], 0)
            for key in complete["actor"]:
                torch.testing.assert_close(complete["actor"][key], resumed["actor"][key], atol=0, rtol=0)
            for key, expected in complete["optimizer"]["state"].items():
                for field, value in expected.items():
                    torch.testing.assert_close(value, resumed["optimizer"]["state"][key][field], atol=0, rtol=0)
            torch.testing.assert_close(complete["environment_rng"], resumed["environment_rng"], atol=0, rtol=0)
            for expected, actual in zip(
                complete["environment_state"]["flight"], resumed["environment_state"]["flight"], strict=True
            ):
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertEqual(complete["environment_state"]["tensors"]["episode_steps"].tolist(), [12, 12])
            rows = [json.loads(line) for line in (root / "resumed/train.jsonl").read_text().splitlines()]
            self.assertEqual([row["update"] for row in rows], [1, 2, 3])
            restored = PolicyQuadrotor.load(root / "resumed/policy.pt")
            for key, value in resumed["actor"].items():
                torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)
            best = torch.load(root / "resumed/training-state.best.pt", map_location="cpu", weights_only=True)
            best_actor = PolicyQuadrotor.load(root / "resumed/policy.best.pt")
            self.assertEqual(
                best["metrics"][-1]["validation_reward"],
                max(row["validation_reward"] for row in resumed["metrics"] if "validation_reward" in row),
            )
            for key, value in best["actor"].items():
                torch.testing.assert_close(best_actor.state_dict()[key], value, atol=0, rtol=0)
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                run("resumed", 4, resume=True, horizon=5)
            with self.assertRaises(FileExistsError):
                run("resumed", 4)
            # Incomplete historical settings must not silently acquire new semantics.
            resumed["settings"].pop("reset_each_update")
            torch.save(resumed, root / "resumed/training-state.pt")
            with self.assertRaisesRegex(ValueError, "Resume settings"):
                run("resumed", 4, resume=True)
