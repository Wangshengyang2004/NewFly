# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Batched native flight tasks. Equations adapted from VisFly (MIT; see license)."""

from copy import deepcopy
from dataclasses import asdict

import warp as wp

from newton import ModelBuilder
from newton.quadrotor import Quadrotor
from newton.solvers import SolverQuadrotor

from .config import EnvironmentConfig, Profile, resolve_configuration
from .defaults import clip_state
from .tasks import hover


@wp.kernel(enable_backward=False)
def validate_commands(action: wp.array[wp.vec4], wind: wp.array[wp.vec3], invalid: wp.array[bool]):
    i = wp.tid()
    command = action[i]
    valid = wp.isfinite(command) and wp.isfinite(wind[i])
    for j in range(4):
        valid = valid and wp.abs(command[j]) <= 1.0
    invalid[i] = not valid


class EnvironmentQuadrotor:
    """Train and evaluate flight policies through native Newton dynamics and cameras.

    .. experimental::

    PyTorch is imported on construction.
    Each vehicle is an independent environment. Navigation imports static USD
    scene meshes for depth cameras and collision queries. Flight has no contact
    response; episode termination handles collisions.
    Camera pixels and contact events do not propagate pose derivatives.
    """

    Profile = Profile

    def __init__(
        self,
        num_envs: int = 32,
        *,
        configuration: EnvironmentConfig | dict | None = None,
        device: str = "cpu",
        requires_grad: bool = True,
        seed: int = 42,
        visuals: bool = False,
        visual_asset: str | None = None,
        **overrides,
    ):
        """Construct a batched task from one resolved configuration.

        Args:
            num_envs: Number of independent flights.
            configuration: Task and simulation settings; defaults to the frozen
                disturbance preset. See :class:`EnvironmentConfig` for fields.
            device: Warp and Torch device.
            requires_grad: Retain flight and task gradients.
            seed: Reset random generator seed.
            visuals: Include massless drone shapes for Newton viewers.
            visual_asset: Optional native USD display mesh; never included in sensors or collisions.
            **overrides: Explicit task settings passed through the configuration resolver.
        """
        import torch

        values = asdict(configuration) if isinstance(configuration, EnvironmentConfig) else dict(configuration or {})
        settings = resolve_configuration({**values, **overrides})
        delay_steps, control_dt = settings["delay_steps"], settings["control_dt"]
        action_type, integrator = settings["action_type"], settings["integrator"]
        scene_paths = settings["scenes"] or ([settings["scene"]] if settings["scene"] else [])
        collision_refine_steps = settings["collision_refine_steps"]
        config = Quadrotor.Config(**settings["config"])
        physics_dt = settings["physics_dt"]
        self.profile = Profile(settings["profile"])
        self.task_version = settings["task_version"]
        self.configuration = settings
        if num_envs < 1:
            raise ValueError("num_envs must be positive")
        self.num_envs = num_envs
        self.max_episode_steps = settings["max_episode_steps"]
        self.auto_reset = settings["auto_reset"]
        self.requires_grad = requires_grad
        self.collision_reset = settings["collision_reset"]
        self.navigation_exit_bounds = settings["navigation_exit_bounds"]
        self.state_limits = settings["state_limits"]
        self._generation = 0
        self._observation = None
        self._reward = None
        navigation = self.profile in (Profile.NAVIGATION, Profile.NAVIGATION_HIGH_RES)
        visual_hover = self.profile in (Profile.HOVER_VISUAL, Profile.HOVER_EGO_VISUAL)
        scene_required = navigation or visual_hover
        self.sensing = None
        self._bounds_collisions = None
        self.navigation = None
        builder = ModelBuilder()
        drone_visuals = None
        if visuals:
            from .visuals import DroneVisuals  # noqa: PLC0415

            drone_visuals = DroneVisuals(visual_asset)
        for index in range(num_envs):
            body = Quadrotor.add_to_builder(builder, config=config, delay_steps=delay_steps, label=f"quadrotor_{index}")
            if visuals:
                drone_visuals.add_to_body(builder, body, arm_length=config.arm_length, index=index)
        if visuals and not scene_required:
            builder.add_ground_plane()
        scene_geometry = None
        if scene_required:
            if not scene_paths:
                raise ValueError("Visual profiles require an explicit static scene path")
            from .scene import Scene, SceneSensors  # noqa: PLC0415

            scene_geometry = [Scene(path) for path in scene_paths]
            bounds = scene_geometry[0].bounds
            if any(
                not torch.allclose(torch.tensor(geometry.bounds), torch.tensor(bounds)) for geometry in scene_geometry
            ):
                raise ValueError("Batched scenes must share the same arena bounds")
            if len(scene_geometry) == 1:
                scene_geometry[0].add_to_builder(builder)
            elif visuals:
                raise ValueError("Select one scene for viewer playback")
            settings["bounds"] = bounds.tolist()
            if visuals:
                # Cut away the generated ceiling in the overview only. Sensors
                # retain the complete scene in their separate native model.
                for index, label in enumerate(builder.shape_label):
                    if label.endswith("/Ceiling"):
                        builder.shape_opacity[index] = 0.0
        self.model = builder.finalize(device=device)
        self.device = torch.device(str(self.model.device))
        self._invalid_commands = wp.empty(num_envs, dtype=bool, device=self.model.device)
        self.solver = SolverQuadrotor(
            self.model, physics_dt=physics_dt, control_dt=control_dt, action_type=action_type, integrator=integrator
        )
        self.generator = torch.Generator(device=self.device).manual_seed(seed)

        def vector(value):
            return torch.as_tensor(value, dtype=torch.float32, device=self.device)

        for name in ("target", "position_mean", "position_half", "velocity_half", "angular_velocity_half", "bounds"):
            setattr(self, name, vector(settings[name]))
        self.reset_states = settings["reset_states"]
        self.target_speed = settings["target_speed"]
        self.target_speed_sampling = settings["target_speed_sampling"]
        self.target_center = vector(settings["target_center"])
        if self.target_speed is not None:
            self.target = self.target.expand(num_envs, 3).clone()
        self.radius = settings["radius"]
        defaults = self.model.state()
        self._default_memory = tuple(
            wp.to_torch(value, requires_grad=False).clone()
            for value in (
                defaults.quadrotor.rotor_speed,
                defaults.quadrotor.angular_acceleration,
                defaults.quadrotor.history,
            )
        )
        self.wind = torch.zeros((num_envs, 3), device=self.device)
        self.flight = (torch.zeros((num_envs, 13), device=self.device), *self._default_memory)
        self.acceleration = torch.zeros((num_envs, 3), device=self.device)
        self.episode_steps = torch.zeros(num_envs, dtype=torch.int64, device=self.device)
        self.episode_returns = torch.zeros(num_envs, device=self.device)
        self.active = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.collided = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        if navigation:
            from .tasks.navigation import Navigation  # noqa: PLC0415

            self.navigation = Navigation(
                SceneSensors(
                    scene_geometry,
                    num_envs,
                    device=self.model.device,
                    high_resolution=self.profile == Profile.NAVIGATION_HIGH_RES,
                    resolution=(12, 16) if self.task_version == "field-v1" else None,
                ),
                num_envs,
                device=self.device,
                high_resolution=self.profile == self.Profile.NAVIGATION_HIGH_RES,
                refine_steps=collision_refine_steps,
                task_version=self.task_version,
            )
            self.sensing = self.navigation.sensing
        elif visual_hover:
            self.sensing = SceneSensors(
                scene_geometry, num_envs, device=self.model.device, high_resolution=False, resolution=(64, 64)
            )
        self.reset()

    @property
    def state(self):
        """Physical state [m, quaternion wxyz, m/s, rad/s], shape [num_envs, 13].

        Velocity here excludes wind; :meth:`get_observation` includes wind to
        account for the kinematic wind drift.
        """
        return self.flight[0]

    def reset(self, mask=None, *, state=None, seed: int | None = None):
        """Reset selected rows, including motors, previous acceleration and delay.

        Args:
            mask: Boolean tensor [num_envs]; None resets every row.
            state: Optional full-batch physical state in :attr:`state` order.
                Selected rows use this state instead of the random distribution.
            seed: Optional new reset generator seed.

        Returns:
            Observation dictionary containing the policy state tensor.
        """
        import torch

        if seed is not None:
            self.generator.manual_seed(seed)
        reset_all = mask is None
        if mask is None:
            mask = torch.ones(self.num_envs, device=self.device, dtype=torch.bool)
        elif mask.shape != (self.num_envs,) or mask.dtype != torch.bool or mask.device != self.device:
            raise ValueError("mask must be a boolean tensor [num_envs] on the environment device")
        if state is None:
            state = self._sample_state()
        else:
            if state.shape != (self.num_envs, 13) or state.dtype != torch.float32 or state.device != self.device:
                raise ValueError("state must be float32 [num_envs, 13] on the environment device")
            if not torch.isfinite(state).all() or not torch.allclose(
                state[:, 3:7].norm(dim=1), torch.ones_like(state[:, 3]), atol=1e-5
            ):
                raise ValueError("state must be finite with unit wxyz quaternions")
        state = torch.cat((state[:, :3], torch.nn.functional.normalize(state[:, 3:7], dim=1), state[:, 7:]), dim=1)
        self.flight = tuple(
            torch.where(mask[:, None], fresh, old)
            for fresh, old in zip((state, *self._default_memory), self.flight, strict=True)
        )
        self.episode_steps = torch.where(mask, 0, self.episode_steps)
        self.episode_returns = torch.where(mask, 0.0, self.episode_returns)
        self.acceleration = torch.where(mask[:, None], 0.0, self.acceleration)
        self.active = self.active | mask
        self.collided = self.collided & ~mask
        if self.target_speed is not None:
            low, high = self.target_speed
            sample = torch.rand(self.num_envs, generator=self.generator, device=self.device)
            speed = (
                low + sample * (high - low)
                if self.target_speed_sampling == "uniform"
                else (low**2 + sample * (high**2 - low**2)).sqrt()
            )
            direction = torch.nn.functional.normalize(self.target_center - state[:, :3], dim=1)
            self.target = torch.where(mask[:, None], direction * speed[:, None], self.target)
        if self.navigation is not None:
            self.navigation.reset(self.state, self.wind, mask, self.generator)
        memory = self.navigation.memory() if self.navigation is not None else None
        observation = self._compute_observation(reset_mask=None if reset_all else mask)
        reward = self._compute_reward()
        if memory is not None:
            # Reward initialization must not consume the first transition's distance history.
            self.navigation.previous_distance = memory[1]
            self.navigation.retain(memory, mask)
        if self._observation is not None:
            observation = {
                name: self._select(mask, value, self._observation[name]) for name, value in observation.items()
            }
            reward = self._select(mask, reward, self._reward)
        self._observation, self._reward = observation, reward
        return self.get_observation()

    def _sample_state(self):
        """Draw independent reset states, including Euler orientation ranges."""
        import torch

        state = torch.zeros_like(self.state)
        state[:, 3] = 1
        if self.reset_states is None:
            for start, mean, half in (
                (0, self.position_mean, self.position_half),
                (7, 0, self.velocity_half),
                (10, 0, self.angular_velocity_half),
            ):
                state[:, start : start + 3] = (
                    mean + (2 * torch.rand((self.num_envs, 3), generator=self.generator, device=self.device) - 1) * half
                )
            return state
        indices = torch.randint(len(self.reset_states), (self.num_envs,), generator=self.generator, device=self.device)
        sampled = {}
        for name in ("position", "orientation", "velocity", "angular_velocity"):
            mean = torch.tensor([item[name]["mean"] for item in self.reset_states], device=self.device)[indices]
            half = torch.tensor([item[name]["half"] for item in self.reset_states], device=self.device)[indices]
            sampled[name] = mean + (2 * torch.rand(mean.shape, generator=self.generator, device=self.device) - 1) * half
        state[:, :3], state[:, 7:10], state[:, 10:] = (
            sampled["position"],
            sampled["velocity"],
            sampled["angular_velocity"],
        )
        roll, pitch, yaw = (sampled["orientation"] * 0.5).unbind(dim=1)
        cr, sr, cp, sp, cy, sy = roll.cos(), roll.sin(), pitch.cos(), pitch.sin(), yaw.cos(), yaw.sin()
        state[:, 3:7] = torch.stack(
            (
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ),
            dim=1,
        )
        return state

    @property
    def flight(self):
        """Complete tensor flight state; assignment invalidates sensor observations."""
        return self._flight

    @flight.setter
    def flight(self, value):
        self._flight = Quadrotor.FlightState(*value)
        self._generation += 1

    def _compute_observation(self, *, reset_mask=None):
        if self.navigation is not None:
            return self.navigation.observation(
                self.state, self.wind, self.target, self._generation, reset_mask=reset_mask
            )
        observation = hover.observation(self.state, self.wind, self.target, self.profile)
        if self.profile in (Profile.HOVER_VISUAL, Profile.HOVER_EGO_VISUAL):
            import torch

            depth = self.sensing.depth_image(self.state)
            observation["depth"] = torch.where(depth == 0, 10.0, depth).div(10).clamp(max=1)
        return observation

    def _compute_reward(self):
        if self.navigation is not None:
            return self.navigation.reward(self.state, self.wind, self.acceleration, self.target, self.flight[3])
        return hover.reward(self.state, self.wind, self.target, self.profile)

    def get_observation(self):
        """Read cached observations without changing task memory."""
        return self._observation

    def get_reward(self):
        """Read cached rewards without changing task memory."""
        return self._reward

    def _validate_commands_slow(self, action, wind):
        """Diagnose invalid commands without adding synchronization to valid steps."""
        import torch

        for value, width, name in ((action, 4, "action"), (wind, 3, "wind")):
            if value.shape != (self.num_envs, width) or value.dtype != torch.float32 or value.device != self.device:
                raise ValueError(f"{name} must be float32 [num_envs, {width}] on the environment device")
            if not torch.isfinite(value).all():
                raise ValueError(f"{name} must be finite")
        if bool((action.abs() > 1).any()):
            raise ValueError("action must be normalized to [-1, 1]")

    def _validate_commands(self, action, wind):
        import torch

        if any(
            value.shape != (self.num_envs, width) or value.dtype != torch.float32 or value.device != self.device
            for value, width in ((action, 4), (wind, 3))
        ):
            self._validate_commands_slow(action, wind)
            return
        wp.launch(
            validate_commands,
            self.num_envs,
            inputs=[
                wp.from_torch(action.detach().contiguous(), dtype=wp.vec4),
                wp.from_torch(wind.detach().contiguous(), dtype=wp.vec3),
            ],
            outputs=[self._invalid_commands],
            device=self.model.device,
        )
        if bool(wp.to_torch(self._invalid_commands, requires_grad=False).any()):
            self._validate_commands_slow(action, wind)

    def step(self, action, *, wind=None, active=None):
        """Advance the policy period and return a batched five-value transition.

        Args:
            action: Float32 normalized command tensor [num_envs, 4] in [-1, 1].
            active: Optional boolean mask; inactive rows preserve all flight and task memory.
            wind: Optional float32 world drift [m/s], shape [num_envs, 3].
                Omitted wind retains the previously supplied value.

        Returns:
            Observation, reward, terminated, truncated, and info dictionary.
            Reward and terminal observations precede automatic resets. ``info``
            contains full-batch ``terminal_observation``, ``terminal_mask``,
            ``episode_return`` and ``episode_length`` tensors; the mask identifies
            valid terminal rows. Returned observations follow any automatic reset.
            Termination covers bounding-box collision, escape and nonfinite state;
            truncation independently marks the time limit.
        """
        import torch

        self._validate_commands(action, self.wind if wind is None else wind)
        masked = active is not None or not self.auto_reset
        if active is None:
            active = self.active if not self.auto_reset else torch.ones_like(self.active)
        elif active.shape != (self.num_envs,) or active.dtype != torch.bool or active.device != self.device:
            raise ValueError("active must be a boolean tensor [num_envs] on the environment device")
        previous_flight = self.flight
        previous_acceleration = self.acceleration
        previous_observation = self._observation
        task_memory = self.navigation.memory() if masked and self.navigation is not None else None
        if wind is not None:
            self.wind = self._select(active, wind, self.wind) if masked else wind
        with torch.set_grad_enabled(self.requires_grad and torch.is_grad_enabled()):
            result = Quadrotor.step_torch(self.solver, self.flight, action, self.wind)
            self.flight, self.acceleration = result[:4], result[4]
            clipped = clip_state(self.state, self.state_limits)
            self.flight = (clipped, *self.flight[1:])
            if masked:
                self.flight = tuple(
                    self._select(active, new, old) for new, old in zip(self.flight, previous_flight, strict=True)
                )
                self.acceleration = self._select(active, self.acceleration, previous_acceleration)
            self.episode_steps = self.episode_steps + active
            observation = self._compute_observation()
            reward = self._compute_reward()
            if task_memory is not None:
                self.navigation.retain(task_memory, active)
            if masked:
                observation = {
                    name: self._select(active, value, previous_observation[name]) for name, value in observation.items()
                }
            if masked:
                reward = torch.where(active, reward, 0)
            self._observation, self._reward = observation, reward
            self.episode_returns = self.episode_returns + reward.detach()
            position = self.state[:, :3].detach()
            distances = torch.cat((position - self.bounds[0], self.bounds[1] - position), dim=1)
            escaped = (distances < 0).any(dim=1)
            if self.sensing is not None:
                collision = self.sensing.swept_collisions(previous_flight[0][:, :3], position, self.radius)
            else:
                if self._bounds_collisions is None:
                    from .collision import SceneCollisions  # noqa: PLC0415

                    self._bounds_collisions = SceneCollisions.from_bounds(
                        self.bounds.cpu().numpy(), self.num_envs, radius=self.radius, device=self.model.device
                    )
                collision = self._bounds_collisions.detect(previous_flight[0][:, :3], position, self.radius)
            if self.navigation is not None:
                x_limit = 56 if self.profile == self.Profile.NAVIGATION_HIGH_RES else 59
                y_limit = 30 if self.profile == self.Profile.NAVIGATION_HIGH_RES else 29
                x_min = 0 if self.profile == self.Profile.NAVIGATION_HIGH_RES else 1
                y_min = -y_limit
                if self.navigation_exit_bounds is not None:
                    (x_min, y_min), (x_limit, y_limit) = self.navigation_exit_bounds
                success = (
                    (position[:, 0] < x_min)
                    | (position[:, 0] >= x_limit)
                    | (position[:, 1] > y_limit)
                    | (position[:, 1] <= y_min)
                )
            else:
                success = torch.zeros_like(collision)
            goal_reached = position[:, 0] >= x_limit if self.navigation is not None else torch.zeros_like(collision)
            invalid = ~torch.isfinite(self.state.detach()).all(dim=1)
            collision = collision & active
            self.collided = self.collided | collision
            terminated = (collision & self.collision_reset) | escaped | success | invalid
            terminated = terminated & active
            truncated = (self.episode_steps >= self.max_episode_steps) & active
            done = terminated | truncated
            info = {
                "success": goal_reached & active,
                "boundary_exit": success & active,
                "goal_reached": goal_reached & active,
                "clean_goal": goal_reached & ~self.collided & active,
                "escaped": (escaped | (success & ~goal_reached)) & active,
                "invalid": invalid & active,
                "active": active,
                "collision": collision,
                "terminal_state": self.state,
                "terminal_observation": observation,
                "terminal_mask": done,
                "episode_return": self.episode_returns,
                "episode_length": self.episode_steps,
            }
            self.active = self.active & ~done
            if self.auto_reset and bool(done.any()):
                observation = self.reset(done)
        return observation, reward, terminated, truncated, info

    @staticmethod
    def _select(mask, new, old):
        import torch

        return torch.where(mask.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)

    def detach(self):
        """Truncate the training graph while preserving all numeric flight memory."""
        self.flight = tuple(value.detach() for value in self.flight)
        self.wind = self.wind.detach()
        self.acceleration = self.acceleration.detach()
        if self.navigation is not None:
            self.navigation.detach()
        if self._observation is not None:
            self._observation = {name: value.detach() for name, value in self._observation.items()}
        if self._reward is not None:
            self._reward = self._reward.detach()

    def state_dict(self):
        """Snapshot a detached flight, task memory and reset RNG for exact recovery."""
        return {
            "configuration": deepcopy(self.configuration),
            "flight": tuple(value.detach().clone() for value in self.flight),
            "tensors": {
                name: getattr(self, name).detach().clone()
                for name in ("wind", "acceleration", "target", "episode_steps", "episode_returns", "active", "collided")
            },
            "navigation": tuple(value.detach().clone() for value in self.navigation.memory())
            if self.navigation is not None
            else None,
            "observation": {name: value.detach().clone() for name, value in self._observation.items()},
            "reward": self._reward.detach().clone(),
            "generator": self.generator.get_state().clone(),
        }

    def load_state_dict(self, saved):
        """Restore a snapshot into an environment with the same configuration and batch."""
        if saved["configuration"] != self.configuration:
            raise ValueError("Environment snapshot configuration differs")

        def restore(value, reference):
            if value.shape != reference.shape or value.dtype != reference.dtype:
                raise ValueError("Environment snapshot tensor shape or dtype differs")
            return value.detach().to(self.device).clone()

        flight = tuple(restore(value, reference) for value, reference in zip(saved["flight"], self.flight, strict=True))
        tensors = {name: restore(value, getattr(self, name)) for name, value in saved["tensors"].items()}
        observation = {
            name: restore(saved["observation"][name], reference) for name, reference in self._observation.items()
        }
        reward = restore(saved["reward"], self._reward)
        memory = None
        if self.navigation is not None:
            memory = tuple(
                restore(value, reference)
                for value, reference in zip(saved["navigation"], self.navigation.memory(), strict=True)
            )
        self.flight = flight
        for name, value in tensors.items():
            setattr(self, name, value)
        self._observation, self._reward = observation, reward
        self.generator.set_state(saved["generator"].cpu())
        if memory is not None:
            self.navigation.restore(memory, depth=observation["depth"])

    def render(self, viewer, time: float):
        """Log current flight poses through a Newton viewer.

        Args:
            viewer: Initialized viewer with this environment's model set.
            time: Frame time [s].
        """
        state = Quadrotor.state_from_torch(self.model, self.flight)
        viewer.begin_frame(time)
        viewer.log_state(state)
        viewer.end_frame()
