# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Depth-camera and task equations for native navigation profiles."""

from .observation import observation_navigation
from .reward import reward_navigation


class Navigation:
    """Keep camera observations and collision reward memory outside flight kernels."""

    def __init__(self, sensing, count, *, device, high_resolution, refine_steps=0, task_version="native-v2"):
        import torch

        self.high_resolution = high_resolution
        self.refine_steps = refine_steps
        self.task_version = task_version
        self.sensing = sensing
        self.ema = torch.zeros((count, 3), device=device)
        self.previous_distance = torch.zeros(count, device=device)
        self.radius = torch.zeros(count, device=device)
        self._cached_state = None
        self._cached_depth = None
        self._collision_state = None
        self._collision_distance = None

    def collision_points(self, positions):
        """Return geometric collision points without applying reward transforms."""
        return self.sensing.collision_points(positions)

    def collision_distance(self, state):
        """Reuse sampled geometry when available, including with custom rewards."""
        if self._collision_state is not state:
            position = state[:, :3].detach()
            self._collision_distance = (self.collision_points(state[:, :3]) - position).norm(dim=1)
            self._collision_state = state
        return self._collision_distance

    def reset(self, state, wind, mask, generator):
        import torch

        velocity = state[:, 7:10] + wind
        self.ema = torch.where(mask[:, None], velocity.detach(), self.ema)
        distance = (self.collision_points(state[:, :3]) - state[:, :3]).norm(dim=1)
        self.previous_distance = torch.where(mask, distance.detach(), self.previous_distance)
        radius = 0.1 + torch.rand(state.shape[0], device=state.device, generator=generator) * 0.2
        self.radius = torch.where(mask, radius, self.radius)

    def observation(self, state, wind, target, generation, *, reset_mask=None):
        import torch
        from torch.nn import functional as F

        features, ema = observation_navigation(state, wind, self.ema, target, fixed_ema=self.high_resolution)
        if not self.high_resolution:
            self.ema = ema
        if self._cached_state != generation:
            indices = None
            if reset_mask is not None and self._cached_depth is not None:
                indices = reset_mask.nonzero(as_tuple=True)[0]
                if indices.numel() == state.shape[0]:
                    indices = None
            if indices is None or indices.numel():
                raw = self.sensing.depth_image(state, indices=indices)
                # Retained observations must not alias reusable sensor images.
                raw = torch.where(raw == 0, 20.0, raw)
                if self.high_resolution:
                    raw = F.max_pool2d(raw, kernel_size=10, stride=10)
                transformed = 1 / (1 + raw.clamp(0.1, 24) / 3)
                depth = transformed if self.task_version == "field-v1" else F.max_pool2d(transformed, 4, 4)
                self._cached_depth = depth if indices is None else self._cached_depth.index_copy(0, indices, depth)
            self._cached_state = generation
        return {"state": features, "depth": self._cached_depth}

    def reward(self, state, wind, acceleration, target, history):
        if self.task_version == "field-v1":
            from .field_reward import reward_field  # noqa: PLC0415

            points = self.collision_points(state[:, :3])
            self._collision_distance = (points - state[:, :3].detach()).norm(dim=1)
            self._collision_state = state
            return reward_field(state, wind, acceleration, target, points, history)
        reward, self.previous_distance, self._collision_distance = reward_navigation(
            self.sensing.mesh_ids,
            self.refine_steps,
            state,
            wind,
            acceleration,
            self.ema,
            target,
            self.radius,
            self.previous_distance,
        )
        self._collision_state = state
        return reward

    def memory(self):
        """Return complete recurrent task memory for selective updates."""
        return self.ema, self.previous_distance, self.radius

    def restore(self, memory, *, depth):
        """Restore detached task memory and invalidate geometry query caches."""
        self.ema, self.previous_distance, self.radius = memory
        self._cached_state = None
        self._cached_depth = depth
        self._collision_state = None
        self._collision_distance = None

    def retain(self, previous, active):
        """Keep task memory unchanged for rows that did not advance."""
        import torch

        self.ema, self.previous_distance, self.radius = tuple(
            torch.where(active.reshape((-1,) + (1,) * (new.ndim - 1)), new, old)
            for new, old in zip(self.memory(), previous, strict=True)
        )

    def detach(self):
        self.ema = self.ema.detach()
        self.previous_distance = self.previous_distance.detach()
        self._collision_state = None
        self._collision_distance = None
