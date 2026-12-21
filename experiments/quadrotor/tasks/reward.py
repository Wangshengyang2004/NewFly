# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Fused navigation reward equations and their optional Torch gradient adapter."""

from contextlib import nullcontext
from functools import cache

import warp as wp


@wp.func
def remap_point(position: wp.vec3, point: wp.vec3, velocity: wp.vec3):
    vector = point - position
    distance = wp.length(vector) + 1.0e-6
    unit = vector / distance
    velocity_unit = velocity / (wp.length(velocity) + 1.0e-6)
    projection = wp.dot(unit, velocity_unit)
    vertical = unit - projection * velocity_unit
    vertical = vertical / (wp.length(vertical) + 1.0e-6)
    angle = wp.acos(projection)
    factor = wp.pow(1.0 - (wp.clamp(distance, 0.3, 2.0) - 0.3) / 1.7, 2.0)
    increase = (wp.pi / 2.0 - angle) * 0.9 * (1.0 - wp.exp(-3.0 * factor))
    if angle < wp.pi / 2.0 and distance < 2.0:
        angle = wp.min(angle + increase, wp.pi / 2.0)
    return position + (wp.cos(angle) * velocity_unit + wp.sin(angle) * vertical) * distance


@wp.kernel(enable_backward=False)
def sample_obstacles(
    meshes: wp.array[wp.uint64],
    refine_steps: int,
    state: wp.array2d[float],
    wind: wp.array[wp.vec3],
    radius: wp.array[float],
    previous_distance: wp.array[float],
    points: wp.array2d[wp.vec3],
    approach: wp.array2d[float],
    next_distance: wp.array[float],
    collision_distance: wp.array[float],
):
    i = wp.tid()
    mesh = meshes[i % meshes.shape[0]]
    position = wp.vec3(state[i, 0], state[i, 1], state[i, 2])
    velocity = wp.vec3(state[i, 7], state[i, 8], state[i, 9]) + wind[i]
    samples = wp.max(refine_steps, 1)
    previous = previous_distance[i]
    for j in range(samples):
        dt = float(j) * (0.03 / float(samples))
        sample = position + velocity * dt
        point = sample + wp.vec3(1000.0, 0.0, 0.0)
        query = wp.mesh_query_point_no_sign(mesh, sample, 1000.0)
        if query.result:
            point = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        if j == 0:
            collision_distance[i] = wp.length(point - sample)
        if refine_steps > 0:
            point = remap_point(sample, point, velocity)
        distance = wp.length(point - sample)
        clearance = distance - radius[i]
        if refine_steps > 0:
            approach[i, j] = wp.max((previous - clearance) * 33.0 * 5.0, 0.0)
        else:
            approach[i, j] = wp.max((previous - distance) * 33.0, 0.0)
        points[i, j] = point
        previous = clearance
        if j == samples - 1:
            # The reference carries raw distance, rather than clearance, between steps.
            next_distance[i] = distance


@wp.func
def obstacle_penalty(position: wp.vec3, velocity: wp.vec3, point: wp.vec3, radius: float, approach: float, dt: float):
    clearance = wp.length(point - (position + velocity * dt)) - radius
    weight = wp.pow(wp.max(3.0 - clearance, 0.0) / 3.0, 2.0)
    distance_reward = 7.5 * wp.log(1.0 + wp.exp(-32.0 * clearance)) * approach * -0.03
    return distance_reward - 0.03 * 0.5 * approach * weight


@wp.kernel
def navigation_reward(
    state: wp.array2d[float],
    wind: wp.array[wp.vec3],
    acceleration: wp.array[wp.vec3],
    ema: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
    radius: wp.array[float],
    points: wp.array2d[wp.vec3],
    approach: wp.array2d[float],
    reward: wp.array[float],
):
    i = wp.tid()
    velocity = wp.vec3(state[i, 7], state[i, 8], state[i, 9]) + wind[i]
    error = wp.length(ema[i] - target[i]) - 1.0
    smooth_l1 = wp.abs(error) - 0.5
    if wp.abs(error) < 1.0:
        smooth_l1 = 0.5 * error * error
    velocity_reward = -0.03 * smooth_l1
    rate_reward = -0.01 * wp.length(wp.vec3(state[i, 10], state[i, 11], state[i, 12]))
    acceleration_reward = -0.003 * wp.pow(wp.length(acceleration[i]), 1.3)
    w, x, y, z = state[i, 3], state[i, 4], state[i, 5], state[i, 6]
    direction = wp.vec3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y))
    speed = wp.length(velocity)
    alignment_reward = wp.dot(velocity / (speed + 1.0e-6), direction) * speed * 0.004
    position = wp.vec3(state[i, 0], state[i, 1], state[i, 2])
    collision_reward = float(0.0)
    samples = points.shape[1]
    for j in range(samples):
        collision_reward += obstacle_penalty(
            position, velocity, points[i, j], radius[i], approach[i, j], float(j) * (0.03 / float(samples))
        )
    reward[i] = (
        0.1 + velocity_reward + rate_reward + acceleration_reward + alignment_reward + collision_reward / float(samples)
    )


@cache
def _reward_function():
    """Create the autograd adapter once, keeping Torch optional at import time."""
    import torch

    class NavigationReward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, mesh, refine_steps, record, *inputs):
            values = tuple(value.detach().contiguous() for value in inputs)
            kinds = (wp.float32, wp.vec3, wp.vec3, wp.vec3, wp.vec3, wp.float32, wp.float32)
            arrays = tuple(
                wp.from_torch(value, dtype=kind, requires_grad=record)
                for value, kind in zip(values, kinds, strict=True)
            )
            state, wind, acceleration, ema, target, radius, previous = arrays
            count, device = state.shape[0], state.device
            points = wp.empty((count, max(refine_steps, 1)), dtype=wp.vec3, device=device)
            approach = wp.empty(points.shape, dtype=float, device=device)
            next_distance = wp.empty(count, dtype=float, device=device)
            collision_distance = wp.empty(count, dtype=float, device=device)
            reward = wp.empty(count, dtype=float, device=device, requires_grad=record)
            # Geometry, approach speed and inter-step distance memory are deliberately detached.
            wp.launch(
                sample_obstacles,
                count,
                inputs=[mesh, refine_steps, state, wind, radius, previous],
                outputs=[points, approach, next_distance, collision_distance],
                device=device,
            )
            with wp.Tape() if record else nullcontext() as tape:
                wp.launch(
                    navigation_reward,
                    count,
                    inputs=[state, wind, acceleration, ema, target, radius, points, approach],
                    outputs=[reward],
                    device=device,
                )
            ctx.tape, ctx.arrays, ctx.values, ctx.reward = tape, arrays, values, reward
            result = wp.to_torch(reward, requires_grad=False)
            distance = wp.to_torch(next_distance, requires_grad=False)
            collision = wp.to_torch(collision_distance, requires_grad=False)
            ctx.mark_non_differentiable(distance, collision)
            ctx.set_materialize_grads(False)
            return result, distance, collision

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_reward, grad_distance, grad_collision):
            if grad_reward is None:
                return (None,) * len(ctx.needs_input_grad)
            ctx.tape.zero()
            ctx.tape.backward(grads={ctx.reward: wp.from_torch(grad_reward.contiguous())})
            gradients = tuple(
                wp.to_torch(array.grad, requires_grad=False).clone() if needed else None
                for array, needed in zip(ctx.arrays[:-1], ctx.needs_input_grad[3:-1], strict=True)
            )
            return None, None, None, *gradients, None

    return NavigationReward


def reward_navigation(mesh, refine_steps, state, wind, acceleration, ema, target, radius, previous_distance):
    """Return reward, next distance memory, and collision distance from explicit inputs."""
    import torch

    inputs = (state, wind, acceleration, ema, target.expand(state.shape[0], 3).contiguous(), radius, previous_distance)
    record = torch.is_grad_enabled() and any(value.requires_grad for value in inputs[:-1])
    return _reward_function().apply(mesh, refine_steps, record, *inputs)
