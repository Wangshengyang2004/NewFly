# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Native heading-relative policy features and velocity observation memory."""

from contextlib import nullcontext
from functools import cache

import warp as wp


@wp.func
def heading(value: wp.vec3, cosine: float, sine: float):
    return wp.vec3(cosine * value[0] + sine * value[1], -sine * value[0] + cosine * value[1], value[2])


@wp.kernel
def state_observation(
    fixed_ema: bool,
    state: wp.array2d[float],
    wind: wp.array[wp.vec3],
    ema: wp.array[wp.vec3],
    target: wp.array[wp.vec3],
    features: wp.array2d[float],
    next_ema: wp.array[wp.vec3],
):
    i = wp.tid()
    velocity = wp.vec3(state[i, 7], state[i, 8], state[i, 9]) + wind[i]
    average = ema[i]
    if not fixed_ema:
        average = (2.0 / 31.0) * velocity + (29.0 / 31.0) * average
    next_ema[i] = average
    w, x, y, z = state[i, 3], state[i, 4], state[i, 5], state[i, 6]
    yaw = wp.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    cosine, sine = wp.cos(yaw), wp.sin(yaw)
    target_heading = heading(target[i], cosine, sine) / 10.0
    velocity_heading = heading(velocity, cosine, sine) / 10.0
    for j in range(3):
        features[i, j] = target_heading[j]
        features[i, j + 7] = velocity_heading[j]
        features[i, j + 10] = state[i, j + 10] / 10.0
    for j in range(4):
        features[i, j + 3] = state[i, j + 3]


@cache
def _observation_function():
    """Create the optional Torch adapter once for all navigation instances."""
    import torch

    class StateObservation(torch.autograd.Function):
        @staticmethod
        def forward(ctx, fixed_ema, record, *inputs):
            values = tuple(value.detach().contiguous() for value in inputs)
            arrays = tuple(
                wp.from_torch(value, dtype=kind, requires_grad=record and index < 3)
                for index, (value, kind) in enumerate(zip(values, (wp.float32, wp.vec3, wp.vec3, wp.vec3), strict=True))
            )
            count, device = arrays[0].shape[0], arrays[0].device
            features = wp.empty((count, 13), dtype=float, device=device, requires_grad=record)
            ema = wp.empty(count, dtype=wp.vec3, device=device, requires_grad=record)
            with wp.Tape() if record else nullcontext() as tape:
                wp.launch(state_observation, count, inputs=[fixed_ema, *arrays], outputs=[features, ema], device=device)
            ctx.tape, ctx.arrays, ctx.values, ctx.outputs = tape, arrays, values, (features, ema)
            ctx.set_materialize_grads(False)
            return wp.to_torch(features, requires_grad=False), wp.to_torch(ema, requires_grad=False)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_features, grad_ema):
            seeds = {}
            if grad_features is not None:
                # Target-heading features are detached, including their dependence on yaw.
                grad_features = grad_features.contiguous().clone()
                grad_features[:, :3] = 0
                seeds[ctx.outputs[0]] = wp.from_torch(grad_features)
            if grad_ema is not None:
                seeds[ctx.outputs[1]] = wp.from_torch(grad_ema.contiguous(), dtype=wp.vec3)
            ctx.tape.zero()
            ctx.tape.backward(grads=seeds)
            gradients = tuple(
                wp.to_torch(array.grad, requires_grad=False).clone()
                if needed and (index != 2 or grad_ema is not None)
                else None
                for index, (array, needed) in enumerate(zip(ctx.arrays[:3], ctx.needs_input_grad[2:5], strict=True))
            )
            return None, None, *gradients, None

    return StateObservation


def observation_navigation(state, wind, ema, target, *, fixed_ema):
    """Return policy features and next EMA without modifying task memory."""
    import torch

    inputs = (state, wind, ema.detach() if fixed_ema else ema, target.detach().expand(state.shape[0], 3).contiguous())
    record = torch.is_grad_enabled() and any(value.requires_grad for value in inputs[:3])
    features, next_ema = _observation_function().apply(fixed_ema, record, *inputs)
    if not any(value.requires_grad for value in inputs[:2]):
        features = features.detach()
    return features, ema if fixed_ema else next_ema
