# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Flight observations and sequential rollouts without hidden mutable state."""

from typing import Any

import warp as wp

from ..sim import State, eval_ik
from .model import Parameters


@wp.kernel
def initialize(initial: wp.array2d[float], pose: wp.array[wp.transform], twist: wp.array[wp.spatial_vector]):
    i = wp.tid()
    q = wp.normalize(wp.quat(initial[i, 4], initial[i, 5], initial[i, 6], initial[i, 3]))
    pose[i] = wp.transform(wp.vec3(initial[i, 0], initial[i, 1], initial[i, 2]), q)
    w = wp.vec3(initial[i, 10], initial[i, 11], initial[i, 12])
    twist[i] = wp.spatial_vector(wp.vec3(initial[i, 7], initial[i, 8], initial[i, 9]), wp.quat_rotate(q, w))


@wp.kernel
def observe(pose: wp.array[wp.transform], twist: wp.array[wp.spatial_vector], output: wp.array3d[float], step: int):
    i = wp.tid()
    pos = wp.transform_get_translation(pose[i])
    q = wp.transform_get_rotation(pose[i])
    v = wp.spatial_top(twist[i])
    w = wp.quat_rotate_inv(q, wp.spatial_bottom(twist[i]))
    for j in range(3):
        output[step, i, j] = pos[j]
        output[step, i, 7 + j] = v[j]
        output[step, i, 10 + j] = w[j]
    output[step, i, 3] = q[3]
    output[step, i, 4] = q[0]
    output[step, i, 5] = q[1]
    output[step, i, 6] = q[2]


@wp.kernel
def select_input(
    actions: wp.array3d[float], winds: wp.array3d[float], step: int, action: wp.array[wp.vec4], wind: wp.array[wp.vec3]
):
    i = wp.tid()
    action[i] = wp.vec4(actions[step, i, 0], actions[step, i, 1], actions[step, i, 2], actions[step, i, 3])
    wind[i] = wp.vec3(winds[step, i, 0], winds[step, i, 1], winds[step, i, 2])


def rollout(
    solver, initial: State, actions: wp.array3d[float], *, wind: "wp.array3d[float] | None" = None, parameters=None
):
    """Return observation trajectory and final native state for a batch of commands."""
    model = solver.model
    if actions.ndim != 3 or actions.shape[1:] != (model.body_count, 4):
        raise ValueError("actions must have shape [steps, body_count, 4]")
    if actions.device != model.device or actions.dtype != wp.float32:
        raise ValueError("actions must be float32 on the model device")
    steps = actions.shape[0]
    if wind is None:
        wind = wp.zeros((steps, model.body_count, 3), device=model.device)
    if wind.shape != (steps, model.body_count, 3) or wind.device != model.device or wind.dtype != wp.float32:
        raise ValueError("wind must be float32 [steps, body_count, 3] on the model device")
    grad = initial.requires_grad or actions.requires_grad or wind.requires_grad or model.requires_grad
    if parameters is not None:
        grad = grad or any(getattr(parameters, name).requires_grad for name in Parameters.vars)
    output = wp.empty((steps + 1, model.body_count, 13), device=model.device, requires_grad=grad)
    wp.launch(
        observe, model.body_count, inputs=[initial.body_q, initial.body_qd], outputs=[output, 0], device=model.device
    )
    state = initial
    for step in range(steps):
        control = model.control(requires_grad=grad)
        wp.launch(
            select_input,
            model.body_count,
            inputs=[actions, wind, step],
            outputs=[control.quadrotor.action, control.quadrotor.wind],
            device=model.device,
        )
        target = model.state(requires_grad=grad)
        solver.step(state, target, control, None, solver.control_dt, parameters=parameters)
        wp.launch(
            observe,
            model.body_count,
            inputs=[target.body_q, target.body_qd],
            outputs=[output, step + 1],
            device=model.device,
        )
        state = target
    return output, state


@wp.kernel
def reset_rows(mask: wp.array[bool], current: wp.array[Any], defaults: wp.array[Any], output: wp.array[Any]):
    i = wp.tid()
    if mask[i]:
        output[i] = defaults[i]
    else:
        output[i] = current[i]


def reset(model, state, mask):
    """Reset selected vehicle rows and all their hidden history into a fresh state."""

    if mask.dtype != wp.bool or mask.shape != (model.body_count,) or mask.device != model.device:
        raise ValueError("mask must be a boolean [body_count] array on the model device")
    defaults = model.state()
    output = model.state(requires_grad=state.requires_grad)
    pairs = [
        (getattr(state, name), getattr(defaults, name), getattr(output, name))
        for name in ("body_q", "body_qd", "body_f")
    ]
    pairs += [
        (getattr(state.quadrotor, name), getattr(defaults.quadrotor, name), getattr(output.quadrotor, name))
        for name in ("rotor_speed", "thrust", "angular_acceleration", "acceleration", "desired_thrust", "history")
    ]
    for current, default, target in pairs:
        wp.launch(reset_rows, model.body_count, inputs=[mask, current, default], outputs=[target], device=model.device)
    eval_ik(model, output, output.joint_q, output.joint_qd)
    return output
