# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Readable flight equations adapted from the MIT-licensed VisFly reference."""

from typing import Any

import warp as wp

from .model import Parameters


@wp.kernel
def delay_commands(
    action: wp.array[wp.vec4],
    history_in: wp.array[Any],
    delays: wp.array[int],
    history_out: wp.array[Any],
    delayed: wp.array[wp.vec4],
):
    i = wp.tid()
    h = history_in[i] * 0.0
    command = action[i]
    count = delays[i]
    if count > 0:
        command = wp.vec4(history_in[i][0], history_in[i][1], history_in[i][2], history_in[i][3])
        for j in range(4 * (count - 1)):
            h[j] = history_in[i][j + 4]
        for j in range(4):
            h[4 * (count - 1) + j] = action[i][j]
    history_out[i] = h
    delayed[i] = command


@wp.kernel
def compute_control(
    p: Parameters,
    mode: int,
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
    previous_acc: wp.array[wp.vec3],
    action: wp.array[wp.vec4],
    desired: wp.array[wp.vec4],
):
    i = wp.tid()
    a = action[i]
    q = wp.transform_get_rotation(pose[i])
    v = wp.spatial_top(twist[i])
    w = wp.quat_rotate_inv(q, wp.spatial_bottom(twist[i]))
    inertia = p.inertia[i]
    thrust = wp.vec4()
    if mode == 0:
        thrust = p.mass[i] * (wp.vec4(p.action_thrust[i][0]) + p.action_thrust[i][1] * a)
    else:
        gross = p.mass[i] * (p.action_bodyrate[i][0] + p.action_bodyrate[i][1] * a[0])
        torque = inertia * (p.rate_p[i] * (p.max_rate[i] * wp.vec3(a[1], a[2], a[3]) - w))
        torque = torque + wp.cross(w, inertia * w) - p.rate_d[i] * previous_acc[i]
        if mode >= 2:
            yaw = wp.atan2(2.0 * (q[3] * q[2] + q[0] * q[1]), 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2]))
            target_yaw = yaw
            yaw_gain = p.velocity_d[i]
            acceleration = p.velocity_p[i] * (p.max_speed[i] * wp.vec3(a[1], a[2], a[3]) - v)
            if wp.length(wp.vec2(v[0], v[1])) > 0.1:
                target_yaw = wp.atan2(v[1], v[0])
            if mode == 3:
                target_yaw = wp.pi * a[0]
                yaw_gain = p.position_d[i]
                target_v = p.position_d[i] * (
                    p.max_position[i] * wp.vec3(a[1], a[2], a[3]) - wp.transform_get_translation(pose[i])
                )
                acceleration = p.velocity_d[i] * (target_v - v)
            force = p.mass[i] * (acceleration + wp.vec3(0.0, 0.0, 9.81))
            gross = wp.quat_rotate_inv(q, force)[2]
            b3 = wp.normalize(force)
            b2 = wp.normalize(wp.cross(b3, wp.vec3(wp.cos(target_yaw), wp.sin(target_yaw), 0.0)))
            b1 = wp.cross(b2, b3)
            desired_rotation = wp.matrix_from_cols(b1, b2, b3)
            rotation = wp.quat_to_matrix(q)
            relative = wp.transpose(desired_rotation) * rotation
            error = 0.5 * (relative - wp.transpose(relative))
            pose_error = wp.vec3(error[1, 2], -error[0, 2], error[0, 1])
            yaw_error = wp.atan2(wp.sin(target_yaw - yaw), wp.cos(target_yaw - yaw))
            rate_error = relative * wp.vec3(0.0, 0.0, 2.0 * yaw_gain * yaw_error) - w
            feedback = p.rate_p[i] * pose_error + p.rate_p[i] * rate_error
            if mode == 3:
                feedback = (
                    p.rate_p[i] * pose_error
                    + 1.2 * (p.rate_p[i] * rate_error)
                    - p.rate_d[i] * previous_acc[i]
                    - wp.cross(w, inertia * w)
                )
            torque = inertia * feedback
        thrust = wp.inverse(p.allocation[i]) * wp.vec4(gross, torque[0], torque[1], torque[2])
    coefficients = p.thrust_map[i]
    maximum = (
        coefficients[0] * p.max_rotor_speed[i] * p.max_rotor_speed[i]
        + coefficients[1] * p.max_rotor_speed[i]
        + coefficients[2]
    )
    desired[i] = wp.vec4(
        wp.clamp(thrust[0], 0.0, maximum),
        wp.clamp(thrust[1], 0.0, maximum),
        wp.clamp(thrust[2], 0.0, maximum),
        wp.clamp(thrust[3], 0.0, maximum),
    )


@wp.func
def angular_derivative(w: wp.vec3, torque: wp.vec3, inertia: wp.mat33):
    return wp.inverse(inertia) * (torque - wp.cross(w, inertia * w))


@wp.func
def quaternion_derivative(q: wp.quat, w: wp.vec3):
    return 0.5 * (q * wp.quat(w[0], w[1], w[2], 0.0))


@wp.func
def motor_response(previous: float, thrust: float, coefficients: wp.vec3, decay: float):
    a = coefficients[0]
    b = coefficients[1]
    c = coefficients[2]
    target = (-b + wp.sqrt(b * b - 4.0 * a * (c - thrust))) / (2.0 * a)
    return decay * previous + (1.0 - decay) * target


@wp.func
def rotor_thrust(speed: float, coefficients: wp.vec3):
    return coefficients[0] * speed * speed + coefficients[1] * speed + coefficients[2]


@wp.kernel
def integrate(
    p: Parameters,
    h: float,
    method: int,
    motor_delay: bool,
    gravity: wp.vec3,
    pose: wp.array[wp.transform],
    twist: wp.array[wp.spatial_vector],
    rotor: wp.array[wp.vec4],
    desired: wp.array[wp.vec4],
    wind: wp.array[wp.vec3],
    force_external: wp.array[wp.spatial_vector],
    pose_out: wp.array[wp.transform],
    twist_out: wp.array[wp.spatial_vector],
    rotor_out: wp.array[wp.vec4],
    thrust_out: wp.array[wp.vec4],
    acceleration_out: wp.array[wp.vec3],
    angular_out: wp.array[wp.vec3],
):
    i = wp.tid()
    q = wp.transform_get_rotation(pose[i])
    position = wp.transform_get_translation(pose[i])
    v = wp.spatial_top(twist[i])
    w = wp.quat_rotate_inv(q, wp.spatial_bottom(twist[i]))
    coefficients = p.thrust_map[i]
    speed = rotor[i]
    thrust = desired[i]
    if motor_delay:
        decay = wp.exp(-h / p.motor_tau[i])
        speed = wp.vec4(
            motor_response(rotor[i][0], desired[i][0], coefficients, decay),
            motor_response(rotor[i][1], desired[i][1], coefficients, decay),
            motor_response(rotor[i][2], desired[i][2], coefficients, decay),
            motor_response(rotor[i][3], desired[i][3], coefficients, decay),
        )
        thrust = wp.vec4(
            rotor_thrust(speed[0], coefficients),
            rotor_thrust(speed[1], coefficients),
            rotor_thrust(speed[2], coefficients),
            rotor_thrust(speed[3], coefficients),
        )
    wrench = p.allocation[i] * thrust
    body_velocity = wp.quat_rotate_inv(q, v)
    drag = wp.cw_mul(p.drag_linear[i], body_velocity) + wp.cw_mul(
        p.drag_quadratic[i], wp.cw_mul(body_velocity, wp.abs(body_velocity))
    )
    acceleration = (
        wp.quat_rotate(q, wp.vec3(0.0, 0.0, wrench[0]) - drag) + wp.spatial_top(force_external[i])
    ) / p.mass[i] + gravity
    torque = wp.vec3(wrench[1], wrench[2], wrench[3]) + wp.quat_rotate_inv(q, wp.spatial_bottom(force_external[i]))
    inertia = p.inertia[i]
    k1w = angular_derivative(w, torque, inertia)
    k1q = quaternion_derivative(q, w)
    position_next = position + h * (v + wind[i])
    q_next = q + h * k1q
    w_next = w + h * k1w
    angular_acceleration = k1w
    if method == 1:
        # Acceleration and torque are held across RK stages, within a physics substep.
        k2w = angular_derivative(w + 0.5 * h * k1w, torque, inertia)
        k2q = quaternion_derivative(q + 0.5 * h * k1q, w + 0.5 * h * k1w)
        k3w = angular_derivative(w + 0.5 * h * k2w, torque, inertia)
        k3q = quaternion_derivative(q + 0.5 * h * k2q, w + 0.5 * h * k2w)
        k4w = angular_derivative(w + h * k3w, torque, inertia)
        k4q = quaternion_derivative(q + h * k3q, w + h * k3w)
        position_next = position_next + 0.5 * h * h * acceleration
        q_next = q + h / 6.0 * (k1q + 2.0 * k2q + 2.0 * k3q + k4q)
        w_next = w + h / 6.0 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w)
        angular_acceleration = k4w
    q_next = wp.normalize(q_next)
    pose_out[i] = wp.transform(position_next, q_next)
    twist_out[i] = wp.spatial_vector(v + h * acceleration, wp.quat_rotate(q_next, w_next))
    rotor_out[i] = speed
    thrust_out[i] = thrust
    acceleration_out[i] = acceleration
    angular_out[i] = angular_acceleration
