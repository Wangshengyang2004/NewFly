# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Quadrotor model configuration and native Newton attributes."""

import json
import math
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import warp as wp

from ..sim import Model, ModelBuilder


@wp.struct
class Parameters:
    """Live differentiable physical and control arrays, indexed by body.

    Mass is in kg, inertia in kg m², motor_tau in s, max_rotor_speed in
    rad/s, maximum velocity in m/s, position in m and angular rate in rad/s.
    The thrust map converts rotor speed [rad/s] to thrust [N].
    """

    mass: wp.array[float]
    inertia: wp.array[wp.mat33]
    thrust_map: wp.array[wp.vec3]
    motor_tau: wp.array[float]
    allocation: wp.array[wp.mat44]
    drag_linear: wp.array[wp.vec3]
    drag_quadratic: wp.array[wp.vec3]
    rate_p: wp.array[wp.mat33]
    rate_d: wp.array[wp.mat33]
    velocity_p: wp.array[float]
    velocity_d: wp.array[float]
    position_d: wp.array[float]
    max_speed: wp.array[float]
    max_position: wp.array[float]
    max_rate: wp.array[float]
    max_rotor_speed: wp.array[float]
    action_bodyrate: wp.array[wp.vec2]
    action_thrust: wp.array[wp.vec2]


class Quadrotor:
    """Build free-flying quadrotors using Newton model, state and control arrays.

    .. experimental::

        This module and its configuration may change without a deprecation period.

    Flight coordinates are z-up, with body +z along the rotor thrust. Public
    Newton poses use xyzw quaternions and world-frame COM twists. The
    ``state.quadrotor`` namespace stores body-frame angular acceleration,
    four rotor speeds, held thrust commands, and the normalized command history.
    """

    Parameters = Parameters

    class FlightState(NamedTuple):
        """Complete tensor flight memory for the optional Torch interface.

        Physical state uses position [m], wxyz orientation, world velocity [m/s],
        and body angular velocity [rad/s]. Other fields retain motor speeds
        [rad/s], previous body angular acceleration [rad/s²], and delayed commands.
        """

        state: Any
        rotor_speed: Any
        angular_acceleration: Any
        history: Any

    class Action(IntEnum):
        """Interpret normalized thrust, rate, velocity, or position commands."""

        THRUST = 0
        BODYRATE = 1
        VELOCITY = 2
        POSITION = 3

    class Integrator(IntEnum):
        """Integrate with held acceleration and torque within each physics step."""

        EULER = 0
        RK4 = 1

    @dataclass
    class Config:
        """Physical parameters and controller gains of a small quadrotor.

        .. experimental::

        Mass is in kg, inertia in kg m², arm length in m, motor time constant in
        s, rotor speed in rad/s, and thrust-map output in N. ``action_bodyrate``
        and ``action_thrust`` are normalized action acceleration (bias, scale)
        pairs [m/s²], for gross and per-rotor thrust respectively. Drag coefficients
        multiply body velocity [m/s] and velocity squared [m²/s²].
        """

        mass: float = 0.46
        inertia: tuple = (0.00101, 0.00153, 0.00203)
        arm_length: float = 0.075
        kappa: float = 0.016
        thrust_map: tuple = (4.0426e-7, 2.5583e-5, -0.026215)
        motor_tau: float = 0.033
        motor_omega_max: float = 3500.0
        linear_drag_coeffs: tuple = (0.005, 0.005, 0.00575)
        quad_drag_coeffs: tuple = (0.5, 0.5, 0.5)
        cross_sections: tuple = (0.01, 0.01, 0.03)
        rate_p: tuple = (60.0, 50.6, 55.0)
        rate_d: tuple = (0.001, 0.001, 0.002)
        velocity_p: float = 3.0
        velocity_d: float = 0.7
        position_d: float = 0.25
        max_rate: float = 2.0
        max_speed: float = 10.0
        max_position: float = 10.0
        action_bodyrate: tuple = (9.81, 9.81)
        action_thrust: tuple = (9.81 / 4, 9.81 / 2)

        @classmethod
        def from_json(cls, path: str | Path) -> "Quadrotor.Config":
            """Read native configuration fields from a JSON object.

            Unknown fields fail explicitly. Omitted fields retain their defaults.
            """
            return cls(**json.loads(Path(path).read_text()))

    @staticmethod
    def add_to_builder(
        builder: ModelBuilder,
        *,
        config: Config | None = None,
        delay_steps: int = 2,
        xform=None,
        label: str = "quadrotor",
    ) -> int:
        """Add one free body and register flight parameters and history.

        Args:
            builder: Destination builder, using z-up gravity.
            config: Physical configuration; defaults to :class:`Config`.
            delay_steps: Number of control-period command delays, shared by a model.
            xform: Initial body pose [m, rad].
            label: Body label.

        Returns:
            Body index. Its model/state/control rows share this index.
        """
        config = config or Quadrotor.Config()
        if not isinstance(delay_steps, int) or delay_steps < 0:
            raise ValueError("delay_steps must be a nonnegative integer")
        inertia = np.asarray(config.inertia, dtype=float)
        if inertia.shape == (3,):
            inertia = np.diag(inertia)
        if inertia.shape != (3, 3) or not np.allclose(inertia, inertia.T) or np.min(np.linalg.eigvalsh(inertia)) <= 0:
            raise ValueError("inertia must be a positive symmetric 3x3 matrix or three principal moments")
        if config.mass <= 0 or config.motor_tau <= 0 or config.arm_length <= 0 or config.kappa <= 0:
            raise ValueError("mass, motor_tau, arm_length and kappa must be positive")
        a, b, c = config.thrust_map
        if a <= 0 or b * b - 4 * a * (c - config.mass * 9.81 / 4) < 0:
            raise ValueError("thrust_map must have a positive quadratic term and a real hover speed")
        hover = (-b + math.sqrt(b * b - 4 * a * (c - config.mass * 9.81 / 4))) / (2 * a)
        arm = config.arm_length / math.sqrt(2)
        allocation = np.array(
            [
                [1, 1, 1, 1],
                [arm, -arm, -arm, arm],
                [-arm, -arm, arm, arm],
                [config.kappa, -config.kappa, config.kappa, -config.kappa],
            ]
        )
        history_type = wp.types.vector(length=4 * max(1, delay_steps), dtype=wp.float32)
        model_values = {
            "enabled": (wp.int32, 1),
            "action_bodyrate": (wp.vec2, config.action_bodyrate),
            "action_thrust": (wp.vec2, config.action_thrust),
            "delay_steps": (wp.int32, delay_steps),
            "thrust_map": (wp.vec3, config.thrust_map),
            "motor_tau": (float, config.motor_tau),
            "allocation": (wp.mat44, allocation),
            "drag_linear": (wp.vec3, config.linear_drag_coeffs),
            "drag_quadratic": (
                wp.vec3,
                np.asarray(config.quad_drag_coeffs) * 0.5 * 1.225 * np.asarray(config.cross_sections),
            ),
            "rate_p": (wp.mat33, np.diag(config.rate_p) if np.asarray(config.rate_p).ndim == 1 else config.rate_p),
            "rate_d": (wp.mat33, np.diag(config.rate_d) if np.asarray(config.rate_d).ndim == 1 else config.rate_d),
            "velocity_p": (float, config.velocity_p),
            "velocity_d": (float, config.velocity_d),
            "position_d": (float, config.position_d),
            "max_speed": (float, config.max_speed),
            "max_position": (float, config.max_position),
            "max_rate": (float, config.max_rate),
            "max_rotor_speed": (float, config.motor_omega_max),
        }
        state_values = {
            "rotor_speed": (wp.vec4, (hover,) * 4),
            "thrust": (wp.vec4, (config.mass * 9.81 / 4,) * 4),
            "angular_acceleration": (wp.vec3, (0.0,) * 3),
            "acceleration": (wp.vec3, (0.0,) * 3),
            "desired_thrust": (wp.vec4, (0.0,) * 4),
            "history": (history_type, (0.0,) * (4 * max(1, delay_steps))),
        }
        control_values = {"action": (wp.vec4, (0.0,) * 4), "wind": (wp.vec3, (0.0,) * 3)}
        values = {}
        for assignment, fields in (
            (Model.AttributeAssignment.MODEL, model_values),
            (Model.AttributeAssignment.STATE, state_values),
            (Model.AttributeAssignment.CONTROL, control_values),
        ):
            for name, (dtype, value) in fields.items():
                builder.add_custom_attribute(
                    ModelBuilder.CustomAttribute(
                        name=name,
                        namespace="quadrotor",
                        dtype=dtype,
                        frequency=Model.AttributeFrequency.BODY,
                        assignment=assignment,
                    )
                )
                values[f"quadrotor:{name}"] = value
        return builder.add_body(
            mass=config.mass, inertia=wp.mat33(inertia), xform=xform, label=label, custom_attributes=values
        )

    @staticmethod
    def parameters(model: Model) -> Parameters:
        """Bind differentiable physical and control arrays without caching inverses.

        Args:
            model: Model created with :meth:`add_to_builder`.
        """
        result = Parameters()
        result.mass = model.body_mass
        result.inertia = model.body_inertia
        for name in Parameters.vars:
            if name not in ("mass", "inertia"):
                setattr(result, name, getattr(model.quadrotor, name))
        return result

    @staticmethod
    def rollout(
        solver, initial, actions: wp.array3d[float], *, wind: "wp.array3d[float] | None" = None, parameters=None
    ):
        """Return a differentiable trajectory and final native state.

        Args:
            solver: Configured :class:`~newton.solvers.SolverQuadrotor`.
            initial: Native initial state, including motor and command history.
            actions: Normalized commands, shape [steps, body_count, 4].
            wind: World-frame drift [m/s], shape [steps, body_count, 3]; defaults to zero.
            parameters: Optional physical and control parameter arrays.

        Returns:
            Pair of trajectory [steps + 1, body_count, 13] and final state.
            Observation order is position [m], quaternion wxyz, world velocity
            [m/s] without wind, and body angular velocity [rad/s]. Native Newton
            states retain xyzw quaternions and world angular velocity.
        """
        from .rollout import rollout  # noqa: PLC0415

        return rollout(solver, initial, actions, wind=wind, parameters=parameters)

    @staticmethod
    def rollout_torch(solver, initial, actions, *, wind=None, parameters=None, rotor_speed=None):
        """Run a flight rollout connected to PyTorch autograd.

        Args:
            solver: Configured :class:`~newton.solvers.SolverQuadrotor`.
            initial: Float32 tensor [body_count, 13], in :meth:`rollout` observation order.
            actions: Float32 normalized commands [steps, body_count, 4].
            wind: Optional drift [m/s], shape [steps, body_count, 3].
            parameters: Optional dictionary of physical or gain tensors, named as
                :meth:`parameters` fields. Inertia tensors have shape [body_count, 3, 3].
            rotor_speed: Optional initial motor speeds [rad/s], shape [body_count, 4].

        Returns:
            Tensor [steps + 1, body_count, 13] on the model device. All supplied
            inputs can receive gradients. Command history and previous angular
            acceleration start at zero. Omitted rotor speeds use the model's
            configured hover speeds, independent of parameter overrides.

        PyTorch is optional and imported only when this method is called.
        """
        from .torch import rollout_torch  # noqa: PLC0415

        return rollout_torch(solver, initial, actions, wind=wind, parameters=parameters, rotor_speed=rotor_speed)

    @staticmethod
    def step_torch(solver, flight, action, wind):
        """Advance tensor flight memory by one control period with autograd.

        Args:
            solver: Configured quadrotor solver.
            flight: Complete :class:`FlightState` tensor memory.
            action: Normalized float32 commands [body_count, 4].
            wind: World-frame position drift [m/s], shape [body_count, 3].

        Returns:
            Four updated flight tensors followed by world acceleration [m/s²].
            Inputs and outputs remain independent for retained backward passes.
        """
        from .torch import step_torch  # noqa: PLC0415

        return step_torch(solver, flight, action, wind)

    @staticmethod
    def state_from_torch(model, flight):
        """Copy tensor flight memory into a native state for visualization.

        Args:
            model: Quadrotor model.
            flight: Complete :class:`FlightState` tensor memory on the model device.

        Returns:
            Detached native state; this operation does not retain a Torch graph.
        """
        from ..sim import eval_ik  # noqa: PLC0415
        from .rollout import initialize  # noqa: PLC0415

        state = model.state()
        wp.launch(
            initialize,
            model.body_count,
            inputs=[wp.from_torch(flight[0].detach().contiguous())],
            outputs=[state.body_q, state.body_qd],
            device=model.device,
        )
        for name, value in zip(("rotor_speed", "angular_acceleration", "history"), flight[1:], strict=True):
            target = getattr(state.quadrotor, name)
            wp.copy(target, wp.from_torch(value.detach().contiguous(), dtype=target.dtype))
        eval_ik(model, state, state.joint_q, state.joint_qd)
        return state

    @staticmethod
    def reset(model, state, mask: wp.array[bool]):
        """Return a fresh state with selected vehicles reset to model defaults.

        Args:
            model: Quadrotor model.
            state: Current state, retained without modification.
            mask: Boolean array [body_count]; True resets the corresponding body,
                motors, previous accelerations and complete command history.

        Returns:
            Native state; unselected vehicles preserve all flight state.
        """
        from .rollout import reset  # noqa: PLC0415

        return reset(model, state, mask)
