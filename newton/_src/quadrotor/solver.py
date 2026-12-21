# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native, differentiable free-flight quadrotor solver."""

from __future__ import annotations

import math

import numpy as np
import warp as wp

from ..sim import Contacts, Control, JointType, Model, State, eval_ik
from ..solvers.solver import SolverBase
from .controller import ControllerQuadrotor
from .kernels import delay_commands, integrate
from .model import Parameters, Quadrotor


class SolverQuadrotor(SolverBase):
    """Advance quadrotor flight dynamics on Newton states.

    .. experimental::

    One :meth:`step` is a control period, subdivided into fixed physics steps.
    Control is evaluated once, after command latency, and held throughout those
    steps. Motor response and aerodynamic forces update every physics step.
    Wind [m/s] is a world-frame position drift, using a kinematic drift convention;
    drag uses body-frame velocity without subtracting wind.

    Only free quadrotors with zero COM offset and z-up Earth gravity are supported.
    Static scene geometry may be rendered, but contact response is unsupported.
    Each step allocates fresh intermediate states so Warp tapes can retain complete
    rollouts without mutable scratch buffers.
    """

    def __init__(
        self,
        model: Model,
        *,
        physics_dt: float = 0.005,
        control_dt: float = 0.03,
        action_type: str | Quadrotor.Action = "bodyrate",
        integrator: str | Quadrotor.Integrator = "euler",
        motor_delay: bool = True,
    ):
        """Configure fixed flight scheduling and integration.

        Args:
            model: Model containing only free quadrotor bodies.
            physics_dt: Physics step duration [s].
            control_dt: Control period [s], an integer multiple of physics_dt.
            action_type: Normalized flight command mode.
            integrator: Euler or RK4 with held acceleration and torque.
            motor_delay: Apply exact discrete first-order motor response.
        """
        super().__init__(model)
        if not math.isfinite(physics_dt) or not math.isfinite(control_dt) or physics_dt <= 0 or control_dt <= 0:
            raise ValueError("physics_dt and control_dt must be positive and finite")
        self.substeps = round(control_dt / physics_dt)
        if self.substeps < 1 or not math.isclose(self.substeps * physics_dt, control_dt, abs_tol=1e-9):
            raise ValueError("control_dt must be an integer multiple of physics_dt")
        if not hasattr(model, "quadrotor") or not np.all(model.quadrotor.enabled.numpy() == 1):
            raise ValueError("all bodies must be registered quadrotors")
        if model.particle_count or model.joint_count != model.body_count or np.any(model.body_com.numpy() != 0):
            raise ValueError("only free quadrotor bodies with zero COM offset are supported")

        if np.any(model.joint_type.numpy() != int(JointType.FREE)) or np.any(model.joint_parent.numpy() != -1):
            raise ValueError("quadrotor joints must be free roots")
        if not np.allclose(model.gravity.numpy(), (0.0, 0.0, -9.81)):
            raise ValueError("Quadrotor flight requires z-up gravity (0, 0, -9.81)")
        self.physics_dt = physics_dt
        self.control_dt = control_dt
        self.integrator = (
            Quadrotor.Integrator[integrator.upper()]
            if isinstance(integrator, str)
            else Quadrotor.Integrator(integrator)
        )
        self.motor_delay = motor_delay
        self.controller = ControllerQuadrotor(model, action_type)

    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float,
        *,
        observables: SolverBase.Observables | None = None,
        parameters: Parameters | None = None,
    ) -> None:
        """Advance exactly one control period, preserving differentiable history.

        Args:
            state_in: Initial state including motors and command history.
            state_out: Distinct destination state.
            control: Normalized actions and world-frame wind [m/s]; None uses defaults.
            contacts: Must be None; contact response is not implemented.
            dt: Control period [s], equal to the configured control_dt.
            observables: Reserved; must be None.
            parameters: Optional differentiable parameter arrays overriding model values.
        """
        if state_in is state_out:
            raise ValueError("state_in and state_out must be distinct for differentiable integration")
        if not math.isclose(dt, self.control_dt, rel_tol=1e-7, abs_tol=1e-9):
            raise ValueError("dt must equal control_dt")
        if contacts is not None or observables is not None:
            raise ValueError("contacts and observables are not supported")
        control = self.model.control() if control is None else control
        parameters = Quadrotor.parameters(self.model) if parameters is None else parameters
        requires_grad = (
            state_in.requires_grad
            or state_out.requires_grad
            or self.model.requires_grad
            or control.quadrotor.action.requires_grad
            or control.quadrotor.wind.requires_grad
        )
        requires_grad = requires_grad or any(getattr(parameters, name).requires_grad for name in Parameters.vars)
        delayed = wp.empty(self.model.body_count, dtype=wp.vec4, device=self.model.device, requires_grad=requires_grad)
        desired = wp.empty_like(delayed)
        wp.launch(
            delay_commands,
            self.model.body_count,
            inputs=[control.quadrotor.action, state_in.quadrotor.history, self.model.quadrotor.delay_steps],
            outputs=[state_out.quadrotor.history, delayed],
            device=self.model.device,
        )
        self.controller.step(
            inputs=self.controller.Input(state_in, delayed, parameters), outputs=self.controller.Output(desired), dt=dt
        )
        current = state_in
        for step in range(self.substeps):
            target = state_out if step == self.substeps - 1 else self.model.state(requires_grad=requires_grad)
            wp.launch(
                integrate,
                self.model.body_count,
                inputs=[
                    parameters,
                    self.physics_dt,
                    int(self.integrator),
                    self.motor_delay,
                    wp.vec3(0.0, 0.0, -9.81),
                    current.body_q,
                    current.body_qd,
                    current.quadrotor.rotor_speed,
                    desired,
                    control.quadrotor.wind,
                    state_in.body_f,
                ],
                outputs=[
                    target.body_q,
                    target.body_qd,
                    target.quadrotor.rotor_speed,
                    target.quadrotor.thrust,
                    target.quadrotor.acceleration,
                    target.quadrotor.angular_acceleration,
                ],
                device=self.model.device,
            )
            current = target
        wp.copy(state_out.quadrotor.desired_thrust, desired)
        wp.copy(state_out.body_f, state_in.body_f)
        eval_ik(self.model, state_out, state_out.joint_q, state_out.joint_qd)
