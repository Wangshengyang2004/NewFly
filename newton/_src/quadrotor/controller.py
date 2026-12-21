# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Flight control laws adapted from VisFly (MIT); see newton/licenses/VisFly-LICENSE.txt."""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp

from ..controllers.controller import ControllerBase
from ..sim import Model, State
from .kernels import compute_control
from .model import Parameters, Quadrotor


class ControllerQuadrotor(ControllerBase):
    """Compute held rotor thrusts from normalized flight commands.

    .. experimental::

    The position and velocity laws preserve the reference's rotation conventions
    and gains. Inputs use native Newton world-frame twists. Output is thrust [N]
    per rotor, clipped to the configured limits. Command latency belongs to the
    solver, allowing this controller to be used independently.
    """

    @dataclass
    class Input:
        """Live state, normalized actions and differentiable model parameters."""

        state: State
        action: wp.array[wp.vec4]
        parameters: Parameters

    @dataclass
    class Output:
        """Desired rotor thrust [N], shape [body_count, 4]."""

        desired_thrust: wp.array[wp.vec4]

    def __init__(self, model: Model, action_type: str | Quadrotor.Action = "bodyrate"):
        """Bind a model and choose one of the four flight command modes.

        Args:
            model: Quadrotor model.
            action_type: Thrust, bodyrate, velocity or position commands.
        """
        self.model = model
        self.action_type = (
            Quadrotor.Action[action_type.upper()] if isinstance(action_type, str) else Quadrotor.Action(action_type)
        )

    def is_graphable(self) -> bool:
        """Report that control kernels support graph capture with bound arrays."""
        return True

    def input(self) -> Input:
        """Allocate zero commands and a fresh initial model state."""
        return self.Input(
            self.model.state(),
            wp.zeros(self.model.body_count, dtype=wp.vec4, device=self.model.device),
            Quadrotor.parameters(self.model),
        )

    def output(self) -> Output:
        """Allocate a fresh desired-thrust buffer."""
        return self.Output(
            wp.empty(
                self.model.body_count, dtype=wp.vec4, device=self.model.device, requires_grad=self.model.requires_grad
            )
        )

    def step(self, *, inputs: Input, outputs: Output, dt: float | wp.array[wp.float32]) -> None:
        """Compute one control update using the previous angular acceleration.

        Args:
            inputs: State, commands and physical parameters.
            outputs: Desired rotor thrusts.
            dt: Control period [s]; the reference law has no active integral term.
        """
        wp.launch(
            compute_control,
            self.model.body_count,
            inputs=[
                inputs.parameters,
                int(self.action_type),
                inputs.state.body_q,
                inputs.state.body_qd,
                inputs.state.quadrotor.angular_acceleration,
                inputs.action,
            ],
            outputs=[outputs.desired_thrust],
            device=self.model.device,
        )
