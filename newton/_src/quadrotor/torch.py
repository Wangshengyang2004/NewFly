# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Optional PyTorch autograd bridge; importing Newton does not require PyTorch."""

from contextlib import nullcontext

import warp as wp

from .model import Parameters, Quadrotor
from .rollout import initialize, rollout


def rollout_torch(solver, initial, actions, *, wind=None, parameters=None, rotor_speed=None):
    """Connect a fresh native rollout to PyTorch's autograd graph."""
    import torch

    model = solver.model
    parameters = {} if parameters is None else parameters
    defaults = Quadrotor.parameters(model)
    unknown = set(parameters) - set(Parameters.vars)
    if unknown:
        raise ValueError(f"Unknown quadrotor parameters: {sorted(unknown)}")
    if initial.shape != (model.body_count, 13) or actions.ndim != 3 or actions.shape[1:] != (model.body_count, 4):
        raise ValueError("initial and actions must have shapes [body_count, 13] and [steps, body_count, 4]")
    if wind is None:
        wind = actions.new_zeros((*actions.shape[:2], 3))
    if rotor_speed is None:
        rotor_speed = wp.to_torch(model.state().quadrotor.rotor_speed).detach()
    if wind.shape != (*actions.shape[:2], 3) or rotor_speed.shape != (model.body_count, 4):
        raise ValueError("wind and rotor_speed must have shapes [steps, body_count, 3] and [body_count, 4]")
    names = tuple(parameters)
    for name in names:
        if tuple(parameters[name].shape) != tuple(wp.to_torch(getattr(defaults, name)).shape):
            raise ValueError(f"Invalid shape for parameter {name}")
    tensors = (initial, actions, wind, rotor_speed, *(parameters[name] for name in names))
    expected = torch.device(str(model.device))
    for tensor in tensors:
        if tensor.dtype != torch.float32 or tensor.device != expected:
            raise ValueError("all rollout tensors must be float32 on the model device")

    class FlightRollout(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *inputs):
            contiguous = tuple(value.detach().contiguous() for value in inputs)
            arrays = [wp.from_torch(value, requires_grad=True) for value in contiguous[:3]]
            arrays.append(wp.from_torch(contiguous[3], dtype=wp.vec4, requires_grad=True))
            physical = Quadrotor.parameters(model)
            for name, value in zip(names, contiguous[4:], strict=True):
                array = wp.from_torch(value, dtype=getattr(defaults, name).dtype, requires_grad=True)
                setattr(physical, name, array)
                arrays.append(array)
            state = model.state(requires_grad=True)
            tape = wp.Tape()
            with tape:
                wp.launch(
                    initialize,
                    model.body_count,
                    inputs=[arrays[0]],
                    outputs=[state.body_q, state.body_qd],
                    device=model.device,
                )
                wp.copy(state.quadrotor.rotor_speed, arrays[3])
                output, _ = rollout(solver, state, arrays[1], wind=arrays[2], parameters=physical)
            ctx.tape = tape
            ctx.arrays = arrays
            ctx.output = output
            ctx.inputs = contiguous
            return wp.to_torch(output, requires_grad=False)

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, grad_output):
            ctx.tape.zero()
            ctx.tape.backward(grads={ctx.output: wp.from_torch(grad_output.contiguous())})
            gradients = tuple(
                wp.to_torch(array.grad, requires_grad=False).clone() if needed else None
                for array, needed in zip(ctx.arrays, ctx.needs_input_grad, strict=True)
            )
            return gradients

    return FlightRollout.apply(*tensors)


def step_torch(solver, flight, action, wind):
    """Advance complete flight memory while retaining a closed-loop Torch graph."""
    import torch

    model = solver.model
    record = torch.is_grad_enabled() and any(value.requires_grad for value in (*flight, action, wind))

    class FlightStep(torch.autograd.Function):
        @staticmethod
        def forward(ctx, *inputs):
            values = tuple(value.detach().contiguous() for value in inputs)
            state = model.state(requires_grad=record)
            kinds = (wp.float32, wp.vec4, wp.vec3, state.quadrotor.history.dtype, wp.vec4, wp.vec3)
            arrays = [
                wp.from_torch(value, dtype=kind, requires_grad=record)
                for value, kind in zip(values, kinds, strict=True)
            ]
            target = model.state(requires_grad=record)
            control = model.control(requires_grad=record, clone_variables=False)
            output = wp.empty((1, model.body_count, 13), device=model.device, requires_grad=record)
            from .rollout import observe  # noqa: PLC0415

            with wp.Tape() if record else nullcontext() as tape:
                wp.launch(
                    initialize,
                    model.body_count,
                    inputs=[arrays[0]],
                    outputs=[state.body_q, state.body_qd],
                    device=model.device,
                )
                # Solver inputs are read-only; retain their owners on ctx for backward.
                state.quadrotor.rotor_speed = arrays[1]
                state.quadrotor.angular_acceleration = arrays[2]
                state.quadrotor.history = arrays[3]
                control.quadrotor.action = arrays[4]
                control.quadrotor.wind = arrays[5]
                solver.step(state, target, control, None, solver.control_dt)
                wp.launch(
                    observe,
                    model.body_count,
                    inputs=[target.body_q, target.body_qd],
                    outputs=[output, 0],
                    device=model.device,
                )
            ctx.tape = tape
            ctx.arrays = arrays
            ctx.values = values
            ctx.outputs = (
                output,
                target.quadrotor.rotor_speed,
                target.quadrotor.angular_acceleration,
                target.quadrotor.history,
                target.quadrotor.acceleration,
            )
            tensors = tuple(wp.to_torch(value, requires_grad=False) for value in ctx.outputs)
            return (tensors[0][0], *tensors[1:])

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, *grad_outputs):
            ctx.tape.zero()
            seeds = {}
            for index, (output, grad) in enumerate(zip(ctx.outputs, grad_outputs, strict=True)):
                if grad is not None:
                    value = grad.unsqueeze(0) if index == 0 else grad
                    seeds[output] = wp.from_torch(value.contiguous(), dtype=output.dtype)
            ctx.tape.backward(grads=seeds)
            return tuple(
                wp.to_torch(array.grad, requires_grad=False).clone() if needed else None
                for array, needed in zip(ctx.arrays, ctx.needs_input_grad, strict=True)
            )

    return FlightStep.apply(*flight, action, wind)
