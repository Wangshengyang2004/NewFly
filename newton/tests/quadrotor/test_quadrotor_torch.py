# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Verify the optional autograd bridge with real PyTorch tensors."""

import importlib.util
import unittest

import warp as wp

import newton
from newton.quadrotor import Quadrotor
from newton.solvers import SolverQuadrotor


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class TestQuadrotorTorch(unittest.TestCase):
    """Check gradients, caller ownership and independent concurrent rollouts."""

    def test_autograd(self):
        """Match directional finite differences and preserve gradient accumulation."""
        import torch

        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        for device in devices:
            for mode in ("thrust", "bodyrate", "velocity", "position"):
                with self.subTest(device=device, mode=mode):
                    builder = newton.ModelBuilder()
                    Quadrotor.add_to_builder(builder, delay_steps=1)
                    model = builder.finalize(device=device)
                    solver = SolverQuadrotor(model, action_type=mode, integrator="rk4")
                    initial = torch.zeros((1, 13), device=device)
                    initial[:, 3] = 1
                    initial[:, 7:10] = 0.2
                    initial.requires_grad_()
                    actions = torch.full((4, 1, 4), 0.02, device=device, requires_grad=True)
                    wind = torch.full((4, 1, 3), 0.1, device=device, requires_grad=True)
                    rotor = torch.full((1, 4), 1658.0, device=device, requires_grad=True)
                    p = Quadrotor.parameters(model)
                    parameters = {
                        name: wp.to_torch(getattr(p, name), requires_grad=False).clone().requires_grad_()
                        for name in ("mass", "inertia", "motor_tau", "thrust_map", "drag_linear", "drag_quadratic")
                    }
                    args = (initial, actions, wind, rotor, *parameters.values())
                    weights = torch.linspace(-0.7, 0.9, 65, device=device).reshape(5, 1, 13)
                    result = Quadrotor.rollout_torch(
                        solver, initial, actions, wind=wind, parameters=parameters, rotor_speed=rotor
                    )
                    second = Quadrotor.rollout_torch(
                        solver, initial, actions, wind=wind, parameters=parameters, rotor_speed=rotor
                    )
                    self.assertTrue(all(arg.grad is None for arg in args))
                    loss = (result * weights).sum()
                    gradients = torch.autograd.grad(loss, args, retain_graph=True)
                    for index, (arg, gradient) in enumerate(zip(args, gradients, strict=True)):
                        self.assertTrue(torch.isfinite(gradient).all())
                        direction = torch.full_like(arg, 0.3)
                        if index >= 4:
                            direction *= arg.detach().abs().clamp_min(1e-8)
                        if index == 0:
                            direction[:, 3:7] = 0
                        if index == 3:
                            direction *= 100
                        estimates = []
                        epsilon = 0.005
                        for sign in (1, -1):
                            modified = list(args)
                            modified[index] = (arg + sign * epsilon * direction).detach()
                            values = dict(zip(parameters, modified[4:], strict=True))
                            output = Quadrotor.rollout_torch(
                                solver,
                                modified[0],
                                modified[1],
                                wind=modified[2],
                                parameters=values,
                                rotor_speed=modified[3],
                            )
                            estimates.append(float((output * weights).sum().detach()))
                        numerical = (estimates[0] - estimates[1]) / (2 * epsilon)
                        analytic = float((gradient * direction).sum())
                        self.assertAlmostEqual(
                            analytic,
                            numerical,
                            delta=max(0.0006, abs(numerical) * 0.02),
                            msg=f"{device} {mode} input {index}",
                        )
                    (loss + (second * weights).sum()).backward()
                    for arg, gradient in zip(args, gradients, strict=True):
                        torch.testing.assert_close(arg.grad, 2 * gradient)


if __name__ == "__main__":
    unittest.main()
