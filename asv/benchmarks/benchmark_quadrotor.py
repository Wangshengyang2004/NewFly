# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure complete eager flight steps, including control and state allocation."""

import warp as wp

import newton
from newton.quadrotor import Quadrotor
from newton.solvers import SolverQuadrotor


class TimeQuadrotor:
    """Measure native flight without graph capture, rendering or contacts."""

    params = [[1, 64, 1024], ["euler", "rk4"]]
    param_names = ["body_count", "integrator"]
    number = 1

    def setup(self, body_count, integrator):
        builder = newton.ModelBuilder()
        for _ in range(body_count):
            Quadrotor.add_to_builder(builder)
        self.model = builder.finalize()
        self.solver = SolverQuadrotor(self.model, integrator=integrator)
        self.control = self.model.control()
        self.state = self.model.state()
        self.target = self.model.state()
        self.solver.step(self.state, self.target, self.control, None, 0.03)
        wp.synchronize_device(self.model.device)

    def time_step(self, body_count, integrator):
        for _ in range(100):
            self.solver.step(self.state, self.target, self.control, None, 0.03)
            self.state, self.target = self.target, self.state
        wp.synchronize_device(self.model.device)
