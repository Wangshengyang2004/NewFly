# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Track a position target in wind with native quadrotor flight dynamics.

Success criteria:
- The drone remains finite and tracks the position target while wind drifts its position.

Runs:
- `python -m newton.examples basic_quadrotor --integrator rk4`
"""

import math

import numpy as np
import warp as wp

import newton
import newton.examples
from newton.quadrotor import Quadrotor
from newton.solvers import SolverQuadrotor


class Example:
    def __init__(self, viewer, args):
        self.viewer = viewer
        self.sim_time = 0.0
        self.frame_dt = 0.03
        builder = newton.ModelBuilder()
        body = Quadrotor.add_to_builder(builder, xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
        visual = builder.ShapeConfig(density=0.0)
        builder.add_shape_box(body, hx=0.055, hy=0.035, hz=0.018, cfg=visual)
        for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            builder.add_shape_box(
                body,
                xform=wp.transform(
                    (x * 0.035, y * 0.035, 0.0), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), x * y * wp.pi / 4)
                ),
                hx=0.05,
                hy=0.008,
                hz=0.008,
                cfg=visual,
            )
            builder.add_shape_cylinder(
                body,
                xform=wp.transform((x * 0.075 / math.sqrt(2), y * 0.075 / math.sqrt(2), 0.01), wp.quat_identity()),
                radius=0.025,
                half_height=0.002,
                cfg=visual,
            )
        builder.add_ground_plane()
        self.model = builder.finalize()
        self.state = self.model.state()
        self.control = self.model.control()
        self.solver = SolverQuadrotor(self.model, action_type="position", integrator=args.integrator)
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=wp.vec3(1.8, -2.4, 1.5), pitch=-12.0, yaw=125.0)

    def step(self):
        self.control.quadrotor.action.fill_(wp.vec4(0.0, 0.03 * math.sin(self.sim_time * 0.5), 0.0, 0.1))
        self.control.quadrotor.wind.fill_(wp.vec3(0.08 * math.sin(self.sim_time), 0.04, 0.0))
        target = self.model.state()
        self.solver.step(self.state, target, self.control, None, self.frame_dt)
        self.state = target
        self.sim_time += self.frame_dt

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state)
        self.viewer.end_frame()

    def test_final(self):
        """Verify finite flight state, normalized attitude and bounded altitude."""
        pose = self.state.body_q.numpy()
        assert np.isfinite(pose).all()
        assert abs(np.linalg.norm(pose[0, 3:]) - 1.0) < 1e-5
        assert 0.5 < pose[0, 2] < 1.5


if __name__ == "__main__":
    parser = newton.examples.create_parser()
    parser.add_argument("--integrator", choices=["euler", "rk4"], default="euler")
    viewer, args = newton.examples.init(parser)
    newton.examples.run(Example(viewer, args), args)
