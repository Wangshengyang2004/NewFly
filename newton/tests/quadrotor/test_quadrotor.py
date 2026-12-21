# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Test native flight against frozen trajectories adapted from VisFly (MIT)."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.quadrotor import Quadrotor
from newton.solvers import SolverQuadrotor


class TestQuadrotor(unittest.TestCase):
    """Exercise controller timing, coordinates, integration and gradients."""

    def test_reference_trajectories(self):
        """Match all four closed-loop Euler modes with wind and command delay."""
        data = np.load(Path(__file__).with_name("flight_reference.npz"))
        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() else [])
        for device in devices:
            for mode in ["thrust", "bodyrate", "velocity", "position"]:
                with self.subTest(device=device, mode=mode):
                    builder = newton.ModelBuilder()
                    for pos, quat in zip(data["position"], data["quaternion"], strict=True):
                        Quadrotor.add_to_builder(builder, xform=wp.transform(pos, wp.quat(*quat[[1, 2, 3, 0]])))
                    model = builder.finalize(device=device)
                    solver = SolverQuadrotor(model, action_type=mode)
                    state = model.state()
                    twists = []
                    for q, v, w in zip(data["quaternion"], data["velocity"], data["angular_velocity"], strict=True):
                        twists.append([*v, *wp.quat_rotate(wp.quat(*q[[1, 2, 3, 0]]), wp.vec3(w))])
                    state.body_qd.assign(np.array(twists, dtype="float32"))
                    control = model.control()
                    control.quadrotor.wind.assign(np.tile(data["wind"], (model.body_count, 1)))
                    for step, action in enumerate(data["actions"]):
                        control.quadrotor.action.assign(action)
                        target = model.state()
                        solver.step(state, target, control, None, 0.03)
                        pose = target.body_q.numpy()
                        twist = target.body_qd.numpy()
                        angular = np.array(
                            [
                                wp.quat_rotate_inv(wp.quat(*q[3:]), wp.vec3(*v[3:]))
                                for q, v in zip(pose, twist, strict=True)
                            ]
                        )
                        actual = [
                            pose[:, :3],
                            pose[:, [6, 3, 4, 5]],
                            twist[:, :3],
                            angular,
                            target.quadrotor.rotor_speed.numpy(),
                            target.quadrotor.thrust.numpy(),
                            target.quadrotor.acceleration.numpy(),
                            target.quadrotor.angular_acceleration.numpy(),
                        ]
                        for key, value in zip(
                            [
                                "position",
                                "quaternion",
                                "velocity",
                                "angular_velocity",
                                "motor",
                                "thrust",
                                "acceleration",
                                "angular_acceleration",
                            ],
                            actual,
                            strict=True,
                        ):
                            tolerance = {
                                "position": 2e-5,
                                "quaternion": 2e-5,
                                "velocity": 7e-5,
                                "angular_velocity": 1e-4,
                                "motor": 0.08,
                                "thrust": 7e-5,
                                "acceleration": 2e-4,
                                "angular_acceleration": 0.004,
                            }[key]
                            np.testing.assert_allclose(
                                value,
                                data[mode + "_" + key][step],
                                atol=tolerance,
                                rtol=2e-5,
                                err_msg=f"{device} {mode} step {step} {key}",
                            )
                        np.testing.assert_allclose(target.joint_q.numpy().reshape(-1, 7), pose, atol=1e-6)
                        np.testing.assert_allclose(target.joint_qd.numpy().reshape(-1, 6), twist, atol=1e-6)
                        state = target

    def test_wind_and_integrators(self):
        """Preserve wind drift and distinguish Euler from held-force RK4 position."""
        for method in ("euler", "rk4"):
            with self.subTest(integrator=method):
                builder = newton.ModelBuilder()
                Quadrotor.add_to_builder(builder, delay_steps=0)
                model = builder.finalize(device="cpu")
                solver = SolverQuadrotor(
                    model, physics_dt=0.03, integrator=method, action_type="thrust", motor_delay=False
                )
                control = model.control()
                control.quadrotor.action.fill_(wp.vec4(0.1))
                control.quadrotor.wind.fill_(wp.vec3(0.3, -0.2, 0.1))
                target = model.state()
                solver.step(model.state(), target, control, None, 0.03)
                acceleration = 9.81 * 0.2
                expected = np.array([0.009, -0.006, 0.003])
                if method == "rk4":
                    expected[2] += 0.5 * acceleration * 0.03**2
                np.testing.assert_allclose(target.body_q.numpy()[0, :3], expected, atol=1e-8)
                np.testing.assert_allclose(target.body_qd.numpy()[0, :3], [0, 0, acceleration * 0.03], atol=1e-7)

    def test_rk4_stages(self):
        """Match independent float64 RK4 stages for asymmetric inertia and wind."""
        builder = newton.ModelBuilder()
        Quadrotor.add_to_builder(builder, delay_steps=0)
        model = builder.finalize(device="cpu")
        state = model.state()
        omega = np.array([0.7, -0.4, 0.3])
        state.body_qd.assign([[0.2, -0.1, 0.3, *omega]])
        control = model.control()
        action = np.array([0.02, -0.01, 0.03, 0.01])
        control.quadrotor.action.assign([action])
        wind = np.array([0.3, 0.1, -0.2])
        control.quadrotor.wind.assign([wind])
        h = 0.03
        inertia = np.diag(Quadrotor.Config().inertia)
        thrust = 0.46 * 9.81 / 4 * (1 + 2 * action)
        wrench = model.quadrotor.allocation.numpy()[0].astype("float64") @ thrust
        v = np.array([0.2, -0.1, 0.3])
        drag = model.quadrotor.drag_linear.numpy()[0] * v + model.quadrotor.drag_quadratic.numpy()[0] * v * np.abs(v)
        acceleration = (np.array([0, 0, wrench[0]]) - drag) / 0.46 + [0, 0, -9.81]

        def derivative(y):
            q, w = y[:4], y[4:]
            dq = 0.5 * np.r_[-q[1:] @ w, q[0] * w + np.cross(q[1:], w)]
            dw = np.linalg.solve(inertia, wrench[1:] - np.cross(w, inertia @ w))
            return np.r_[dq, dw]

        y = np.r_[1.0, 0.0, 0.0, 0.0, omega]
        k1 = derivative(y)
        k2 = derivative(y + h / 2 * k1)
        k3 = derivative(y + h / 2 * k2)
        k4 = derivative(y + h * k3)
        reference = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        reference[:4] /= np.linalg.norm(reference[:4])
        target = model.state()
        SolverQuadrotor(model, physics_dt=h, integrator="rk4", action_type="thrust", motor_delay=False).step(
            state, target, control, None, h
        )
        pose = target.body_q.numpy()[0]
        np.testing.assert_allclose(pose[[6, 3, 4, 5]], reference[:4], atol=2e-7)
        actual_w = wp.quat_rotate_inv(wp.quat(*pose[3:]), wp.vec3(*target.body_qd.numpy()[0, 3:]))
        np.testing.assert_allclose(actual_w, reference[4:], atol=2e-6)
        np.testing.assert_allclose(pose[:3], h * (v + wind) + h * h / 2 * acceleration, atol=2e-8)
        np.testing.assert_allclose(target.quadrotor.angular_acceleration.numpy()[0], k4[4:], atol=5e-5)

    def test_reset(self):
        """Reset selected motors, pose and delayed commands without affecting peers."""
        builder = newton.ModelBuilder()
        for _ in range(2):
            Quadrotor.add_to_builder(builder)
        model = builder.finalize(device="cpu")
        initial = model.state()
        state = initial
        solver = SolverQuadrotor(model)
        control = model.control()
        control.quadrotor.action.fill_(wp.vec4(0.1, 0.02, 0.03, 0.04))
        for _ in range(4):
            target = model.state()
            solver.step(state, target, control, None, 0.03)
            state = target
        reset = Quadrotor.reset(model, state, wp.array([True, False], dtype=bool, device="cpu"))
        for namespace in ("", "quadrotor"):
            names = (
                ("body_q", "body_qd") if not namespace else ("rotor_speed", "history", "angular_acceleration", "thrust")
            )
            objects = [getattr(s, namespace) if namespace else s for s in (initial, state, reset)]
            for name in names:
                defaults, before, after = [getattr(obj, name).numpy() for obj in objects]
                np.testing.assert_array_equal(after[0], defaults[0])
                np.testing.assert_array_equal(after[1], before[1])

    def test_rollout_gradients(self):
        """Check action, wind and physical gradients against directional differences."""
        rng = np.random.default_rng(19)
        for method in ("euler", "rk4"):
            builder = newton.ModelBuilder()
            Quadrotor.add_to_builder(builder, delay_steps=2)
            model = builder.finalize(device="cpu", requires_grad=True)
            solver = SolverQuadrotor(model, integrator=method)
            actions_data = rng.uniform(0.01, 0.04, (5, 1, 4)).astype("float32")
            wind_data = rng.uniform(-0.2, 0.2, (5, 1, 3)).astype("float32")
            weights = rng.normal(size=(6, 1, 13)).astype("float32")
            parameters = Quadrotor.parameters(model)
            base = {
                name: getattr(parameters, name).numpy().copy()
                for name in ("mass", "inertia", "motor_tau", "thrust_map", "drag_linear", "drag_quadratic")
            }
            a = wp.array(actions_data, device="cpu", requires_grad=True)
            w = wp.array(wind_data, device="cpu", requires_grad=True)
            state = model.state(requires_grad=True)
            with wp.Tape() as tape:
                output, _ = Quadrotor.rollout(solver, state, a, wind=w, parameters=parameters)
            tape.backward(grads={output: wp.array(weights, device="cpu")})
            for name in ("action", "wind", *base):
                original = actions_data if name == "action" else wind_data if name == "wind" else base[name]
                direction = rng.normal(size=original.shape).astype("float32")
                if name in base:
                    direction *= np.maximum(np.abs(original), 1e-8)
                    if name == "inertia":
                        direction = 0.5 * (direction + direction.transpose(0, 2, 1))
                array = a if name == "action" else w if name == "wind" else getattr(parameters, name)
                analytic = float(np.sum(array.grad.numpy() * direction))
                losses = []
                epsilon = 0.005
                for sign in (1, -1):
                    inputs = {
                        key: wp.array(value, dtype=getattr(parameters, key).dtype, device="cpu")
                        for key, value in base.items()
                    }
                    p = Quadrotor.parameters(model)
                    for key, value in inputs.items():
                        setattr(p, key, value)
                    ap = wp.array(
                        actions_data + sign * epsilon * direction if name == "action" else actions_data, device="cpu"
                    )
                    wi = wp.array(wind_data + sign * epsilon * direction if name == "wind" else wind_data, device="cpu")
                    if name in base:
                        setattr(
                            p, name, wp.array(original + sign * epsilon * direction, dtype=array.dtype, device="cpu")
                        )
                    result, _ = Quadrotor.rollout(solver, model.state(), ap, wind=wi, parameters=p)
                    losses.append(float(np.sum(result.numpy().astype("float64") * weights)))
                numerical = (losses[0] - losses[1]) / (2 * epsilon)
                with self.subTest(integrator=method, parameter=name):
                    self.assertAlmostEqual(analytic, numerical, delta=max(0.001, abs(numerical) * 0.015))

    def test_config_file(self):
        """Read native JSON fields and apply per-vehicle physical parameters."""
        config_data = {
            "mass": 0.8,
            "inertia": [0.002, 0.003, 0.004],
            "max_speed": 6.0,
            "max_position": 8.0,
            "rate_p": [[50.0, 0.0, 0.0], [0.0, 40.0, 0.0], [0.0, 0.0, 30.0]],
            "rate_d": [[0.001, 0.0, 0.0], [0.0, 0.002, 0.0], [0.0, 0.0, 0.003]],
            "velocity_p": 2.0,
            "velocity_d": 0.6,
            "position_d": 0.3,
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(json.dumps(config_data))
            profile = Quadrotor.Config.from_json(path)
            path.write_text(json.dumps({**config_data, "unsupported": 1}))
            with self.assertRaises(TypeError):
                Quadrotor.Config.from_json(path)
        builder = newton.ModelBuilder()
        Quadrotor.add_to_builder(builder, config=profile)
        Quadrotor.add_to_builder(builder)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.body_mass.numpy(), [0.8, 0.46])
        np.testing.assert_allclose(model.quadrotor.max_speed.numpy(), [6.0, 10.0])
        np.testing.assert_allclose(model.quadrotor.max_position.numpy(), [8.0, 10.0])
        np.testing.assert_allclose(model.quadrotor.rate_p.numpy()[0], config_data["rate_p"])
        np.testing.assert_allclose(model.body_inertia.numpy()[0], np.diag(config_data["inertia"]))

    def test_identification_profiles(self):
        """Apply all native identification profiles without source-runtime dependencies."""
        directory = Path(__file__).resolve().parents[2] / "examples/assets/quadrotor/sysid"
        expected = {
            "drone_state": (0.46, 2, 3),
            "drone_state_fast": (0.46, 3, 2),
            "drone_d435i_jetson_orin_nx": (0.671, 3, 2),
            "drone_d435i": (0.46, 1, None),
            "drone_d435i_n100": (0.77, 1, None),
            "example": (0.46, 1, None),
        }
        builder = newton.ModelBuilder()
        for name, (mass, rate, acceleration) in expected.items():
            with self.subTest(profile=name):
                config = Quadrotor.Config.from_json(directory / f"{name}.json")
                metadata = json.loads((directory / f"{name}.identification.json").read_text())
                self.assertEqual(config.mass, mass)
                self.assertEqual(config.max_rate, rate)
                self.assertEqual(metadata["maximum_acceleration_gravity_multiple"], acceleration)
                self.assertEqual(metadata["declared_inactive_parameters"]["motor_omega_min"], 200)
                if acceleration is not None:
                    for pair in (config.action_bodyrate, config.action_thrust):
                        self.assertEqual(pair[0] - pair[1], 0)
                        self.assertEqual(pair[0] + pair[1], acceleration * 9.81)
                Quadrotor.add_to_builder(builder, config=config)
        model = builder.finalize(device="cpu")
        np.testing.assert_allclose(model.body_mass.numpy(), [v[0] for v in expected.values()])
        np.testing.assert_allclose(model.quadrotor.max_rate.numpy(), [v[1] for v in expected.values()])
        for index, name in enumerate(expected):
            data = json.loads((directory / f"{name}.json").read_text())
            np.testing.assert_allclose(model.body_inertia.numpy()[index], np.diag(data["inertia"]))
            for field in ("rate_p", "rate_d", "thrust_map", "motor_tau", "velocity_p", "velocity_d", "position_d"):
                np.testing.assert_allclose(getattr(model.quadrotor, field).numpy()[index], data[field])

    def test_invalid_configuration(self):
        """Reject unsupported scheduling, contacts and aliased simulation states."""
        builder = newton.ModelBuilder()
        Quadrotor.add_to_builder(builder)
        model = builder.finalize(device="cpu")
        with self.assertRaises(ValueError):
            SolverQuadrotor(model, physics_dt=0.007)
        solver = SolverQuadrotor(model)
        state = model.state()
        with self.assertRaises(ValueError):
            solver.step(state, state, None, None, 0.03)
        with self.assertRaises(ValueError):
            solver.step(state, model.state(), None, None, 0.01)


if __name__ == "__main__":
    unittest.main()
