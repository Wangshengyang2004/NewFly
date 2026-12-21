# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure fixed-command timestep convergence and analytic free fall, without changing training defaults."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import warp as wp

import newton
from newton.quadrotor import Quadrotor
from newton.solvers import SolverQuadrotor


def main():
    """Write numerical convergence results for an explicitly supplied recorded workload."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Saved play.npz with initial states and commands")
    parser.add_argument("configuration", type=Path, help="Resolved environment JSON or play.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--max-freefall-error", type=float)
    args = parser.parse_args()
    wp.init()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    record = np.load(args.recording)
    actions = record["actions"][: args.steps].copy()
    steps = len(actions)
    if steps < 1:
        raise ValueError("The recording must contain at least one command")
    initial = record["states"][0]
    settings = json.loads(args.configuration.read_text())
    settings = settings.get("configuration", settings)
    if settings.get("control_dt", 0.03) != 0.03:
        raise ValueError("This convergence workload uses a 0.03 second control period")
    configuration = settings["config"]

    def run(method, h, *, fall=False):
        count = 1 if fall else initial.shape[0]
        builder = newton.ModelBuilder()
        cfg = Quadrotor.Config(**configuration)
        if fall:
            cfg = Quadrotor.Config(**{**configuration, "linear_drag_coeffs": (0, 0, 0), "quad_drag_coeffs": (0, 0, 0)})
        for i in range(count):
            value = initial[0 if fall else i]
            Quadrotor.add_to_builder(
                builder,
                config=cfg,
                delay_steps=0 if fall else settings.get("delay_steps", 2),
                xform=wp.transform(value[:3], wp.quat(*value[[4, 5, 6, 3]])),
            )
        model = builder.finalize(device=args.device)
        initial_state = model.state()
        if not fall:
            twists = [
                np.concatenate(
                    (value[7:10], np.asarray(wp.quat_rotate(wp.quat(*value[[4, 5, 6, 3]]), wp.vec3(*value[10:13]))))
                )
                for value in initial
            ]
            initial_state.body_qd.assign(np.asarray(twists, dtype=np.float32))
        solver = SolverQuadrotor(
            model,
            physics_dt=h,
            control_dt=0.03,
            integrator=method,
            action_type="thrust" if fall else settings.get("action_type", "bodyrate"),
            motor_delay=not fall,
        )
        sequence = np.full((steps, 1, 4), -1, dtype=np.float32) if fall else actions
        start = time.perf_counter()
        trajectory, _ = Quadrotor.rollout(solver, initial_state, wp.array(sequence, device=args.device))
        data = trajectory.numpy()
        return data, time.perf_counter() - start

    def error(a, b):
        q = a[:, :, 3:7].astype(float)
        r = b[:, :, 3:7].astype(float)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        r /= np.linalg.norm(r, axis=-1, keepdims=True)
        angle = 2 * np.arccos(np.clip(abs((q * r).sum(-1)), 0, 1)) * 180 / np.pi
        pos = np.linalg.norm(a[:, :, :3] - b[:, :, :3], axis=-1)
        return {
            "max_position_m": float(pos.max()),
            "final_position_mean_m": float(pos[-1].mean()),
            "max_orientation_deg": float(angle.max()),
            "max_velocity_mps": float(np.linalg.norm(a[:, :, 7:10] - b[:, :, 7:10], axis=-1).max()),
            "max_body_rate_radps": float(np.linalg.norm(a[:, :, 10:13] - b[:, :, 10:13], axis=-1).max()),
        }

    reference, _ = run("rk4", 0.00025)
    coarser_reference, _ = run("rk4", 0.0005)
    results = {
        "control_dt": 0.03,
        "controls": steps,
        "duration_seconds": steps * 0.03,
        "agents": initial.shape[0],
        "initial_memory": "Hover motor speeds, zero command history and previous acceleration; zero wind.",
        "reference": "Current held-force RK4 at 0.25ms, not a physical ground-truth claim.",
        "reference_grid_check": error(coarser_reference, reference),
        "replay": [],
        "freefall": [],
    }
    arrays = {"reference": reference, "actions": actions}
    for method in ["euler", "rk4"]:
        for h in [0.03, 0.01, 0.005, 0.0025, 0.001]:
            trajectory, seconds = run(method, h)
            item = {
                "method": method,
                "physics_dt": h,
                **error(trajectory, reference),
                "wall_seconds_not_a_benchmark": seconds,
            }
            if method == "euler" and h == 0.03:
                item["max_source_replay_state_difference"] = float(
                    abs(trajectory - record["states"][: steps + 1]).max()
                )
            results["replay"].append(item)
            arrays[f"{method}_{h}"] = trajectory
            print("REPLAY", item, flush=True)
        for h in [0.03, 0.005, 0.001]:
            trajectory, _ = run(method, h, fall=True)
            expected = initial[0, 2] - 0.5 * 9.81 * (np.arange(steps + 1) * 0.03) ** 2
            err = float(np.max(abs(trajectory[:, 0, 2] - expected)))
            item = {"method": method, "physics_dt": h, "max_analytic_position_error_m": err}
            results["freefall"].append(item)
            print("FREEFALL", item, flush=True)
    (out / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    np.savez_compressed(out / "trajectories.npz", **arrays)
    if args.max_freefall_error is not None:
        coarse = results["freefall"][0]["max_analytic_position_error_m"]
        assert coarse <= args.max_freefall_error, (
            f"30ms Euler freefall error {coarse:.6f}m exceeds diagnostic budget {args.max_freefall_error}m"
        )


if __name__ == "__main__":
    main()
