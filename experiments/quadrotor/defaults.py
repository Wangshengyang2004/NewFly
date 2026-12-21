# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Task defaults and bounded-state projection.

Adapted from VisFly (MIT); see newton/licenses/VisFly-LICENSE.txt."""

from dataclasses import asdict, replace

from newton.quadrotor import Quadrotor


def resolve_defaults(values):
    """Resolve physical settings and reset distributions."""
    result = dict(values)
    profile = result["profile"]
    navigation = profile.startswith("navigation")
    disturbance, heading = profile == "disturbance", profile == "hover_heading"
    dynamics = result["state_limits"] or ("bounded" if disturbance or navigation else "none")
    if dynamics not in ("bounded", "none"):
        raise ValueError("Unknown state limit mode")
    result["state_limits"] = dynamics
    if result["config"] is None:
        config = Quadrotor.Config()
        if dynamics == "bounded":
            config = replace(config, action_bodyrate=(1.5 * 9.81,) * 2, action_thrust=(1.5 * 9.81,) * 2)
        result["config"] = asdict(config)
    else:
        result["config"] = asdict(Quadrotor.Config(**result["config"]))
    defaults = {
        "physics_dt": 0.03 if disturbance or heading or profile == "navigation" else 0.005,
        "target": (12, 0, 0) if navigation else ((15, 0, 1.5) if heading else (1, 0, 1.5)),
        "position_mean": (2.2, 0, 2)
        if navigation
        else ((15, 0, 2) if disturbance else ((15, 0, 1) if heading else (1, 0, 1.5))),
        "position_half": (0, 25, 0.2)
        if navigation
        else ((0, 0, 0) if disturbance else ((10, 10, 0.2) if heading else (1, 1, 0.5))),
        "velocity_half": (8, 8, 6) if disturbance else (0, 0, 0),
        "angular_velocity_half": (5, 5, 5) if disturbance else (0, 0, 0),
    }
    for name, value in defaults.items():
        if result[name] is None:
            result[name] = value
    return result


def clip_state(state, state_limits):
    """Project extreme states to the configured simulation limits."""
    import torch

    if state_limits != "bounded":
        return state
    return torch.cat(
        (
            state[:, :2].clamp(-100, 100),
            state[:, 2:3].clamp(0, 20),
            state[:, 3:7],
            state[:, 7:10].clamp(-20, 20),
            state[:, 10:13].clamp(-10, 10),
        ),
        dim=1,
    )
