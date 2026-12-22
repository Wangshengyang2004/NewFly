# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Resolve the environment contract once for construction, training, and replay."""

import json
import math
from dataclasses import asdict, dataclass, fields
from enum import StrEnum
from pathlib import Path

import numpy as np

from newton.quadrotor import Quadrotor

from .defaults import resolve_defaults


class Profile(StrEnum):
    """Identify the frozen observation and reward equations."""

    HOVER = "hover"
    HOVER_VISUAL = "hover_visual"
    HOVER_EGO = "hover_ego"
    HOVER_EGO_VISUAL = "hover_ego_visual"
    HOVER_HEADING = "hover_heading"
    NAVIGATION = "navigation"
    NAVIGATION_HIGH_RES = "navigation_high_res"


@dataclass
class EnvironmentConfig:
    """Serializable task and simulation settings, excluding execution device and batch size."""

    profile: str = "hover"
    config: dict | Quadrotor.Config | None = None
    physics_dt: float | None = None
    control_dt: float = 0.03
    delay_steps: int = 2
    state_limits: str | None = None
    integrator: str = "euler"
    integration_version: str = "held-force-v1"
    task_version: str = "native-v2"
    action_type: str = "bodyrate"
    max_episode_steps: int = 256
    auto_reset: bool = True
    target: tuple | None = None
    position_mean: tuple | None = None
    position_half: tuple | None = None
    velocity_half: tuple | None = None
    angular_velocity_half: tuple | None = None
    bounds: tuple = ((-30.0, -20.0, 0.0), (30.0, 20.0, 8.0))
    radius: float = 0.1
    scene: str | None = None
    scenes: tuple | None = None
    reset_states: tuple | None = None
    target_speed: tuple | None = None
    target_speed_sampling: str = "area"
    target_center: tuple = (30.0, 0.0, 2.0)
    navigation_exit_bounds: tuple | None = None
    collision_refine_steps: int = 0
    collision_reset: bool = True


def resolve_configuration(values=None, *, training=False):
    """Resolve explicit configuration fields and fill omitted defaults.

    Training presets apply only to omitted settings. Saved configurations always
    win. Task advancement uses the current explicit lifecycle contract.
    Returned dictionaries can construct an environment directly and round-trip JSON.
    """
    supplied = {} if values is None else dict(values)
    unknown = supplied.keys() - {field.name for field in fields(EnvironmentConfig)}
    if unknown:
        raise ValueError(f"Unknown environment settings: {sorted(unknown)}")
    supplied = {key: value for key, value in supplied.items() if value is not None}
    raw_profile = supplied.get("profile", "hover")
    if raw_profile in ("hover_raw", "disturbance"):
        raise ValueError(
            f"Profile {raw_profile!r} was removed; use one of {[p.value for p in Profile]} instead."
        )
    profile = Profile(raw_profile)
    if training:
        defaults = {
            "task_version": "native-v2",
            "max_episode_steps": 768 if profile.value.startswith("navigation") else 256,
            "collision_refine_steps": 5 if profile == Profile.NAVIGATION else 0,
            "collision_reset": profile != Profile.NAVIGATION,
        }
        supplied = {**defaults, **supplied}
    result = asdict(EnvironmentConfig(**supplied))
    result["profile"] = profile.value
    result = resolve_defaults(result)
    for name, enum in (("integrator", Quadrotor.Integrator), ("action_type", Quadrotor.Action)):
        value = result[name]
        result[name] = (enum[value.upper()] if isinstance(value, str) else enum(value)).name.lower()
    if result["task_version"] not in ("native-v2", "field-v1"):
        raise ValueError("Unknown task_version")
    if result["task_version"] == "field-v1" and (
        profile != Profile.NAVIGATION or result["delay_steps"] != 2 or result["collision_refine_steps"] != 0
    ):
        raise ValueError("field-v1 requires navigation, two command delays and no collision refinement")
    if result["integration_version"] != "held-force-v1":
        raise ValueError("Unsupported integration_version; coupled RK4 is not implemented")
    h, period = result["physics_dt"], result["control_dt"]
    if not all(math.isfinite(value) and value > 0 for value in (h, period)):
        raise ValueError("physics_dt and control_dt must be positive and finite")
    if round(period / h) < 1 or not math.isclose(round(period / h) * h, period, abs_tol=1e-9):
        raise ValueError("control_dt must be an integer multiple of physics_dt")
    # Navigation reward coefficients assume a 30 ms control period.
    if profile.value.startswith("navigation") and not math.isclose(period, 0.03, abs_tol=1e-9):
        raise ValueError("The navigation reward contract requires control_dt=0.03")
    if not isinstance(result["delay_steps"], int) or result["delay_steps"] < 0:
        raise ValueError("delay_steps must be a nonnegative integer")
    if result["max_episode_steps"] < 1 or not math.isfinite(result["radius"]) or result["radius"] < 0:
        raise ValueError("max_episode_steps must be positive and radius nonnegative")
    if result["collision_refine_steps"] not in (0, 5):
        raise ValueError("collision_refine_steps must be 0 or 5")
    for name in ("target", "position_mean", "position_half", "velocity_half", "angular_velocity_half", "bounds"):
        array = np.asarray(result[name], dtype=np.float32)
        if array.shape != ((2, 3) if name == "bounds" else (3,)) or not np.isfinite(array).all():
            raise ValueError(f"Invalid {name} shape or nonfinite values")
        if name.endswith("half") and (array < 0).any():
            raise ValueError("reset half widths must be nonnegative")
        if name == "bounds" and not (array[1] > array[0]).all():
            raise ValueError("bounds must contain increasing limits")
        result[name] = array.tolist()
    if result["scene"] is not None:
        result["scene"] = str(Path(result["scene"]).resolve())
    if result["scenes"] is not None:
        if result["scene"] is not None or not result["scenes"]:
            raise ValueError("Specify either scene or a nonempty scenes list")
        result["scenes"] = [str(Path(path).resolve()) for path in result["scenes"]]
    if result["target_speed_sampling"] not in ("area", "uniform"):
        raise ValueError("target_speed_sampling must be area or uniform")
    if result["target_speed"] is not None:
        low, high = result["target_speed"]
        if not 0 <= low <= high or high <= 0 or not math.isfinite(high):
            raise ValueError("target_speed requires nonnegative increasing limits and positive maximum")
    if result["navigation_exit_bounds"] is not None:
        limits = np.asarray(result["navigation_exit_bounds"], dtype=np.float32)
        if limits.shape != (2, 2) or not np.isfinite(limits).all() or not (limits[1] > limits[0]).all():
            raise ValueError("navigation_exit_bounds requires increasing finite XY limits")
    center = np.asarray(result["target_center"], dtype=np.float32)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("target_center must contain three finite coordinates")
    if result["reset_states"] is not None:
        if not result["reset_states"]:
            raise ValueError("reset_states must not be empty")
        for distribution in result["reset_states"]:
            if set(distribution) != {"position", "orientation", "velocity", "angular_velocity"}:
                raise ValueError("reset_states requires position, orientation, velocity and angular_velocity")
            for interval in distribution.values():
                if set(interval) != {"mean", "half"}:
                    raise ValueError("Each reset interval requires mean and half")
                for name, value in interval.items():
                    vector = np.asarray(value, dtype=np.float32)
                    if vector.shape != (3,) or not np.isfinite(vector).all() or (name == "half" and (vector < 0).any()):
                        raise ValueError("Reset intervals require finite vectors and nonnegative half widths")
    return json.loads(json.dumps(result))
