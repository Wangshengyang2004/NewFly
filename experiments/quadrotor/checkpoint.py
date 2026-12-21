# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Versioned actor exports; resumable optimizer state is owned by the trainer."""

from pathlib import Path

from .config import resolve_configuration


def load_actor(path, *, device="cpu"):
    """Load tensor weights and configuration from a native actor export."""
    import torch

    from .policy import PolicyQuadrotor  # noqa: PLC0415

    path = Path(path)
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format") != "quadrotor.policy.v3":
        raise ValueError("Unsupported native quadrotor checkpoint")
    actor = PolicyQuadrotor.create(**payload["configuration"], device=device)
    actor.load_state_dict(payload["state_dict"], strict=True)
    actor.environment_configuration = resolve_configuration(payload["environment_configuration"])
    return actor.eval()


def save_actor(path, actor, *, environment_configuration):
    """Save tensor weights and a complete, versioned simulation/task contract."""
    import torch

    torch.save(
        {
            "format": "quadrotor.policy.v3",
            "configuration": actor.configuration,
            "state_dict": actor.state_dict(),
            "environment_configuration": resolve_configuration(environment_configuration),
        },
        path,
    )
