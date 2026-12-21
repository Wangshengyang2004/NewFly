# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Field navigation reward adapted from VisFly (MIT); see CITATION.md.

Preserve the December field recipe's literal Smooth L1 arguments and gradient
boundaries. Geometry comes from native Newton scene queries. Commands come from
the flight delay buffer, so reset, checkpoint recovery and truncation share the
same history as the controller.
"""


def reward_field(state, wind, acceleration, target, points, history):
    """Evaluate bounded obstacle costs and successive normalized command changes."""
    import torch
    from torch.nn import functional as F

    velocity = state[:, 7:10] + wind
    speed = velocity.norm(dim=1)
    error = (velocity - target).norm(dim=1)
    # The historical helper's second argument is a target, not its beta keyword.
    velocity_cost = F.smooth_l1_loss(error, (speed / 6).clamp_min(1), reduction="none")
    w, x, y, z = state[:, 3:7].unbind(dim=1)
    forward = torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)), dim=1)
    alignment = ((velocity / (speed[:, None] + 1e-6)) * forward).sum(dim=1) * speed
    vector = points.detach() - state[:, :3]
    distance = vector.norm(dim=1)
    direction = (vector / (distance[:, None] + 1e-6)).detach()
    clearance = (distance - 0.1).abs()
    weight = (1 - clearance.detach()).clamp_min(0)
    approach = (velocity * direction).sum(dim=1).clamp_min(0)
    command_change = (history[:, :4] - history[:, 4:8]).norm(dim=1)
    return (
        0.1
        - 0.025 * velocity_cost
        - 0.005 * state[:, 10:13].norm(dim=1)
        - 0.002 * acceleration.norm(dim=1).pow(1.3)
        + 0.005 * alignment
        - 0.006 / 0.03 * command_change
        - 0.6 * approach * weight
        - 0.6 * (6 * 0.005 / (clearance + 0.005))
    )
