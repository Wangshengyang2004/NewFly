# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""State observations and rewards for the frozen hover task variants."""

from ..config import Profile


def observation(state, wind, target, profile):
    """Compute hover features without changing flight or task memory."""
    import torch

    position, quaternion = state[:, :3], state[:, 3:7]
    velocity, rate = state[:, 7:10] + wind, state[:, 10:13]
    if profile == Profile.HOVER_RAW:
        value = torch.cat((position, quaternion, velocity, rate), dim=1)
    elif profile in (Profile.HOVER_EGO, Profile.HOVER_EGO_VISUAL):
        # Ego-centric hover: scalar distance to target + IMU attitude & body rate;
        # no privileged position vector or world-frame linear velocity.
        distance = (target - position).norm(dim=1, keepdim=True) / 10
        zeros_2 = torch.zeros_like(position[:, :2])
        zeros_3 = torch.zeros_like(velocity)
        value = torch.cat((distance, zeros_2, quaternion, zeros_3, rate / 10), dim=1)
    else:
        relative = position if profile == Profile.DISTURBANCE else target - position
        if profile == Profile.HOVER_HEADING:
            w, x, y, z = quaternion.unbind(dim=1)
            yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

            def heading(value):
                a, b, c = value.unbind(dim=1)
                return torch.stack((yaw.cos() * a + yaw.sin() * b, -yaw.sin() * a + yaw.cos() * b, c), dim=1)

            relative, velocity = heading(relative), heading(velocity)
        value = torch.cat((relative / 10, quaternion, velocity / 10, rate / 10), dim=1)
    return {"state": value}


def reward(state, wind, target, profile):
    """Compute the selected hover reward."""
    import torch

    velocity = (state[:, 7:10] + wind).norm(dim=1)
    rate = state[:, 10:13].norm(dim=1)
    if profile == Profile.DISTURBANCE:
        return -0.002 * velocity - 0.002 * rate
    distance = (state[:, :3] - target).norm(dim=1)
    if profile == Profile.HOVER_HEADING:
        return 0.1 - distance / 180 - 0.002 * velocity - 0.01 * rate
    identity = torch.tensor((1, 0, 0, 0), device=state.device)
    attitude = (state[:, 3:7] - identity).norm(dim=1)
    return 0.1 - distance / 90 - 0.00001 * attitude - 0.002 * velocity - 0.002 * rate
