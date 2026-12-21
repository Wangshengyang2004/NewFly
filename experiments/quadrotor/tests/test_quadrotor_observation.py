# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare native navigation state features with independent Torch equations."""

import importlib.util
import unittest
from types import SimpleNamespace

import warp as wp

from experiments.quadrotor.tasks.observation import observation_navigation


def reference_observation(state, wind, ema, target, fixed_ema):
    """Evaluate heading features and the profile-specific velocity EMA."""
    import torch

    velocity = state[:, 7:10] + wind
    if not fixed_ema:
        ema = 2 / 31 * velocity + 29 / 31 * ema
    w, x, y, z = state[:, 3:7].unbind(dim=1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def heading(value):
        a, b, c = value.unbind(dim=1)
        return torch.stack((yaw.cos() * a + yaw.sin() * b, -yaw.sin() * a + yaw.cos() * b, c), dim=1)

    return torch.cat(
        (
            heading(target.expand_as(velocity)).detach() / 10,
            state[:, 3:7],
            heading(velocity) / 10,
            state[:, 10:13] / 10,
        ),
        dim=1,
    ), ema


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch is optional")
class TestQuadrotorObservation(unittest.TestCase):
    """Exercise state features independently of rendering and flight dynamics."""

    def test_features_and_memory_gradients(self):
        """Preserve feature values, detached targets and recurrent EMA gradients."""
        import torch

        devices = ["cpu"] + (["cuda:0"] if wp.is_cuda_available() and torch.cuda.is_available() else [])
        for device in devices:
            for fixed_ema in (False, True):
                with self.subTest(device=device, fixed_ema=fixed_ema):
                    generator = torch.Generator(device=device).manual_seed(71)
                    states = torch.randn((3, 5, 13), device=device, generator=generator)
                    states[:, :, 3:7] /= states[:, :, 3:7].norm(dim=2, keepdim=True)
                    states.requires_grad_()
                    wind = torch.randn((5, 3), device=device, generator=generator, requires_grad=True)
                    initial_ema = torch.randn((5, 3), device=device, generator=generator, requires_grad=True)
                    target = torch.randn((5, 3), device=device, generator=generator, requires_grad=True)
                    navigation = SimpleNamespace(ema=initial_ema, fixed_ema=fixed_ema)
                    environment = SimpleNamespace(wind=wind, target=target)
                    expected_ema = initial_ema
                    actual_values, expected_values = [], []
                    for state in states:
                        environment.state = state
                        actual, navigation.ema = observation_navigation(
                            environment.state, environment.wind, navigation.ema, environment.target, fixed_ema=fixed_ema
                        )
                        expected, expected_ema = reference_observation(state, wind, expected_ema, target, fixed_ema)
                        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
                        torch.testing.assert_close(navigation.ema, expected_ema, atol=2e-6, rtol=2e-5)
                        actual_values.extend((actual.flatten(), navigation.ema.flatten()))
                        expected_values.extend((expected.flatten(), expected_ema.flatten()))
                    if fixed_ema:
                        self.assertIs(navigation.ema, initial_ema)
                    actual = torch.cat(actual_values)
                    expected = torch.cat(expected_values)
                    weights = torch.linspace(-0.6, 0.8, actual.numel(), device=device)
                    inputs = (states, wind, initial_ema, target)
                    actual_gradients = torch.autograd.grad((actual * weights).sum(), inputs, allow_unused=True)
                    expected_gradients = torch.autograd.grad((expected * weights).sum(), inputs, allow_unused=True)
                    for value, reference in zip(actual_gradients, expected_gradients, strict=True):
                        if reference is None:
                            self.assertIsNone(value)
                        else:
                            torch.testing.assert_close(value, reference, atol=3e-6, rtol=3e-5)
                    environment.state = states[-1].detach()
                    environment.wind = wind.detach()
                    navigation.ema = initial_ema
                    features, navigation.ema = observation_navigation(
                        environment.state, environment.wind, navigation.ema, environment.target, fixed_ema=fixed_ema
                    )
                    self.assertFalse(features.requires_grad)
                    if not fixed_ema:
                        gradient = torch.autograd.grad(navigation.ema.sum(), initial_ema)[0]
                        torch.testing.assert_close(gradient, torch.full_like(initial_ema, 29 / 31))
                    with torch.no_grad():
                        self.assertFalse(
                            observation_navigation(
                                environment.state,
                                environment.wind,
                                navigation.ema,
                                environment.target,
                                fixed_ema=fixed_ema,
                            )[0].requires_grad
                        )


if __name__ == "__main__":
    unittest.main()
