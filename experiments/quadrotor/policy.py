# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Torch state/depth flight actors and native checkpoint exports."""

import math
from copy import deepcopy
from pathlib import Path


class PolicyQuadrotor:
    """Create trainable state/depth actors and load native policy weights.

    .. experimental::

    Methods import PyTorch lazily and return a ``torch.nn.Module``. Checkpoints
    contain tensor weights and explicit network and environment settings.
    """

    @staticmethod
    def create(
        *,
        features: tuple = (64,),
        hidden: tuple = (64, 64),
        activation: str = "relu",
        std_bounds: tuple | None = (0.1, 0.3),
        log_std_bounds: tuple | None = None,
        separate_std: bool = False,
        device: str = "cpu",
        depth: dict | None = None,
        depth_shape: tuple = (1, 12, 16),
        feature_order: tuple = ("state", "depth"),
        distribution: str = "normal",
        preserve_state_initialization: bool = False,
    ):
        """Create a Normal or TanhNormal actor.

        Args:
            features: State feature hidden layer widths.
            hidden: Actor hidden layer widths.
            activation: Hidden activation name.
            std_bounds: Minimum and maximum sampling standard deviation. None
                permits deterministic inference only unless log_std_bounds is set.
            log_std_bounds: Optional bounds for a learned log standard deviation.
                When set, replaces the bounded standard deviation mapping.
            separate_std: Use a separate actor hidden network for the standard
                deviation, initialized as a copy of the mean hidden network.
            device: Torch device.
            depth: Optional plain CNN specification.
            depth_shape: Policy depth tensor dimensions [channel, height, width].
            feature_order: State/depth concatenation order from the checkpoint.
            distribution: ``normal`` clamps its mean; ``tanh_normal`` applies tanh.
            preserve_state_initialization: Retain a fresh state actor's initial
                actions when adding depth. Image fusion starts at zero; every
                parameter remains trainable. Requires a depth extractor.

        Returns:
            Trainable Torch module accepting ``{"state": tensor[N, 13]}``, plus
            ``"depth"`` when a CNN is configured.
            Calling it returns deterministic actions; pass ``deterministic=False``
            for reparameterized samples with the selected action transform.
        """
        import torch
        from torch import nn

        activations = {
            "relu": nn.ReLU,
            "tanh": nn.Tanh,
            "sigmoid": nn.Sigmoid,
            "elu": nn.ELU,
            "silu": nn.SiLU,
            "leaky_relu": nn.LeakyReLU,
        }
        if distribution not in ("normal", "tanh_normal"):
            raise ValueError("Unsupported actor distribution")
        if preserve_state_initialization and depth is None:
            raise ValueError("Preserving state initialization requires a depth extractor")
        if depth is not None and (set(feature_order) != {"state", "depth"} or len(feature_order) != 2):
            raise ValueError("feature_order must contain state and depth once each")
        if activation not in activations:
            raise ValueError(f"Unsupported activation: {activation}")
        if any(not isinstance(width, int) or width < 1 for width in (*features, *hidden)):
            raise ValueError("layer widths must be positive integers")
        if std_bounds is not None and not 0 < std_bounds[0] < std_bounds[1]:
            raise ValueError("std_bounds must be positive and increasing")

        if log_std_bounds is not None and not -100 < log_std_bounds[0] < log_std_bounds[1] < 50:
            raise ValueError("log_std_bounds must be finite and increasing within (-100, 50)")

        def mlp(size, widths):
            layers = []
            for width in widths:
                layers.extend((nn.Linear(size, width), activations[activation]()))
                size = width
            return nn.Sequential(*layers), size

        class Actor(nn.Module):
            def __init__(self):
                super().__init__()
                self.state_extractor, width = mlp(13, features)
                if depth is not None:
                    if set(depth) - {"channel", "kernel_size", "stride", "padding", "layer"}:
                        raise ValueError("Only plain Conv2d/activation depth features are supported")
                    channels = depth["channel"]
                    convolutions = []
                    previous = depth_shape[0]
                    for index, channel in enumerate(channels):

                        def setting(name, index=index):
                            value = depth[name]
                            return value if isinstance(value, int) else value[index]

                        convolutions.extend(
                            (
                                nn.Conv2d(
                                    previous,
                                    channel,
                                    kernel_size=setting("kernel_size"),
                                    stride=setting("stride"),
                                    padding=setting("padding"),
                                ),
                                activations[activation](),
                            )
                        )
                        previous = channel
                    convolutions.append(nn.Flatten(start_dim=1))
                    convolution = nn.Sequential(*convolutions)
                    with torch.no_grad():
                        flattened = convolution(torch.zeros(1, *depth_shape)).shape[1]
                    projection, depth_width = mlp(flattened, depth.get("layer", ()))
                    self.depth_extractor = nn.Sequential(convolution, projection)
                    width += depth_width
                self.mu, width = mlp(width, hidden)
                if separate_std:
                    self.std_mlp = deepcopy(self.mu)
                self._mean_layer = nn.Linear(width, 4)
                self._std_layer = nn.Linear(width, 4)
                self.configuration = {
                    "features": tuple(features),
                    "hidden": tuple(hidden),
                    "activation": activation,
                    "std_bounds": std_bounds,
                    "log_std_bounds": log_std_bounds,
                    "separate_std": separate_std,
                    "depth": depth,
                    "depth_shape": tuple(depth_shape),
                    "feature_order": tuple(feature_order),
                    "distribution": distribution,
                    "preserve_state_initialization": preserve_state_initialization,
                }
                self.environment_configuration = None

            def forward(self, observation, deterministic=True, return_log_prob=False):
                state_features = self.state_extractor(observation["state"])
                if depth is not None:
                    extracted = {"state": state_features, "depth": self.depth_extractor(observation["depth"])}
                    state_features = torch.cat([extracted[name] for name in feature_order], dim=-1)
                latent = self.mu(state_features)
                mean = self._mean_layer(latent)
                if deterministic:
                    return mean.tanh() if distribution == "tanh_normal" else mean.clamp(-1, 1)
                std_latent = self.std_mlp(state_features) if separate_std else latent
                if log_std_bounds is not None:
                    std = self._std_layer(std_latent).clamp(*log_std_bounds).exp()
                elif std_bounds is not None:
                    std = std_bounds[0] + (std_bounds[1] - std_bounds[0]) * torch.sigmoid(
                        self._std_layer(std_latent) + 2
                    )
                else:
                    raise ValueError("Stochastic inference requires explicit std_bounds or log_std_bounds")
                sample = torch.distributions.Normal(mean, std).rsample()
                if return_log_prob:
                    if distribution != "tanh_normal":
                        raise ValueError("Log probabilities require a tanh_normal actor")
                    # Stable change of variables, including samples near saturation.
                    correction = 2 * (math.log(2) - sample - torch.nn.functional.softplus(-2 * sample))
                    log_prob = (torch.distributions.Normal(mean, std).log_prob(sample) - correction).sum(-1)
                    return sample.tanh(), log_prob
                return sample.tanh() if distribution == "tanh_normal" else sample.clamp(-1, 1)

        state_actor = None
        if preserve_state_initialization:
            state_actor = PolicyQuadrotor.create(
                features=features,
                hidden=hidden,
                activation=activation,
                std_bounds=std_bounds,
                log_std_bounds=log_std_bounds,
                separate_std=separate_std,
                device=device,
                distribution=distribution,
            )
        actor = Actor().to(device)
        if state_actor is not None:
            with torch.no_grad():
                weights = actor.state_dict()
                for name, value in state_actor.state_dict().items():
                    target = weights[name]
                    if target.shape == value.shape:
                        target.copy_(value)
                    else:
                        # Only fusion matrices gain columns when depth is added.
                        target.zero_()
                        offset = 0 if feature_order[0] == "state" else target.shape[1] - value.shape[1]
                        target[:, offset : offset + value.shape[1]].copy_(value)
        return actor

    @staticmethod
    def load(path: str | Path, *, device="cpu"):
        """Load a versioned native actor checkpoint."""
        from .checkpoint import load_actor  # noqa: PLC0415

        return load_actor(path, device=device)

    @staticmethod
    def save(path: str | Path, actor, *, environment_configuration: dict):
        """Export actor weights and the resolved environment contract."""
        from .checkpoint import save_actor  # noqa: PLC0415

        save_actor(path, actor, environment_configuration=environment_configuration)
