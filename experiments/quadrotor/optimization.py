# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Sample-based optimizer scheduling independent of training batch size."""

import math


class MuonAdamW:
    """Use native Muon for matrices and AdamW for convolution kernels and biases.

    Match Muon's update RMS to AdamW so both partitions use the same learning
    rate. Actor and critic construct separate instances, including independent
    momentum for their shared encoder parameters.
    """

    def __init__(self, parameters, *, lr, weight_decay):
        import torch

        parameters = list(parameters)
        groups = parameters if isinstance(parameters[0], dict) else [{"params": parameters}]
        matrices, others = [], []
        for group in groups:
            params = list(group["params"])
            for selected, target in ((True, matrices), (False, others)):
                partition = [p for p in params if (p.ndim == 2) == selected]
                if partition:
                    target.append({**group, "params": partition})
        self.optimizers = []
        if matrices:
            self.optimizers.append(
                torch.optim.Muon(matrices, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw")
            )
        if others:
            self.optimizers.append(torch.optim.AdamW(others, lr=lr, weight_decay=weight_decay))

    @property
    def param_groups(self):
        """Expose live groups for the common sample-based scheduler."""
        return [group for optimizer in self.optimizers for group in optimizer.param_groups]

    def zero_grad(self, set_to_none=True):
        """Clear both partitions before the shared backward pass."""
        for optimizer in self.optimizers:
            optimizer.zero_grad(set_to_none=set_to_none)

    def step(self):
        """Apply each partition's optimizer once."""
        for optimizer in self.optimizers:
            optimizer.step()

    def state_dict(self):
        """Persist Muon momentum and AdamW moments together."""
        return {"format": "quadrotor.muon-adamw.v1", "optimizers": [o.state_dict() for o in self.optimizers]}

    def load_state_dict(self, saved):
        """Restore both partitions without changing their parameter ownership."""
        if saved["format"] != "quadrotor.muon-adamw.v1":
            raise ValueError("Unsupported Muon optimizer state")
        for optimizer, state in zip(self.optimizers, saved["optimizers"], strict=True):
            optimizer.load_state_dict(state)


def create_optimizer(parameters, *, name, lr, weight_decay=0, adamw=True):
    """Construct the selected optimizer while retaining historical Adam defaults."""
    import torch

    if name == "muon":
        return MuonAdamW(parameters, lr=lr, weight_decay=weight_decay)
    if name != "adam":
        raise ValueError(f"Unknown optimizer: {name}")
    optimizer = torch.optim.AdamW if adamw else torch.optim.Adam
    return optimizer(parameters, lr=lr, weight_decay=weight_decay)


def learning_rate_factor(samples, *, schedule, final_factor, half_period_samples):
    """Return a constant factor or a cosine with an explicit sample half period."""
    if schedule == "constant":
        return 1.0
    phase = math.pi * samples / half_period_samples
    return final_factor + (1 - final_factor) * (1 + math.cos(phase)) / 2


def update_learning_rates(optimizer, rates, factor):
    """Scale each parameter group's initial rate without losing encoder ratios."""
    for group, rate in zip(optimizer.param_groups, rates, strict=True):
        group["lr"] = rate * factor
