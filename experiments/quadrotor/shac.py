# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Short-horizon actor-critic with differentiable terminal state values.

The rollout recipe is adapted from VisFly; see CITATION.md. This implementation
uses the state-value SHAC objective of Xu et al. (ICLR 2022), a frozen target
critic with input gradients, and on-policy TD(lambda) value regression.
"""

from copy import deepcopy


def lambda_returns(rewards, next_values, done, *, discount, trace_lambda):
    """Compute detached TD(lambda) targets without crossing episode resets.

    Inputs have shape [time, agents]. ``next_values`` must be zero at true
    termination and use the pre-reset state at time limits. ``done`` includes
    both termination and time limits. The last sample bootstraps at the horizon.
    """
    import torch

    with torch.no_grad():
        tail = next_values[-1]
        targets = []
        for step in reversed(range(len(rewards))):
            continuation = torch.where(
                done[step], next_values[step], (1 - trace_lambda) * next_values[step] + trace_lambda * tail
            )
            tail = rewards[step] + discount * continuation
            targets.append(tail)
        return torch.stack(targets[::-1])


def create_value_network(actor, observation, hidden, *, activation="elu", layer_norm=False):
    """Create independent state/depth value features and an ELU value head.

    Feature extractors start as copies of the actor's extractors and subsequently
    train independently. No parameters or optimizer state are shared.
    """
    import torch
    from torch import nn

    class ValueNetwork(nn.Module):
        """Regress state/depth values with features independent of the actor."""

        def __init__(self, actor, observation, hidden):
            super().__init__()
            self.state_extractor = deepcopy(actor.state_extractor)
            self.depth_extractor = deepcopy(actor.depth_extractor) if hasattr(actor, "depth_extractor") else None
            self.feature_order = actor.configuration["feature_order"]
            with torch.no_grad():
                width = self.features(observation).shape[-1]
            layers = []
            for size in hidden:
                layers.append(nn.Linear(width, size))
                if layer_norm:
                    layers.append(nn.LayerNorm(size))
                layers.append({"elu": nn.ELU, "silu": nn.SiLU}[activation]())
                width = size
            layers.append(nn.Linear(width, 1))
            self.value = nn.Sequential(*layers).to(observation["state"].device)
            # Begin with the reward-only objective before fitting continuation values.
            nn.init.zeros_(self.value[-1].weight)
            nn.init.zeros_(self.value[-1].bias)

        def features(self, observation):
            """Extract state and optional depth features in the policy's saved order."""
            state = self.state_extractor(observation["state"])
            if self.depth_extractor is None:
                return state
            extracted = {"state": state, "depth": self.depth_extractor(observation["depth"])}
            return torch.cat([extracted[name] for name in self.feature_order], dim=-1)

        def forward(self, observation):
            """Return one unbounded discounted value per observation."""
            return self.value(self.features(observation)).squeeze(-1)

    return ValueNetwork(actor, observation, hidden)


class SHAC:
    """Own value learning and short-window actor objectives for native flights."""

    def __init__(self, actor, observation, settings):
        import torch

        self.settings = settings
        self.critic = create_value_network(actor, observation, settings["critic_hidden"])
        self.target = deepcopy(self.critic).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=settings["critic_learning_rate"])
        self.buffer = None

    def rollout(self, actor, environment, observation, *, horizon, discount, stochastic, checkpoint_actor, sum_rewards):
        """Differentiate rewards and target values through pre-reset flight states."""
        import torch
        from torch.utils.checkpoint import checkpoint

        weight = torch.ones(environment.num_envs, device=environment.device)
        total = torch.zeros_like(weight)
        observations, rewards, values, dones, active = [], [], [], [], []
        bootstraps = []
        buffer_device = "cpu" if self.settings.get("critic_buffer_device") == "cpu" else environment.device
        for step in range(horizon):
            observations.append({name: tensor.detach().to(buffer_device) for name, tensor in observation.items()})
            action = (
                checkpoint(actor, observation, deterministic=not stochastic, use_reentrant=False)
                if checkpoint_actor
                else actor(observation, deterministic=not stochastic)
            )
            observation, reward, terminal, timeout, info = environment.step(action)
            # Never bootstrap from the reset observation or beyond true termination.
            valid = ~terminal & info["active"]
            next_observation = {
                name: torch.where(valid.reshape((-1,) + (1,) * (tensor.ndim - 1)), tensor, 0)
                for name, tensor in info["terminal_observation"].items()
            }
            next_value = self.target(next_observation)
            next_value = torch.where(valid, next_value, 0)
            boundary = timeout | (step == horizon - 1)
            bootstrap = torch.where(boundary, discount * weight * next_value, 0)
            total = total + weight * reward + bootstrap
            weight = torch.where(terminal | timeout, 1.0, weight * discount)
            rewards.append(reward.detach())
            values.append(next_value.detach())
            dones.append(terminal | timeout | ~info["active"])
            active.append(info["active"])
            bootstraps.append(bootstrap.detach())
        targets = lambda_returns(
            torch.stack(rewards),
            torch.stack(values),
            torch.stack(dones),
            discount=discount,
            trace_lambda=self.settings["trace_lambda"],
        )
        self.buffer = (
            {name: torch.cat([sample[name] for sample in observations]) for name in observations[0]},
            targets.flatten(),
            torch.cat(active),
        )
        self.bootstrap_mean = float(torch.stack(bootstraps).sum(dim=0).mean())
        return -total.mean() / (1 if sum_rewards else horizon)

    def update(self):
        """Fit detached on-policy targets, then Polyak-update the frozen critic."""
        import torch
        from torch import nn

        observation, targets, active = self.buffer
        indices = active.nonzero(as_tuple=False).flatten()
        if not len(indices):
            raise RuntimeError("SHAC rollout contains no active transitions")
        losses, norms = [], []
        # Atomic CNN backward reductions otherwise make resumed critic updates drift.
        with torch.backends.cudnn.flags(
            enabled=torch.backends.cudnn.enabled,
            benchmark=False,
            deterministic=True,
            allow_tf32=torch.backends.cudnn.allow_tf32,
        ):
            for _ in range(self.settings["critic_iterations"]):
                order = indices[torch.randperm(len(indices), device=indices.device)]
                for batch in order.tensor_split(min(self.settings["critic_batches"], len(indices))):
                    self.optimizer.zero_grad(set_to_none=True)
                    size = self.settings.get("critic_microbatch_size") or len(batch)
                    batch_loss = torch.zeros((), device=targets.device)
                    for chunk in batch.split(size):
                        stored_chunk = chunk.to(observation["state"].device)
                        prediction = self.critic(
                            {name: tensor[stored_chunk].to(targets.device) for name, tensor in observation.items()}
                        )
                        # Accumulate the logical batch mean; clip and step only once.
                        loss = (prediction - targets[chunk]).square().sum() / len(batch)
                        loss.backward()
                        batch_loss = batch_loss + loss.detach()
                    norm = nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5, error_if_nonfinite=True)
                    self.optimizer.step()
                    losses.append(batch_loss)
                    norms.append(norm.detach())
        with torch.no_grad():
            for target, source in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                target.lerp_(source, self.settings["target_tau"])
        self.buffer = None
        return {
            "critic_loss": float(torch.stack(losses).mean()),
            "critic_gradient_norm": float(torch.stack(norms).mean()),
            "critic_target_mean": float(targets[indices].mean()),
            "actor_bootstrap_mean": self.bootstrap_mean,
        }

    def state_dict(self):
        """Save both value networks and their optimizer for exact resumption."""
        return {
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, saved):
        """Restore all value-learning state without altering actor weights."""
        self.critic.load_state_dict(saved["critic"])
        self.target.load_state_dict(saved["target"])
        self.optimizer.load_state_dict(saved["optimizer"])
