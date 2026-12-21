# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2024 SJTU-ViSYS-team
# SPDX-License-Identifier: Apache-2.0 AND MIT

"""Deterministic short-horizon Q-critic training adapted from VisFly.

This adapts the BPTT-derived training recipe cited in CITATION.md, including
shared online actor/critic features, sampled target actions, stopped terminal Q
values, reward-sign-dependent twin-Q selection, and finite-window returns.
It is distinct from state-value SHAC.
"""

from copy import deepcopy

from .optimization import create_optimizer


def reference_returns(rewards, values, done, terminal, *, discount=0.99, trace=0.95):
    """Compute the reference finite-window TD(lambda) recursion without resets leaking."""
    import torch

    with torch.no_grad():
        a = torch.zeros_like(rewards[0])
        b = values[-1] * ~done[-1]
        weight = torch.ones_like(a)
        result = []
        for t in reversed(range(len(rewards))):
            active = ~done[t]
            weight = weight * trace * active + done[t]
            a = active * (trace * discount * a + discount * values[t] + (1 - weight) / (1 - trace) * rewards[t])
            b = discount * (values[t] * done[t] * ~terminal[t] + b * active) + rewards[t]
            result.append((1 - trace) * a + weight * b)
        return torch.stack(result[::-1])


class QSHAC:
    """Fit twin Q heads with shared actor features and deterministic reward rollouts."""

    def __init__(self, actor, observation, settings):
        import torch
        from torch import nn

        class TwinQ(nn.Module):
            def __init__(self):
                super().__init__()
                self.state = actor.state_extractor
                self.depth = actor.depth_extractor if hasattr(actor, "depth_extractor") else None
                with torch.no_grad():
                    width = self.features(observation).shape[-1] + 4
                self.heads = nn.ModuleList()
                for _ in range(2):
                    layers, previous = [], width
                    for hidden in settings["critic_hidden"]:
                        layers.extend((nn.Linear(previous, hidden), nn.LeakyReLU()))
                        previous = hidden
                    layers.append(nn.Linear(previous, 1))
                    self.heads.append(nn.Sequential(*layers))

            def features(self, obs):
                features = {"state": self.state(obs["state"])}
                if self.depth is not None:
                    features["depth"] = self.depth(obs["depth"])
                return torch.cat([features[key] for key in actor.configuration["feature_order"] if key in features], -1)

            def forward(self, obs, action):
                features = torch.cat((self.features(obs), action), -1)
                return torch.cat([head(features) for head in self.heads], -1)

        self.settings = settings
        self.critic = TwinQ().to(observation["state"].device)
        self.target = deepcopy(self.critic).requires_grad_(False).eval()
        self.optimizer = create_optimizer(
            self.critic.parameters(), name=settings.get("optimizer", "adam"), lr=settings["critic_learning_rate"]
        )
        self.buffer = None

    def rollout(self, actor, environment, observation, *, horizon, discount, stochastic, checkpoint_actor, sum_rewards):
        """Backpropagate deterministic flight rewards; keep all terminal Q values detached."""
        import torch
        from torch.utils.checkpoint import checkpoint

        if stochastic:
            raise ValueError("Q-SHAC requires deterministic actor rollouts; omit --stochastic")
        if not sum_rewards:
            raise ValueError("Q-SHAC requires the time-summed objective; supply --sum-rewards")
        observations, actions, rewards, values, dones, terminals, masks = [], [], [], [], [], [], []
        weight = torch.ones(environment.num_envs, device=environment.device)
        total = torch.zeros_like(weight)
        bootstraps = []
        for step in range(horizon):
            observations.append({k: v.detach().clone() for k, v in observation.items()})
            action = checkpoint(actor, observation, use_reentrant=False) if checkpoint_actor else actor(observation)
            observation, reward, terminal, timeout, info = environment.step(action)
            # The opt-in gradient ablation preserves every other Q-SHAC choice.
            with torch.set_grad_enabled(self.settings.get("attached_bootstrap", False)):
                next_observation = observation
                if self.settings.get("timeout_bootstrap", "reset") == "terminal":
                    next_observation = {
                        name: torch.where(
                            (timeout & ~terminal).reshape((-1,) + (1,) * (value.ndim - 1)),
                            info["terminal_observation"][name],
                            value,
                        )
                        for name, value in observation.items()
                    }
                pair = self.target(next_observation, actor(next_observation, deterministic=False))
                next_value = pair.min(-1).values if reward.mean() >= 0 else pair.max(-1).values
                bootstrap = discount * weight * next_value * ((timeout | (step == horizon - 1)) & ~terminal)
            total = total + weight * reward + bootstrap
            weight = torch.where(terminal | timeout, 1.0, weight * discount)
            actions.append(action.detach())
            rewards.append(reward.detach())
            values.append(next_value.detach())
            dones.append(terminal | timeout)
            terminals.append(terminal)
            masks.append(info["active"])
            bootstraps.append(bootstrap.detach())
        returns = reference_returns(
            torch.stack(rewards),
            torch.stack(values),
            torch.stack(dones),
            torch.stack(terminals),
            discount=self.settings["critic_discount"],
            trace=self.settings["trace_lambda"],
        )
        self.buffer = (
            {k: torch.cat([o[k] for o in observations]) for k in observations[0]},
            torch.cat(actions),
            returns.flatten(),
            torch.cat(masks),
        )
        self.bootstrap_mean = float(torch.stack(bootstraps).sum(0).mean())
        self.reward_loss = float(-total.detach().mean()) + self.bootstrap_mean
        return -total.mean()

    def update(self):
        """Fit shared features and Q heads; update the frozen target after each optimizer step."""
        import torch

        obs, actions, returns, active = self.buffer
        indices = active.nonzero(as_tuple=True)[0]
        if not len(indices):
            raise RuntimeError("Q-SHAC has no active transitions")
        losses, norms = [], []
        for _ in range(self.settings["critic_iterations"]):
            self.optimizer.zero_grad(set_to_none=True)
            total = torch.zeros((), device=returns.device)
            size = self.settings.get("critic_microbatch_size") or len(indices)
            for chunk in indices.split(size):
                prediction = self.critic({k: v[chunk] for k, v in obs.items()}, actions[chunk])
                loss = (prediction - returns[chunk, None]).square().sum() / len(indices)
                loss.backward()
                total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5, error_if_nonfinite=True)
            self.optimizer.step()
            with torch.no_grad():
                for target, source in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                    target.lerp_(source, self.settings["target_tau"])
            losses.append(total)
            norms.append(norm.detach())
        self.buffer = None
        return {
            "critic_loss": float(torch.stack(losses).mean()),
            "critic_gradient_norm": float(torch.stack(norms).mean()),
            "critic_target_mean": float(returns[indices].mean()),
            "actor_bootstrap_mean": self.bootstrap_mean,
            "actor_reward_loss": self.reward_loss,
        }

    def state_dict(self):
        """Save both Q networks and optimizer state."""
        return {
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }

    def load_state_dict(self, saved):
        """Restore a matching Q-SHAC checkpoint."""
        self.critic.load_state_dict(saved["critic"])
        self.target.load_state_dict(saved["target"])
        self.optimizer.load_state_dict(saved["optimizer"])
