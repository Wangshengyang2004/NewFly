# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Native SAPO adaptation of Xing et al.; see CITATION.md.

Retain the flight actor/visual encoders for comparisons. The algorithm uses
squashed stochastic actions, normalized entropy, automatic temperature tuning,
independent SiLU/LayerNorm value heads and no target networks. Actor endpoints
use the ensemble mean; detached TD(lambda) targets use its minimum.
"""

from .shac import create_value_network, lambda_returns


class SAPO:
    """Learn an entropy-regularized analytic policy and two soft state values."""

    def __init__(self, actor, observation, settings):
        import torch
        from torch import nn

        class Values(nn.Module):
            def __init__(self):
                super().__init__()
                self.heads = nn.ModuleList(
                    create_value_network(
                        actor, observation, settings["critic_hidden"], activation="silu", layer_norm=True
                    )
                    for _ in range(2)
                )

            def forward(self, obs):
                return torch.stack([head(obs) for head in self.heads], -1)

        if actor.configuration["distribution"] != "tanh_normal":
            raise ValueError("SAPO requires a tanh_normal actor")
        self.settings = settings
        self.critic = Values()
        self.optimizer = torch.optim.AdamW(
            self.critic.parameters(), lr=settings["critic_learning_rate"], weight_decay=0
        )
        self.log_alpha = torch.tensor(settings["initial_temperature"], device=observation["state"].device).log()
        self.log_alpha.requires_grad_()
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=settings["temperature_learning_rate"])
        self.target_entropy = -2.0  # Four normalized action components: -dim(A)/2.
        self.buffer = None

    def rollout(self, actor, environment, observation, *, horizon, discount, stochastic, checkpoint_actor, sum_rewards):
        """Backpropagate normalized policy entropy, rewards and mean endpoint values."""
        import torch
        from torch.func import functional_call
        from torch.utils.checkpoint import checkpoint

        if not stochastic or not sum_rewards:
            raise ValueError("SAPO requires --stochastic and --sum-rewards")
        parameters = {key: value.detach() for key, value in self.critic.named_parameters()}
        alpha = self.log_alpha.detach().exp()
        observations, rewards, entropies, values, dones, masks = [], [], [], [], [], []
        weight = torch.ones(environment.num_envs, device=environment.device)
        total, bootstraps = torch.zeros_like(weight), torch.zeros_like(weight)
        for step in range(horizon):
            observations.append({key: value.detach().clone() for key, value in observation.items()})
            action, log_prob = (
                checkpoint(actor, observation, deterministic=False, return_log_prob=True, use_reentrant=False)
                if checkpoint_actor
                else actor(observation, deterministic=False, return_log_prob=True)
            )
            entropy = -log_prob
            normalized_entropy = (entropy + abs(self.target_entropy)) / (2 * abs(self.target_entropy))
            observation, reward, terminal, timeout, info = environment.step(action)
            valid = ~terminal & info["active"]
            endpoint = {
                key: torch.where(valid.reshape((-1,) + (1,) * (value.ndim - 1)), value, 0)
                for key, value in info["terminal_observation"].items()
            }
            boundary = timeout | (step == horizon - 1)
            with torch.set_grad_enabled(step == horizon - 1 or bool(timeout.any())):
                pair = functional_call(self.critic, parameters, (endpoint,))
            pair = torch.where(valid[:, None], pair, 0)
            bootstrap = torch.where(boundary, discount * weight * pair.mean(-1), 0)
            augmented = reward + alpha * normalized_entropy * info["active"]
            total = total + weight * augmented + bootstrap
            bootstraps = bootstraps + bootstrap.detach()
            weight = torch.where(terminal | timeout, 1.0, weight * discount)
            rewards.append(augmented.detach())
            entropies.append(entropy.detach())
            values.append(pair.detach().min(-1).values)
            dones.append(terminal | timeout | ~info["active"])
            masks.append(info["active"])
        targets = lambda_returns(
            torch.stack(rewards),
            torch.stack(values),
            torch.stack(dones),
            discount=discount,
            trace_lambda=self.settings["trace_lambda"],
        )
        active = torch.cat(masks)
        self.buffer = (
            {key: torch.cat([obs[key] for obs in observations]) for key in observations[0]},
            targets.flatten(),
            active,
        )
        self.entropy = torch.cat(entropies)[active].mean()
        self.bootstrap_mean = float(bootstraps.mean())
        return -total.mean()

    def update(self):
        """Fit both independent critics and adjust temperature using raw entropy."""
        import torch

        observation, targets, active = self.buffer
        indices = active.nonzero(as_tuple=True)[0]
        self.alpha_optimizer.zero_grad(set_to_none=True)
        temperature_loss = self.log_alpha.exp() * (self.entropy - self.target_entropy)
        temperature_loss.backward()
        self.alpha_optimizer.step()
        losses, norms = [], []
        for _ in range(self.settings["critic_iterations"]):
            order = indices[torch.randperm(len(indices), device=indices.device)]
            for batch in order.tensor_split(min(self.settings["critic_batches"], len(indices))):
                self.optimizer.zero_grad(set_to_none=True)
                size = self.settings.get("critic_microbatch_size") or len(batch)
                total = torch.zeros((), device=targets.device)
                for chunk in batch.split(size):
                    prediction = self.critic({key: value[chunk] for key, value in observation.items()})
                    loss = (prediction - targets[chunk, None]).square().sum() / len(batch)
                    loss.backward()
                    total += loss.detach()
                norm = torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5, error_if_nonfinite=True)
                self.optimizer.step()
                losses.append(total)
                norms.append(norm.detach())
        self.buffer = None
        return {
            "critic_loss": float(torch.stack(losses).mean()),
            "critic_gradient_norm": float(torch.stack(norms).mean()),
            "critic_target_mean": float(targets[indices].mean()),
            "actor_bootstrap_mean": self.bootstrap_mean,
            "policy_entropy": float(self.entropy),
            "entropy_temperature": float(self.log_alpha.detach().exp()),
        }

    def state_dict(self):
        """Save both critics, adaptive temperature and their optimizer states."""
        return {
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "log_alpha": self.log_alpha.detach().clone(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
        }

    def load_state_dict(self, saved):
        import torch

        self.critic.load_state_dict(saved["critic"])
        self.optimizer.load_state_dict(saved["optimizer"])
        with torch.no_grad():
            self.log_alpha.copy_(saved["log_alpha"])
        self.alpha_optimizer.load_state_dict(saved["alpha_optimizer"])
