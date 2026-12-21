# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Zero-order policy optimization baselines: PPO and GRPO.

Both perform detached rollouts (no environment autodiff graph) for fast
apples-to-apples comparison against first-order learners (BPTT, SHAC, Q-SHAC,
ABPT, SAPO, ∇Mimic, ∇PO) in NewFly.
"""

from .shac import create_value_network


def _policy_params(actor, observation):
    """Return ``(mean, std, distribution_name)`` matching ``PolicyQuadrotor``."""
    import torch

    state_features = actor.state_extractor(observation["state"])
    if hasattr(actor, "depth_extractor") and actor.depth_extractor is not None:
        extracted = {"state": state_features, "depth": actor.depth_extractor(observation["depth"])}
        state_features = torch.cat([extracted[name] for name in actor.configuration["feature_order"]], dim=-1)
    latent = actor.mu(state_features)
    mean = actor._mean_layer(latent)
    std_latent = actor.std_mlp(state_features) if actor.configuration.get("separate_std") else latent
    log_std_bounds = actor.configuration.get("log_std_bounds")
    std_bounds = actor.configuration.get("std_bounds")
    if log_std_bounds is not None:
        std = actor._std_layer(std_latent).clamp(*log_std_bounds).exp()
    elif std_bounds is not None:
        std = std_bounds[0] + (std_bounds[1] - std_bounds[0]) * torch.sigmoid(actor._std_layer(std_latent) + 2)
    else:
        std = torch.full_like(mean, 0.2)
    return mean, std, actor.configuration["distribution"]


def sample_action_and_log_prob(actor, observation):
    """Sample ``(applied_action, raw_sample, log_prob)`` without tracking grads."""
    import torch

    with torch.no_grad():
        mean, std, dist_name = _policy_params(actor, observation)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        if dist_name == "tanh_normal":
            action = raw.tanh()
            log_prob = (dist.log_prob(raw) - torch.log(1.0 - action.pow(2) + 1e-6)).sum(dim=-1)
        else:
            action = raw.clamp(-1.0, 1.0)
            log_prob = dist.log_prob(raw).sum(dim=-1)
        return action, raw, log_prob


def evaluate_log_prob_and_entropy(actor, observation, raw_actions):
    """Evaluate ``(log_prob, entropy)`` for ``raw_actions`` with gradients."""
    import torch

    mean, std, dist_name = _policy_params(actor, observation)
    dist = torch.distributions.Normal(mean, std)
    if dist_name == "tanh_normal":
        action = raw_actions.tanh()
        log_prob = (dist.log_prob(raw_actions) - torch.log(1.0 - action.pow(2) + 1e-6)).sum(dim=-1)
    else:
        log_prob = dist.log_prob(raw_actions).sum(dim=-1)
    entropy = dist.entropy().sum(dim=-1)
    return log_prob, entropy


def compute_gae(rewards, values, next_values, dones, *, discount, gae_lambda):
    """Compute detached GAE advantages and value targets for shape ``[T, N]``."""
    import torch

    with torch.no_grad():
        horizon = len(rewards)
        advantages = torch.zeros_like(rewards)
        last_gae = torch.zeros_like(rewards[0])
        for step in reversed(range(horizon)):
            nonterminal = (~dones[step]).to(rewards.dtype)
            delta = rewards[step] + discount * next_values[step] - values[step]
            last_gae = delta + discount * gae_lambda * nonterminal * last_gae
            advantages[step] = last_gae
        returns = advantages + values
        return advantages, returns


def compute_group_advantages(returns, *, group_size, eps=1e-6):
    """Normalize discounted returns within contiguous groups of size ``group_size``.

    Args:
        returns: Tensor of shape ``[T, N]`` or ``[N]``.
        group_size: Number of environments per GRPO comparison group.
            If ``N`` is not divisible by ``group_size``, normalizes globally.
    """
    import torch

    with torch.no_grad():
        n = returns.shape[-1]
        if group_size > 1 and n % group_size == 0:
            grouped = returns.reshape(*returns.shape[:-1], n // group_size, group_size)
            mean = grouped.mean(dim=-1, keepdim=True)
            std = grouped.std(dim=-1, keepdim=True, unbiased=False)
            normed = (grouped - mean) / (std + eps)
            return normed.reshape_as(returns)
        mean = returns.mean(dim=-1, keepdim=True)
        std = returns.std(dim=-1, keepdim=True, unbiased=False)
        return (returns - mean) / (std + eps)


class PPO:
    """Proximal Policy Optimization with GAE and clipped surrogate objective."""

    def __init__(self, actor, observation, settings):
        import torch

        self.settings = settings
        self.device = observation["state"].device
        self.critic = create_value_network(
            actor,
            observation,
            settings["critic_hidden"],
            activation=settings.get("critic_activation", "tanh" if False else "elu"),
            layer_norm=bool(settings.get("critic_layer_norm", False)),
        )
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=settings["critic_learning_rate"])
        self.buffer = None

    def rollout(self, actor, environment, observation, *, horizon, discount):
        """Collect a detached ``[horizon, num_envs]`` rollout for PPO."""
        import torch

        buffer_device = "cpu" if self.settings.get("critic_buffer_device") == "cpu" else environment.device
        obs_list, raw_list, logp_list = [], [], []
        rewards, values, next_values, dones, active_list = [], [], [], [], []
        with torch.no_grad():
            for _ in range(horizon):
                obs_list.append({k: v.detach().to(buffer_device) for k, v in observation.items()})
                value = self.critic(observation)
                action, raw, logp = sample_action_and_log_prob(actor, observation)
                observation, reward, terminal, timeout, info = environment.step(action)
                valid = ~terminal & info["active"]
                next_obs = {
                    k: torch.where(valid.reshape((-1,) + (1,) * (v.ndim - 1)), v, 0)
                    for k, v in info["terminal_observation"].items()
                }
                next_value = torch.where(valid, self.critic(next_obs), torch.zeros_like(value))
                raw_list.append(raw.detach().to(buffer_device))
                logp_list.append(logp.detach().to(buffer_device))
                rewards.append(reward.detach().to(buffer_device))
                values.append(value.detach().to(buffer_device))
                next_values.append(next_value.detach().to(buffer_device))
                dones.append((terminal | timeout | ~info["active"]).to(buffer_device))
                active_list.append(info["active"].to(buffer_device))

        rew_t = torch.stack(rewards)
        val_t = torch.stack(values)
        nval_t = torch.stack(next_values)
        done_t = torch.stack(dones)
        advantages, returns = compute_gae(
            rew_t, val_t, nval_t, done_t, discount=discount, gae_lambda=self.settings["trace_lambda"]
        )
        self.buffer = (
            {k: torch.cat([s[k] for s in obs_list]) for k in obs_list[0]},
            torch.cat(raw_list),
            torch.cat(logp_list),
            advantages.flatten(),
            returns.flatten(),
            torch.cat(active_list),
            float(rew_t.mean()),
        )
        return float(rew_t.sum(dim=0).mean())

    def step_update(self, actor, actor_optimizer):
        """Run PPO clipped surrogate updates on actor and MSE updates on critic."""
        import torch
        from torch import nn

        obs_all, raw_all, old_logp_all, adv_all, ret_all, active, mean_reward = self.buffer
        indices = active.nonzero(as_tuple=False).flatten()
        if not len(indices):
            raise RuntimeError("PPO rollout contains no active transitions")

        adv_active = adv_all[indices]
        adv_norm = (adv_all - adv_active.mean()) / (adv_active.std(unbiased=False) + 1e-8)

        clip_eps = float(self.settings["clip_eps"])
        entropy_coef = float(self.settings["entropy_coef"])
        epochs = int(self.settings["ppo_epochs"])
        minibatches = max(int(self.settings["ppo_minibatches"]), 1)
        grad_clip = float(self.settings.get("actor_grad_clip", 0.5))
        critic_grad_clip = float(self.settings.get("critic_grad_clip", 0.5))

        p_losses, v_losses, entropies, kls, a_norms, c_norms = [], [], [], [], [], []
        for _ in range(epochs):
            order = indices[torch.randperm(len(indices), device=indices.device)]
            for batch in order.tensor_split(min(minibatches, len(indices))):
                b_obs = {k: v[batch].to(self.device) for k, v in obs_all.items()}
                b_raw = raw_all[batch].to(self.device)
                b_old_logp = old_logp_all[batch].to(self.device)
                b_adv = adv_norm[batch].to(self.device)
                b_ret = ret_all[batch].to(self.device)

                new_logp, entropy = evaluate_log_prob_and_entropy(actor, b_obs, b_raw)
                log_ratio = torch.clamp(new_logp - b_old_logp, -20.0, 20.0)
                ratio = log_ratio.exp()
                surr1 = ratio * b_adv
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                policy_loss = -torch.min(surr1, surr2).mean() - entropy_coef * entropy.mean()

                actor_optimizer.zero_grad(set_to_none=True)
                policy_loss.backward()
                anorm = nn.utils.clip_grad_norm_(actor.parameters(), grad_clip, error_if_nonfinite=True)
                actor_optimizer.step()

                pred_v = self.critic(b_obs)
                value_loss = ((pred_v - b_ret) ** 2).mean()
                self.optimizer.zero_grad(set_to_none=True)
                value_loss.backward()
                cnorm = nn.utils.clip_grad_norm_(self.critic.parameters(), critic_grad_clip, error_if_nonfinite=True)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                p_losses.append(policy_loss.detach())
                v_losses.append(value_loss.detach())
                entropies.append(entropy.mean().detach())
                kls.append(approx_kl.detach())
                a_norms.append(anorm.detach())
                c_norms.append(cnorm.detach())

        self.buffer = None
        return {
            "loss": float(torch.stack(p_losses).mean()),
            "gradient_norm": float(torch.stack(a_norms).mean()),
            "critic_loss": float(torch.stack(v_losses).mean()),
            "critic_gradient_norm": float(torch.stack(c_norms).mean()),
            "ppo_entropy": float(torch.stack(entropies).mean()),
            "ppo_approx_kl": float(torch.stack(kls).mean()),
            "rollout_mean_reward": mean_reward,
        }

    def state_dict(self):
        return {"critic": self.critic.state_dict(), "optimizer": self.optimizer.state_dict()}

    def load_state_dict(self, saved):
        self.critic.load_state_dict(saved["critic"])
        self.optimizer.load_state_dict(saved["optimizer"])


class GRPO:
    """Group Relative Policy Optimization (critic-free, group-normalized returns)."""

    def __init__(self, actor, observation, settings):
        self.settings = settings
        self.device = observation["state"].device
        self.optimizer = None  # No critic optimizer.
        self.buffer = None

    def rollout(self, actor, environment, observation, *, horizon, discount):
        """Collect a detached ``[horizon, num_envs]`` rollout with group-normalized returns."""
        import torch

        buffer_device = "cpu" if self.settings.get("critic_buffer_device") == "cpu" else environment.device
        obs_list, raw_list, logp_list = [], [], []
        rewards, dones, active_list = [], [], []
        with torch.no_grad():
            for _ in range(horizon):
                obs_list.append({k: v.detach().to(buffer_device) for k, v in observation.items()})
                action, raw, logp = sample_action_and_log_prob(actor, observation)
                observation, reward, terminal, timeout, info = environment.step(action)
                raw_list.append(raw.detach().to(buffer_device))
                logp_list.append(logp.detach().to(buffer_device))
                rewards.append(reward.detach().to(buffer_device))
                dones.append((terminal | timeout | ~info["active"]).to(buffer_device))
                active_list.append(info["active"].to(buffer_device))

        rew_t = torch.stack(rewards)
        done_t = torch.stack(dones)
        # Compute discounted return-to-go per trajectory without crossing resets.
        returns = torch.zeros_like(rew_t)
        running = torch.zeros_like(rew_t[0])
        for step in reversed(range(horizon)):
            running = rew_t[step] + discount * (~done_t[step]).to(rew_t.dtype) * running
            returns[step] = running

        advantages = compute_group_advantages(returns, group_size=int(self.settings["group_size"]))
        self.buffer = (
            {k: torch.cat([s[k] for s in obs_list]) for k in obs_list[0]},
            torch.cat(raw_list),
            torch.cat(logp_list),
            advantages.flatten(),
            torch.cat(active_list),
            float(rew_t.mean()),
        )
        return float(rew_t.sum(dim=0).mean())

    def step_update(self, actor, actor_optimizer):
        """Run GRPO clipped surrogate updates using group-relative advantages."""
        import torch
        from torch import nn

        obs_all, raw_all, old_logp_all, adv_all, active, mean_reward = self.buffer
        indices = active.nonzero(as_tuple=False).flatten()
        if not len(indices):
            raise RuntimeError("GRPO rollout contains no active transitions")

        clip_eps = float(self.settings["clip_eps"])
        entropy_coef = float(self.settings["entropy_coef"])
        kl_coef = float(self.settings.get("kl_coef", 0.01))
        epochs = int(self.settings["ppo_epochs"])
        minibatches = max(int(self.settings["ppo_minibatches"]), 1)
        grad_clip = float(self.settings.get("actor_grad_clip", 0.5))

        p_losses, entropies, kls, a_norms = [], [], [], []
        for _ in range(epochs):
            order = indices[torch.randperm(len(indices), device=indices.device)]
            for batch in order.tensor_split(min(minibatches, len(indices))):
                b_obs = {k: v[batch].to(self.device) for k, v in obs_all.items()}
                b_raw = raw_all[batch].to(self.device)
                b_old_logp = old_logp_all[batch].to(self.device)
                b_adv = adv_all[batch].to(self.device)

                new_logp, entropy = evaluate_log_prob_and_entropy(actor, b_obs, b_raw)
                log_ratio = torch.clamp(new_logp - b_old_logp, -20.0, 20.0)
                ratio = log_ratio.exp()
                surr1 = ratio * b_adv
                surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * b_adv
                # Approximate KL penalty (Schulman unbiased estimator >= 0).
                kl_pen = (ratio - 1.0) - log_ratio
                policy_loss = -torch.min(surr1, surr2).mean() - entropy_coef * entropy.mean() + kl_coef * kl_pen.mean()

                actor_optimizer.zero_grad(set_to_none=True)
                policy_loss.backward()
                anorm = nn.utils.clip_grad_norm_(actor.parameters(), grad_clip, error_if_nonfinite=True)
                actor_optimizer.step()

                p_losses.append(policy_loss.detach())
                entropies.append(entropy.mean().detach())
                kls.append(kl_pen.mean().detach())
                a_norms.append(anorm.detach())

        self.buffer = None
        return {
            "loss": float(torch.stack(p_losses).mean()),
            "gradient_norm": float(torch.stack(a_norms).mean()),
            "grpo_entropy": float(torch.stack(entropies).mean()),
            "grpo_approx_kl": float(torch.stack(kls).mean()),
            "rollout_mean_reward": mean_reward,
        }

    def state_dict(self):
        return {"variant": "grpo"}

    def load_state_dict(self, saved):
        pass
