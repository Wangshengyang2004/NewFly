# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Zero-order policy optimization baselines: PPO and GRPO.

Both perform detached rollouts (no environment autodiff graph) for fast
apples-to-apples comparison against first-order learners (BPTT, SHAC, Q-SHAC,
ABPT, SAPO, ∇Mimic, ∇PO) in NewFly.

References:
  - PPO: Schulman et al. (2017), arXiv:1707.06347
  - GRPO: Shao et al. (2024), DeepSeekMath, arXiv:2402.03300 §4.1, Eq. 4
"""

from copy import deepcopy
import math

from .nabla import _deterministic_cudnn
from .shac import create_value_network


def _policy_params(actor, observation):
    """Return ``(mean, std, distribution_name)`` matching ``PolicyQuadrotor``.

    Rejects deterministic-only actors rather than inventing exploration noise.
    """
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
        raise ValueError("PPO/GRPO require a stochastic actor with std_bounds or log_std_bounds")
    return mean, std, actor.configuration["distribution"]


def _tanh_correction(raw_actions):
    """Numerically stable Jacobian log-det correction matching ``policy.py``."""
    import torch

    return 2.0 * (math.log(2.0) - raw_actions - torch.nn.functional.softplus(-2.0 * raw_actions))


def sample_action_and_log_prob(actor, observation):
    """Sample ``(applied_action, raw_sample, log_prob)`` without tracking grads."""
    import torch

    with torch.no_grad():
        mean, std, dist_name = _policy_params(actor, observation)
        dist = torch.distributions.Normal(mean, std)
        raw = dist.sample()
        if dist_name == "tanh_normal":
            action = raw.tanh()
            log_prob = (dist.log_prob(raw) - _tanh_correction(raw)).sum(dim=-1)
        else:
            action = raw.clamp(-1.0, 1.0)
            log_prob = dist.log_prob(raw).sum(dim=-1)
        return action, raw, log_prob


def evaluate_log_prob_and_entropy(actor, observation, raw_actions):
    """Evaluate ``(log_prob, latent_entropy)`` for ``raw_actions`` with gradients.

    For ``tanh_normal``, ``log_prob`` includes the exact stable tanh Jacobian
    correction. ``entropy`` is the base Gaussian entropy (common regularizer).
    """
    import torch

    mean, std, dist_name = _policy_params(actor, observation)
    dist = torch.distributions.Normal(mean, std)
    if dist_name == "tanh_normal":
        log_prob = (dist.log_prob(raw_actions) - _tanh_correction(raw_actions)).sum(dim=-1)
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


def compute_group_advantages(returns, *, group_size, valid=None, eps=1e-6):
    """Outcome-level GRPO group normalization over active valid members.

    Args:
        returns: Tensor of shape ``[N]`` (one scalar return per trajectory).
        group_size: Number of trajectories per shared-initial-state group (``>= 2``).
        valid: Optional boolean mask ``[N]``. Inactive entries are excluded from
            group means/stds and assigned zero advantage.
    """
    import torch

    if group_size < 2:
        raise ValueError(f"GRPO requires group_size >= 2, got {group_size}")
    n = returns.shape[-1]
    if n % group_size != 0:
        raise ValueError(f"GRPO requires num_envs ({n}) divisible by group_size ({group_size})")

    with torch.no_grad():
        grouped = returns.double().reshape(n // group_size, group_size)
        if valid is None:
            mask = torch.ones_like(grouped, dtype=torch.bool)
        else:
            mask = valid.bool().reshape(n // group_size, group_size)
        count = mask.sum(dim=-1, keepdim=True).to(grouped.dtype)
        safe_count = torch.clamp(count, min=1.0)
        mean = torch.where(mask, grouped, torch.zeros_like(grouped)).sum(dim=-1, keepdim=True) / safe_count
        diff = torch.where(mask, grouped - mean, torch.zeros_like(grouped))
        var = (diff * diff).sum(dim=-1, keepdim=True) / safe_count
        std = torch.sqrt(var)
        normed = torch.where(mask & (count > 1), diff / (std + eps), torch.zeros_like(grouped))
        return normed.to(returns.dtype).reshape_as(returns)


def _replicate_group_states(environment, group_size):
    """Sample one complete initial state per group and replicate across members.

    Explicitly replicates per-environment tensors inside ``flight``, ``tensors``,
    ``navigation``, ``observation``, and ``reward`` tuples/dicts while leaving
    immutable ``configuration``, shared scalar/vector ``target``, and RNG
    ``generator`` untouched.
    """
    import torch

    num_envs = environment.num_envs
    if num_envs % group_size != 0:
        raise ValueError(f"GRPO requires num_envs ({num_envs}) divisible by group_size ({group_size})")
    environment.reset()
    state = environment.state_dict()
    num_groups = num_envs // group_size
    source_idx = torch.arange(num_groups, device=environment.device).repeat_interleave(group_size) * group_size

    def _tile_tensor(tensor):
        return tensor[source_idx.to(tensor.device)].clone()

    def _tile_env_tensor(name, tensor):
        # Shared hover target has shape (3,) or (1, 3); never confuse (3,) with num_envs == 3.
        if name == "target" and (tensor.ndim == 1 or tensor.shape[0] != num_envs):
            return tensor.clone()
        if tensor.ndim >= 1 and tensor.shape[0] == num_envs:
            return _tile_tensor(tensor)
        return tensor.clone()

    tiled = {
        "configuration": state["configuration"],
        "flight": tuple(_tile_tensor(t) if t.ndim >= 1 and t.shape[0] == num_envs else t.clone() for t in state["flight"]),
        "tensors": {k: _tile_env_tensor(k, v) for k, v in state["tensors"].items()},
        "navigation": (
            tuple(_tile_tensor(t) if t.ndim >= 1 and t.shape[0] == num_envs else t.clone() for t in state["navigation"])
            if state["navigation"] is not None
            else None
        ),
        "observation": {k: _tile_tensor(v) for k, v in state["observation"].items()},
        "reward": _tile_tensor(state["reward"]),
        "generator": state["generator"],
    }
    environment.load_state_dict(tiled)
    return environment.get_observation()


def _analytic_gaussian_kl(mean, std, ref_mean, ref_std):
    """Exact diagonal-Gaussian KL(N(mean, std) || N(ref_mean, ref_std)), summed over actions.

    Also exact for the shared invertible ``tanh`` bijection in ``tanh_normal`` policies.
    """
    import torch

    return (
        torch.log(ref_std / std) + (std.pow(2) + (mean - ref_mean).pow(2)) / (2.0 * ref_std.pow(2)) - 0.5
    ).sum(dim=-1)


class PPO:
    """Proximal Policy Optimization with GAE and clipped surrogate objective."""

    def __init__(self, actor, observation, settings):
        import torch

        # Validate stochastic actor eagerly.
        with torch.no_grad():
            _policy_params(actor, observation)
        self.settings = settings
        self.device = observation["state"].device
        self.critic = create_value_network(
            actor,
            observation,
            settings["critic_hidden"],
            activation=settings.get("critic_activation", "elu"),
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
        obs_dev = obs_all["state"].device

        p_losses, v_losses, entropies, kls, a_norms, c_norms = [], [], [], [], [], []
        with _deterministic_cudnn():
            for _ in range(epochs):
                order = indices[torch.randperm(len(indices), device=indices.device)]
                for batch in order.tensor_split(min(minibatches, len(indices))):
                    stored_idx = batch.to(obs_dev)
                    b_obs = {k: v[stored_idx].to(self.device) for k, v in obs_all.items()}
                    b_raw = raw_all[stored_idx].to(self.device)
                    b_old_logp = old_logp_all[stored_idx].to(self.device)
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

                    microbatch_size = self.settings.get("critic_microbatch_size")
                    self.optimizer.zero_grad(set_to_none=True)
                    if microbatch_size and microbatch_size < len(batch):
                        value_loss = 0.0
                        for chunk in torch.arange(len(batch), device=self.device).split(microbatch_size):
                            c_obs = {k: v[chunk] for k, v in b_obs.items()}
                            c_loss = ((self.critic(c_obs) - b_ret[chunk]) ** 2).mean()
                            scale = len(chunk) / len(batch)
                            (c_loss * scale).backward()
                            value_loss = value_loss + c_loss.detach() * scale
                    else:
                        pred_v = self.critic(b_obs)
                        value_loss = ((pred_v - b_ret) ** 2).mean()
                        value_loss.backward()
                        value_loss = value_loss.detach()
                    cnorm = nn.utils.clip_grad_norm_(self.critic.parameters(), critic_grad_clip, error_if_nonfinite=True)
                    self.optimizer.step()

                    with torch.no_grad():
                        approx_kl = (torch.expm1(log_ratio) - log_ratio).mean()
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
    """Group Relative Policy Optimization (DeepSeekMath §4.1, Eq. 4).

    Uses:
      - Shared initial states across every group of ``group_size`` environments.
      - Active-only outcome-level group advantage normalization.
      - Frozen reference policy for the exact analytic diagonal-Gaussian KL
        ``KL(N(mu_theta, sigma_theta^2) || N(mu_ref, sigma_ref^2))`` computed in
        the pre-tanh parameter space (invariant to tanh bijection and stale samples).
    """

    def __init__(self, actor, observation, settings):
        import torch

        with torch.no_grad():
            _policy_params(actor, observation)
        group_size = int(settings["group_size"])
        if group_size < 2:
            raise ValueError(f"GRPO requires group_size >= 2, got {group_size}")
        self.settings = settings
        self.device = observation["state"].device
        self.ref_actor = deepcopy(actor).requires_grad_(False).eval()
        self.ref_updates = 0
        self.optimizer = None  # No critic optimizer.
        self.buffer = None

    def rollout(self, actor, environment, observation, *, horizon, discount):
        """Collect shared-initial-state trajectory groups for outcome-level GRPO."""
        import torch

        group_size = int(self.settings["group_size"])
        observation = _replicate_group_states(environment, group_size)
        buffer_device = "cpu" if self.settings.get("critic_buffer_device") == "cpu" else environment.device
        obs_list, raw_list, logp_list, ref_mean_list, ref_std_list = [], [], [], [], []
        rewards, active_list = [], []

        # Track whether each trajectory is still within its first episode (before any reset).
        alive = torch.ones(environment.num_envs, dtype=torch.bool, device=environment.device)
        traj_returns = torch.zeros(environment.num_envs, dtype=torch.float32, device=environment.device)
        traj_valid = torch.zeros(environment.num_envs, dtype=torch.bool, device=environment.device)
        disc_pow = torch.ones(environment.num_envs, dtype=torch.float32, device=environment.device)

        with torch.no_grad():
            for _ in range(horizon):
                step_mask = alive.clone()
                obs_list.append({k: v.detach().to(buffer_device) for k, v in observation.items()})
                action, raw, logp = sample_action_and_log_prob(actor, observation)
                ref_mean, ref_std, _ = _policy_params(self.ref_actor, observation)
                observation, reward, terminal, timeout, info = environment.step(action)

                valid_step = step_mask & info["active"]
                traj_returns = traj_returns + torch.where(valid_step, disc_pow * reward, torch.zeros_like(reward))
                traj_valid = traj_valid | valid_step
                disc_pow = disc_pow * discount

                raw_list.append(raw.detach().to(buffer_device))
                logp_list.append(logp.detach().to(buffer_device))
                ref_mean_list.append(ref_mean.detach().to(buffer_device))
                ref_std_list.append(ref_std.detach().to(buffer_device))
                rewards.append(reward.detach().to(buffer_device))
                active_list.append(valid_step.to(buffer_device))

                # Stop accumulating once a trajectory terminates or times out so
                # post-reset episodes never pollute the shared-initial-state group.
                alive = alive & ~terminal & ~timeout & info["active"]

        rew_t = torch.stack(rewards)
        act_t = torch.stack(active_list)
        valid_count = int(act_t.sum().item())
        valid_mean_reward = float(rew_t[act_t].mean()) if valid_count > 0 else 0.0
        total_steps = int(act_t.numel())

        group_adv = compute_group_advantages(traj_returns, group_size=group_size, valid=traj_valid)
        # Broadcast one outcome-level advantage across every valid step of that trajectory.
        adv_t = group_adv.to(buffer_device).unsqueeze(0).expand(horizon, -1)
        self.buffer = (
            {k: torch.cat([s[k] for s in obs_list]) for k in obs_list[0]},
            torch.cat(raw_list),
            torch.cat(logp_list),
            torch.cat(ref_mean_list),
            torch.cat(ref_std_list),
            adv_t.reshape(-1),
            torch.cat(active_list),
            valid_mean_reward,
            valid_count,
            total_steps,
        )
        return float(traj_returns[traj_valid].mean()) if bool(traj_valid.any()) else 0.0

    def step_update(self, actor, actor_optimizer):
        """Run GRPO clipped surrogate updates with reference-policy KL penalty."""
        import torch
        from torch import nn

        (
            obs_all,
            raw_all,
            old_logp_all,
            ref_mean_all,
            ref_std_all,
            adv_all,
            active,
            mean_reward,
            valid_count,
            total_steps,
        ) = self.buffer
        indices = active.nonzero(as_tuple=False).flatten()
        if not len(indices):
            raise RuntimeError("GRPO rollout contains no active transitions")

        clip_eps = float(self.settings["clip_eps"])
        entropy_coef = float(self.settings["entropy_coef"])
        kl_coef = float(self.settings.get("kl_coef", 0.01))
        epochs = int(self.settings["ppo_epochs"])
        minibatches = max(int(self.settings["ppo_minibatches"]), 1)
        grad_clip = float(self.settings.get("actor_grad_clip", 0.5))
        obs_dev = obs_all["state"].device

        p_losses, entropies, kls, a_norms = [], [], [], []
        with _deterministic_cudnn():
            for _ in range(epochs):
                order = indices[torch.randperm(len(indices), device=indices.device)]
                for batch in order.tensor_split(min(minibatches, len(indices))):
                    stored_idx = batch.to(obs_dev)
                    b_obs = {k: v[stored_idx].to(self.device) for k, v in obs_all.items()}
                    b_raw = raw_all[stored_idx].to(self.device)
                    b_old_logp = old_logp_all[stored_idx].to(self.device)
                    b_ref_mean = ref_mean_all[stored_idx].to(self.device)
                    b_ref_std = ref_std_all[stored_idx].to(self.device)
                    b_adv = adv_all[stored_idx].to(self.device)

                    cur_mean, cur_std, dist_name = _policy_params(actor, b_obs)
                    dist = torch.distributions.Normal(cur_mean, cur_std)
                    if dist_name == "tanh_normal":
                        new_logp = (dist.log_prob(b_raw) - _tanh_correction(b_raw)).sum(dim=-1)
                    else:
                        new_logp = dist.log_prob(b_raw).sum(dim=-1)
                    entropy = dist.entropy().sum(dim=-1)
                    log_ratio = torch.clamp(new_logp - b_old_logp, -20.0, 20.0)
                    ratio = log_ratio.exp()
                    surr1 = ratio * b_adv
                    surr2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * b_adv

                    # Exact analytic diagonal-Gaussian KL(pi_theta || pi_ref) >= 0;
                    # immune to stale-sample importance-ratio explosion across epochs.
                    kl_pen = _analytic_gaussian_kl(cur_mean, cur_std, b_ref_mean, b_ref_std)

                    policy_loss = (
                        -torch.min(surr1, surr2).mean() - entropy_coef * entropy.mean() + kl_coef * kl_pen.mean()
                    )

                    actor_optimizer.zero_grad(set_to_none=True)
                    policy_loss.backward()
                    anorm = nn.utils.clip_grad_norm_(actor.parameters(), grad_clip, error_if_nonfinite=True)
                    actor_optimizer.step()

                    p_losses.append(policy_loss.detach())
                    entropies.append(entropy.mean().detach())
                    kls.append(kl_pen.mean().detach())
                    a_norms.append(anorm.detach())

        self.ref_updates += 1
        refresh_every = int(self.settings.get("grpo_ref_refresh", 0))
        if refresh_every > 0 and self.ref_updates % refresh_every == 0:
            self.ref_actor.load_state_dict(actor.state_dict())

        self.buffer = None
        return {
            "loss": float(torch.stack(p_losses).mean()),
            "gradient_norm": float(torch.stack(a_norms).mean()),
            "grpo_entropy": float(torch.stack(entropies).mean()),
            "grpo_ref_kl": float(torch.stack(kls).mean()),
            "rollout_mean_reward": mean_reward,
            "grpo_valid_transitions": valid_count,
            "grpo_total_transitions": total_steps,
            "grpo_valid_fraction": valid_count / max(total_steps, 1),
        }

    def state_dict(self):
        return {
            "variant": "grpo",
            "ref_actor": self.ref_actor.state_dict(),
            "ref_updates": self.ref_updates,
        }

    def load_state_dict(self, saved):
        self.ref_actor.load_state_dict(saved["ref_actor"])
        self.ref_updates = saved["ref_updates"]
