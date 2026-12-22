# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Differentiable first-order policy optimization: ∇Mimic and ∇PO.

Implements the two core mechanisms from:
  - ∇Mimic (Lu & Chen, arXiv:2610.41654, Section 5.1, Eq. 5)
  - ∇PO (Lu et al., arXiv:2611.39503, Eq. 3; github.com/sailab-ai/NablaPO)

Both combine:
  1. Median-relative per-sample gradient clipping (optional per-step BPTT
     cotangent clipping + action-gradient clipping) to prevent rare contact or
     dynamics spikes from destabilizing policy updates.
  2. Multi-step action-target regression (PODS-style automatic trust region):
     from each rollout window's clipped closed-loop ascent direction
     ``g = dJ/da_t``, form ``a_tgt = clip(clip(a_pi, -b, b) + eta * g, -b, b)``
     with ``eta`` scaled to hit a target RMS step ``delta`` in action units,
     store the last ``K`` windows in a ring buffer, and perform ``M`` minibatch
     MSE regression steps onto those targets.
  3. On-policy TD(lambda) state-value critic on pre-transition observations,
     with an EMA-averaged actor for evaluation and deployment export.
"""

from contextlib import contextmanager
from copy import deepcopy
import math

from .shac import create_value_network, lambda_returns


def _cosine_fraction(step, decay_steps, floor):
    """Return cosine decay multiplier from 1.0 down to ``floor``."""
    if floor >= 1.0 or decay_steps <= 0:
        return 1.0
    progress = min(max(step / decay_steps, 0.0), 1.0)
    return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _exact_median(values):
    """Return the exact median (averaging the two middle values for even counts)."""
    import torch

    return torch.quantile(values.double(), 0.5).to(values.dtype)


@contextmanager
def _deterministic_cudnn():
    """Keep CNN forward/backward reductions deterministic across CUDA resumes."""
    import torch

    with torch.backends.cudnn.flags(
        enabled=torch.backends.cudnn.enabled,
        benchmark=False,
        deterministic=True,
        allow_tf32=torch.backends.cudnn.allow_tf32,
    ):
        yield


def _clamp_ste(x, lo=-1.0, hi=1.0):
    """Clamp forward to [lo, hi] while passing gradients straight through (STE)."""
    import torch

    class _ClampSTE(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp):
            return inp.clamp(lo, hi)

        @staticmethod
        def backward(ctx, grad_output):
            return grad_output

    return _ClampSTE.apply(x)


def _policy_action_unclamped(actor, observation):
    """Return deterministic policy output without post-clamp for Normal actors.

    Keeping the raw mean for ``normal`` policies preserves gradients when
    regressing saturated actions back inside ``[-1, 1]``. For ``tanh_normal``
    policies, returns ``mean.tanh()``.
    """
    import torch

    state_features = actor.state_extractor(observation["state"])
    if hasattr(actor, "depth_extractor") and actor.depth_extractor is not None:
        extracted = {"state": state_features, "depth": actor.depth_extractor(observation["depth"])}
        state_features = torch.cat([extracted[name] for name in actor.configuration["feature_order"]], dim=-1)
    latent = actor.mu(state_features)
    mean = actor._mean_layer(latent)
    if actor.configuration["distribution"] == "tanh_normal":
        return mean.tanh()
    return mean


def clip_rows_to_median(x, kappa):
    """Identity on ``x`` of shape [batch, dim]; clip backward cotangents per row.

    Each live row (norm > 0) has its cotangent norm clipped to ``kappa`` times
    the exact median norm over live rows in the batch. Rows containing any
    non-finite component are zeroed in full.
    """
    import torch

    if kappa <= 0:
        return x

    class _ClipRowsToMedian(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp):
            ctx.kappa = kappa
            return inp

        @staticmethod
        def backward(ctx, grad_output):
            finite_rows = torch.isfinite(grad_output).all(dim=-1, keepdim=True)
            g = torch.where(finite_rows, grad_output, torch.zeros_like(grad_output))
            nrm = torch.linalg.vector_norm(g.double(), dim=-1)
            live = nrm > 0
            if not bool(live.any()):
                return g
            median = _exact_median(nrm[live])
            if not bool(torch.isfinite(median)) or float(median) <= 0.0:
                return g
            scale = torch.clamp(ctx.kappa * median / (nrm + 1e-30), max=1.0).to(g.dtype)
            return g * scale.unsqueeze(-1)

    return _ClipRowsToMedian.apply(x)


def compute_action_targets(a_pi, grad_a, active, *, clip_kappa, step_rms, action_bound=1.0):
    """Compute clipped, RMS-stepped action targets and diagnostics.

    Uses float64 norm/RMS accumulation to prevent overflow on extreme gradients,
    whole-row finite masking, exact even-count medians, and strict ``active``
    masking on all output weights.
    """
    import torch

    with torch.no_grad():
        g_raw = -grad_a.detach()
        finite_rows = torch.isfinite(g_raw).all(dim=-1)
        g = torch.where(finite_rows.unsqueeze(-1), g_raw, torch.zeros_like(g_raw)).double()
        nrm = torch.linalg.vector_norm(g, dim=-1)
        active_bool = active.bool() & finite_rows
        live = active_bool & (nrm > 0)
        nlive = int(live.sum().item())
        scale = torch.ones_like(nrm)
        if nlive > 0:
            med_raw = _exact_median(nrm[live])
            if clip_kappa > 0 and bool(torch.isfinite(med_raw)) and float(med_raw) > 0.0:
                thr = clip_kappa * med_raw
                scale = torch.clamp(thr / (nrm + 1e-30), max=1.0)
                g = g * scale.unsqueeze(-1)
            clipped_frac = float((live & (scale < 1.0)).sum().item()) / nlive
            mean_shrink = float((1.0 - scale[live]).mean().item())
            outlier_frac = float((live & (nrm > 100.0 * med_raw)).sum().item()) / nlive
            ss = (g[live] ** 2).sum()
            count = nlive * g.shape[-1]
            eta = float(step_rms) / math.sqrt(float(ss / count) + 1e-30)
        else:
            clipped_frac = 0.0
            mean_shrink = 0.0
            outlier_frac = 0.0
            eta = 0.0

        a_pi_d = a_pi.detach().double()
        if action_bound > 0:
            base = torch.clamp(a_pi_d, -action_bound, action_bound)
            targets = torch.clamp(base + eta * g, -action_bound, action_bound)
            saturated = (a_pi_d.abs() > action_bound).any(dim=-1)
            weights = ((live | saturated) & active_bool).to(a_pi.dtype)
        else:
            targets = a_pi_d + eta * g
            weights = live.to(a_pi.dtype)

        targets = targets.to(a_pi.dtype)
        stats = {
            "nabla_clip_fraction": clipped_frac,
            "nabla_mean_shrink": mean_shrink,
            "nabla_outlier_100x_fraction": outlier_frac,
            "nabla_nonfinite_rows": int((~finite_rows).sum().item()),
            "nabla_step_rms": float(step_rms),
            "nabla_eta": float(eta),
        }
        return targets, weights, stats


class _ActionTargetBuffer:
    """Ring buffer storing the last ``capacity`` windows of (obs, target, weight)."""

    def __init__(self, capacity, storage_device):
        self.capacity = max(int(capacity), 1)
        self.storage_device = str(storage_device)
        self.slots = []
        self.cursor = 0
        self.count = 0

    def push(self, obs_dict, targets, weights):
        entry = (
            {name: tensor.detach().to(self.storage_device) for name, tensor in obs_dict.items()},
            targets.detach().to(self.storage_device),
            weights.detach().to(self.storage_device),
        )
        if len(self.slots) < self.capacity:
            self.slots.append(entry)
        else:
            self.slots[self.cursor] = entry
        self.cursor = (self.cursor + 1) % self.capacity
        self.count += 1

    def sample(self, batch_size, device):
        """Gather only sampled rows on storage device, then transfer minibatch."""
        import torch

        nfill = len(self.slots)
        horizon, num_envs = self.slots[0][1].shape[:2]
        obs_names = list(self.slots[0][0].keys())

        # Choose slot/time/env indices on CPU for safe indexing regardless of storage_device.
        si = torch.randint(0, nfill, (batch_size,))
        ti = torch.randint(0, horizon, (batch_size,))
        ei = torch.randint(0, num_envs, (batch_size,))

        obs_chunks = {name: [] for name in obs_names}
        tgt_chunks, wgt_chunks, pos_chunks = [], [], []
        for s_idx in range(nfill):
            mask = si == s_idx
            if not bool(mask.any()):
                continue
            pos = mask.nonzero(as_tuple=False).flatten()
            slot_obs, slot_tgt, slot_wgt = self.slots[s_idx]
            slot_dev = slot_tgt.device
            t_sel = ti[mask].to(slot_dev)
            e_sel = ei[mask].to(slot_dev)
            for name in obs_names:
                obs_chunks[name].append(slot_obs[name][t_sel, e_sel].to(device))
            tgt_chunks.append(slot_tgt[t_sel, e_sel].to(device))
            wgt_chunks.append(slot_wgt[t_sel, e_sel].to(device))
            pos_chunks.append(pos.to(device))

        order = torch.cat(pos_chunks).argsort()
        obs_out = {name: torch.cat(obs_chunks[name])[order] for name in obs_names}
        tgts = torch.cat(tgt_chunks)[order]
        wgts = torch.cat(wgt_chunks)[order]
        return obs_out, tgts, wgts

    def state_dict(self):
        # When capacity == 1, the next push() overwrites the sole slot before sample()
        # reads it, so serializing it wastes checkpoint I/O (especially for depth images).
        if self.capacity == 1:
            return {
                "capacity": self.capacity,
                "storage_device": self.storage_device,
                "cursor": 0,
                "count": 0,
                "slots": [],
            }
        return {
            "capacity": self.capacity,
            "storage_device": self.storage_device,
            "cursor": self.cursor,
            "count": self.count,
            "slots": [
                ({k: v.cpu() for k, v in obs.items()}, tgt.cpu(), wgt.cpu()) for obs, tgt, wgt in self.slots
            ],
        }

    def load_state_dict(self, saved):
        self.capacity = saved["capacity"]
        # Keep the current run's storage_device so resuming onto another GPU/CPU works.
        self.cursor = saved["cursor"]
        self.count = saved["count"]
        self.slots = [
            ({k: v.to(self.storage_device) for k, v in obs.items()}, tgt.to(self.storage_device), wgt.to(self.storage_device))
            for obs, tgt, wgt in saved["slots"]
        ]


class NablaLearner:
    """Unified learner for ∇Mimic (arXiv:2610.41654) and ∇PO (arXiv:2611.39503)."""

    def __init__(self, actor, observation, settings, *, variant="nabla_po"):
        import torch

        if variant not in ("nabla_mimic", "nabla_po"):
            raise ValueError(f"Unknown Nabla variant: {variant!r}")
        self.variant = variant
        self.settings = settings
        self.device = observation["state"].device
        self.buffer_device = "cpu" if settings.get("critic_buffer_device") == "cpu" else str(self.device)

        self.critic = create_value_network(
            actor,
            observation,
            settings["critic_hidden"],
            activation=settings.get("critic_activation", "silu"),
            layer_norm=bool(settings.get("critic_layer_norm", False)),
        )
        self.target = deepcopy(self.critic).requires_grad_(False).eval()
        self.optimizer = torch.optim.Adam(self.critic.parameters(), lr=settings["critic_learning_rate"])

        self.ema_actor = deepcopy(actor).requires_grad_(False).eval()
        self.ema_steps = 0

        self.target_buffer = _ActionTargetBuffer(settings["target_windows"], self.buffer_device)
        self.iteration = 0
        self.critic_buffer = None
        self.bootstrap_mean = 0.0
        self._last_rollout = None

    def eval_actor(self, online_actor):
        """Return EMA actor when EMA is enabled, otherwise the online actor."""
        return self.ema_actor if float(self.settings.get("ema_decay", 0.999)) > 0 else online_actor

    def rollout(
        self,
        actor,
        environment,
        observation,
        *,
        horizon,
        discount,
        stochastic,
        checkpoint_actor,
        sum_rewards,
    ):
        """Run a closed-loop differentiable horizon window capturing ``d(-J)/da_t``."""
        import torch
        from torch.utils.checkpoint import checkpoint

        if stochastic:
            raise ValueError(f"{self.variant} uses deterministic policy targets with --nabla-act-noise; omit --stochastic")

        weight = torch.ones(environment.num_envs, device=environment.device)
        total = torch.zeros_like(weight)
        cot_clip = float(self.settings["cot_clip"])
        act_noise = float(self.settings["act_noise"])

        obs_records, a_pi_records, delta_records = [], [], []
        rewards, values, dones, active_records, bootstraps = [], [], [], [], []

        for step in range(horizon):
            obs_records.append({name: tensor.detach().to(self.buffer_device) for name, tensor in observation.items()})
            # Preserve the closed-loop policy graph so gradients flow through
            # future policy responses pi(s_{t+1}) back to earlier actions a_t.
            a_pi = (
                checkpoint(_policy_action_unclamped, actor, observation, use_reentrant=False)
                if checkpoint_actor
                else _policy_action_unclamped(actor, observation)
            )
            a_pi_records.append(a_pi.detach())

            applied = a_pi
            if act_noise > 0:
                applied = applied + torch.randn_like(applied) * act_noise
            if cot_clip > 0:
                applied = clip_rows_to_median(applied, cot_clip)

            # Attach leaf perturbation AFTER cotangent clipping so window-level
            # clipping receives the unclipped local closed-loop derivative dJ/da_t.
            delta = torch.zeros_like(applied.detach(), requires_grad=True)
            delta_records.append(delta)
            command = _clamp_ste(applied + delta, -1.0 + 1e-4, 1.0 - 1e-4)

            observation, reward, terminal, timeout, info = environment.step(command)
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
            active_records.append(info["active"])
            bootstraps.append(bootstrap.detach())

        targets = lambda_returns(
            torch.stack(rewards),
            torch.stack(values),
            torch.stack(dones),
            discount=discount,
            trace_lambda=self.settings["trace_lambda"],
        )
        stacked_obs = {name: torch.stack([sample[name] for sample in obs_records], dim=0) for name in obs_records[0]}
        stacked_active = torch.stack(active_records, dim=0)
        self.critic_buffer = (
            {name: tensor.flatten(0, 1) for name, tensor in stacked_obs.items()},
            targets.flatten(),
            stacked_active.flatten(0, 1),
        )
        self._last_rollout = {
            "obs": stacked_obs,
            "a_pi": torch.stack(a_pi_records, dim=0),
            "deltas": delta_records,
            "active": stacked_active,
        }
        self.bootstrap_mean = float(torch.stack(bootstraps).sum(dim=0).mean())
        return -total.mean() / (1 if sum_rewards else horizon)

    def step_actor_targets(self, actor, actor_optimizer, loss):
        """Differentiate ``loss`` w.r.t. per-step actions, build clipped targets, regress actor."""
        import torch
        from torch import nn

        rec = self._last_rollout
        if rec is None:
            raise RuntimeError("rollout() must be called before step_actor_targets()")

        deltas = rec["deltas"]
        grad_list = torch.autograd.grad(loss, deltas, allow_unused=True)
        grad_a = torch.stack(
            [g if g is not None else torch.zeros_like(d) for g, d in zip(grad_list, deltas, strict=True)],
            dim=0,
        )

        decay_steps = int(self.settings.get("target_decay_steps", 0))
        step_rms = float(self.settings["step_rms"]) * _cosine_fraction(
            self.iteration, decay_steps, float(self.settings["step_floor"])
        )
        targets, weights, stats = compute_action_targets(
            rec["a_pi"],
            grad_a,
            rec["active"],
            clip_kappa=float(self.settings["target_clip"]),
            step_rms=step_rms,
            action_bound=float(self.settings["action_bound"]),
        )
        self.target_buffer.push(rec["obs"], targets, weights)
        self.iteration += 1

        reg_steps = int(self.settings["target_steps"])
        batch_size = int(self.settings["target_batch"])
        grad_clip = float(self.settings.get("actor_grad_clip", 1.0))

        reg_losses, reg_norms = [], []
        skipped_batches = 0
        with _deterministic_cudnn():
            for _ in range(reg_steps):
                obs_b, tgt_b, wgt_b = self.target_buffer.sample(batch_size, self.device)
                denom = wgt_b.sum()
                if float(denom) <= 0.0:
                    skipped_batches += 1
                    continue
                actor_optimizer.zero_grad(set_to_none=True)
                pred = _policy_action_unclamped(actor, obs_b)
                per_row = ((pred - tgt_b) ** 2).mean(dim=-1)
                reg_loss = (wgt_b * per_row).sum() / denom
                reg_loss.backward()
                norm = nn.utils.clip_grad_norm_(actor.parameters(), grad_clip, error_if_nonfinite=True)
                actor_optimizer.step()
                reg_losses.append(reg_loss.detach())
                reg_norms.append(norm.detach())

        self._update_ema(actor)
        self._last_rollout = None
        stats["nabla_reg_loss"] = float(torch.stack(reg_losses).mean()) if reg_losses else 0.0
        stats["gradient_norm"] = float(torch.stack(reg_norms).mean()) if reg_norms else 0.0
        stats["nabla_skipped_batches"] = skipped_batches
        stats["loss"] = float(loss.detach())
        return stats

    def _update_ema(self, actor):
        """Polyak average the actor with standard warmup."""
        import torch

        decay = float(self.settings.get("ema_decay", 0.999))
        if decay <= 0:
            return
        eff_decay = min(decay, (1.0 + self.ema_steps) / (10.0 + self.ema_steps))
        self.ema_steps += 1
        with torch.no_grad():
            for ema_p, src_p in zip(self.ema_actor.parameters(), actor.parameters(), strict=True):
                ema_p.lerp_(src_p, 1.0 - eff_decay)

    def update(self):
        """Fit detached TD(lambda) targets to the critic, then Polyak-update target."""
        import torch
        from torch import nn

        observation, targets, active = self.critic_buffer
        indices = active.nonzero(as_tuple=False).flatten()
        if not len(indices):
            raise RuntimeError(f"{self.variant} rollout contains no active transitions")
        obs_dev = observation["state"].device
        losses, norms = [], []
        grad_clip = float(self.settings.get("critic_grad_clip", 1.0))
        microbatch_size = self.settings.get("critic_microbatch_size")
        with _deterministic_cudnn():
            for _ in range(self.settings["critic_iterations"]):
                order = indices[torch.randperm(len(indices), device=indices.device)]
                for batch in order.tensor_split(min(self.settings["critic_batches"], len(indices))):
                    self.optimizer.zero_grad(set_to_none=True)
                    chunks = batch.split(microbatch_size) if microbatch_size else (batch,)
                    batch_loss = 0.0
                    for chunk in chunks:
                        stored_idx = chunk.to(obs_dev)
                        batch_obs = {name: tensor[stored_idx].to(self.device) for name, tensor in observation.items()}
                        prediction = self.critic(batch_obs)
                        loss = ((prediction - targets[chunk].to(self.device)) ** 2).mean()
                        (loss * (len(chunk) / len(batch))).backward()
                        batch_loss = batch_loss + loss.detach() * (len(chunk) / len(batch))
                    norm = nn.utils.clip_grad_norm_(self.critic.parameters(), grad_clip, error_if_nonfinite=True)
                    self.optimizer.step()
                    losses.append(batch_loss)
                    norms.append(norm.detach())
        with torch.no_grad():
            for target, source in zip(self.target.parameters(), self.critic.parameters(), strict=True):
                target.lerp_(source, self.settings["target_tau"])
        self.critic_buffer = None
        return {
            "critic_loss": float(torch.stack(losses).mean()),
            "critic_gradient_norm": float(torch.stack(norms).mean()),
            "critic_target_mean": float(targets[indices].mean()),
            "actor_bootstrap_mean": self.bootstrap_mean,
        }

    def state_dict(self):
        return {
            "variant": self.variant,
            "critic": self.critic.state_dict(),
            "target": self.target.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "ema_actor": self.ema_actor.state_dict(),
            "ema_steps": self.ema_steps,
            "target_buffer": self.target_buffer.state_dict(),
            "iteration": self.iteration,
        }

    def load_state_dict(self, saved):
        self.critic.load_state_dict(saved["critic"])
        self.target.load_state_dict(saved["target"])
        self.optimizer.load_state_dict(saved["optimizer"])
        self.ema_actor.load_state_dict(saved["ema_actor"])
        self.ema_steps = saved["ema_steps"]
        self.target_buffer.load_state_dict(saved["target_buffer"])
        self.iteration = saved["iteration"]
