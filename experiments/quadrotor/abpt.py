# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Amended BPTT adapted from VisFly-Lab, equations 13-18; see CITATION.md.

Use the native twin-Q architecture to compare the objective against Q-SHAC.
The actor differentiates through a fixed online critic, whereas TD(lambda)
targets use the frozen target critic. Visited states initialize new windows;
critic fitting uses only the newly collected on-policy transitions.
"""

from .shac import lambda_returns
from .shac_q import QSHAC


class VisitedStates:
    """Keep a bounded CPU history with each state's original scene assignment.

    Rows are control instants and columns are environments. Sampling independently
    within each column prevents transplanting states into different obstacle maps.
    Flight history, motor state, task memory and episode counters travel together.
    The environment's reset RNG continues forward when a visited state is restored.
    """

    def __init__(self, capacity, seed):
        import torch

        self.capacity = capacity
        self.data = None
        self.count = 0
        self.generator = torch.Generator().manual_seed(seed)

    @staticmethod
    def capture(environment):
        """Capture the complete detached per-environment Markov state."""
        saved = environment.state_dict()
        # A fixed target is configuration-wide; randomized targets have rows.
        if environment.target.ndim == 1:
            saved["tensors"].pop("target")
        return {
            key: value
            for key, value in saved.items()
            if key not in ("configuration", "generator") and value is not None
        }

    def extend(self, states):
        """Transfer one window to CPU in batches and retain its newest states."""
        import torch
        from torch.utils._pytree import tree_map

        if not self.capacity:
            return
        incoming = tree_map(lambda *values: torch.stack(values).cpu(), states[0], *states[1:])
        self.data = incoming if self.data is None else tree_map(lambda a, b: torch.cat((a, b)), self.data, incoming)
        self.data = tree_map(lambda value: value[-self.capacity :].clone(), self.data)
        self.count = self.data["reward"].shape[0]

    def initialize(self, environment):
        """Sample without mixing scenes or rewinding random resets."""
        import torch
        from torch.utils._pytree import tree_map

        if not self.count:
            return environment.get_observation()
        columns = torch.arange(environment.num_envs)
        rows = torch.randint(self.count, (environment.num_envs,), generator=self.generator)
        sampled = tree_map(lambda value: value[rows, columns], self.data)
        environment.load_state_dict(
            {**sampled, "configuration": environment.configuration, "generator": environment.generator.get_state()}
        )
        return environment.get_observation()

    def state_dict(self):
        """Include history and sampling RNG in recoverable training checkpoints."""
        return {"data": self.data, "count": self.count, "generator": self.generator.get_state()}

    def load_state_dict(self, saved):
        """Restore CPU history independently of the training device."""
        from torch.utils._pytree import tree_map

        self.data = tree_map(lambda value: value.cpu(), saved["data"]) if saved["data"] is not None else None
        self.count = saved["count"]
        self.generator.set_state(saved["generator"].cpu())


class ABPT(QSHAC):
    """Average N-step and 0-step objectives with visited-state initialization.

    This native adaptation retains twin shared-feature Q networks for controlled
    comparisons, using their minimum consistently. Unlike historical Q-SHAC,
    both the actor and critic use the same discount and pre-reset timeout state.
    A zero 0-step weight or zero history capacity selects explicit ablations.
    """

    def __init__(self, actor, observation, settings):
        super().__init__(actor, observation, settings)
        self.visited = VisitedStates(settings["state_capacity"], settings["state_seed"])
        self.zero_mean = 0.0

    def rollout(self, actor, environment, observation, *, horizon, discount, stochastic, checkpoint_actor, sum_rewards):
        """Differentiate both returns while keeping critic weights fixed."""
        import torch
        from torch.func import functional_call
        from torch.utils.checkpoint import checkpoint

        if not sum_rewards:
            raise ValueError("ABPT requires the time-summed objective")
        observation = self.visited.initialize(environment)
        fixed_parameters = {name: parameter.detach() for name, parameter in self.critic.named_parameters()}

        def fixed_q(obs, action):
            return functional_call(self.critic, fixed_parameters, (obs, action)).min(-1).values

        observations, actions, rewards, values, dones, active, states = [], [], [], [], [], [], []
        weight = torch.ones(environment.num_envs, device=environment.device)
        total, zero_total, bootstrap_total = (
            torch.zeros_like(weight),
            torch.zeros_like(weight),
            torch.zeros_like(weight),
        )
        start = torch.ones_like(weight, dtype=torch.bool)
        for step in range(horizon):
            if self.visited.capacity:
                states.append(self.visited.capture(environment))
            observations.append({key: value.detach().clone() for key, value in observation.items()})
            action = (
                checkpoint(actor, observation, deterministic=not stochastic, use_reentrant=False)
                if checkpoint_actor
                else actor(observation, deterministic=not stochastic)
            )
            if step == 0 or bool(start.any()):
                zero_total = zero_total + torch.where(start & environment.active, fixed_q(observation, action), 0)
            observation, reward, terminal, timeout, info = environment.step(action)
            valid = ~terminal & info["active"]
            next_observation = {
                key: torch.where(valid.reshape((-1,) + (1,) * (value.ndim - 1)), value, 0)
                for key, value in info["terminal_observation"].items()
            }
            boundary = timeout | (step == horizon - 1)
            with torch.no_grad():
                next_action = actor(next_observation, deterministic=not stochastic)
                next_value = torch.where(valid, self.target(next_observation, next_action).min(-1).values, 0)
            # Only window/time-limit endpoints need a graph through the online Q.
            if step == horizon - 1 or bool(timeout.any()):
                next_action = actor(next_observation, deterministic=not stochastic)
                online_value = fixed_q(next_observation, next_action)
                bootstrap = torch.where(boundary & valid, discount * weight * online_value, 0)
                bootstrap_total = bootstrap_total + bootstrap.detach()
                total = total + bootstrap
            total = total + weight * reward
            weight = torch.where(terminal | timeout, 1.0, weight * discount)
            start = terminal | timeout
            actions.append(action.detach())
            rewards.append(reward.detach())
            values.append(next_value)
            dones.append(terminal | timeout | ~info["active"])
            active.append(info["active"])
        targets = lambda_returns(
            torch.stack(rewards),
            torch.stack(values),
            torch.stack(dones),
            discount=discount,
            trace_lambda=self.settings["trace_lambda"],
        )
        self.buffer = (
            {key: torch.cat([obs[key] for obs in observations]) for key in observations[0]},
            torch.cat(actions),
            targets.flatten(),
            torch.cat(active),
        )
        if states:
            self.visited.extend(states)
        self.bootstrap_mean = float(bootstrap_total.mean())
        self.reward_loss = float(-total.detach().mean()) + self.bootstrap_mean
        self.zero_mean = float(zero_total.detach().mean())
        mixture = self.settings["zero_weight"]
        return -((1 - mixture) * total + mixture * zero_total).mean()

    def update(self):
        metrics = super().update()
        return {**metrics, "actor_zero_q_mean": self.zero_mean, "visited_state_instants": self.visited.count}

    def state_dict(self):
        return {**super().state_dict(), "visited": self.visited.state_dict()}

    def load_state_dict(self, saved):
        super().load_state_dict(saved)
        self.visited.load_state_dict(saved["visited"])
