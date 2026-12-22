# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Recoverable BPTT and SHAC training through native quadrotor dynamics."""

import json
import math
import shutil
import time

from .config import resolve_configuration
from .environment import EnvironmentQuadrotor
from .manifest import write_manifest
from .optimization import create_optimizer, learning_rate_factor, update_learning_rates
from .policy import PolicyQuadrotor
from .training_log import TrainingLog


def validation_score(row, steps):
    """Rank complete evaluations by task success before secondary flight metrics."""
    if row.get("validation_steps") != steps or "validation_reward" not in row:
        return None
    return tuple(
        row[key]
        for key in (
            "validation_clean_goal_fraction",
            "validation_hover_fraction",
            "validation_survival_fraction",
            "validation_progress_m",
            "validation_reward",
        )
        if key in row
    )


def evaluate(actor, environment, steps):
    """Measure complete independent flights without resetting failed agents."""
    import torch

    observation = environment.reset(seed=173)
    rewards, active = [], []
    failed = torch.zeros(environment.num_envs, dtype=torch.bool, device=environment.device)
    collided = torch.zeros_like(failed)
    reached = torch.zeros_like(failed)
    escaped = torch.zeros_like(failed)
    lengths = torch.zeros(environment.num_envs, device=environment.device)
    initial_position = environment.state[:, :3].detach().clone()
    errors, speeds = [], []
    hover_task = environment.profile.value.startswith("hover")
    with torch.no_grad():
        for _ in range(steps):
            observation, reward, terminal, _, info = environment.step(actor(observation))
            rewards.append(reward)
            active.append(info["active"])
            failed |= terminal & ~info["clean_goal"]
            collided |= info["collision"]
            reached |= info["clean_goal"]
            escaped |= info["escaped"]
            lengths += info["active"]
            if hover_task:
                errors.append((environment.state[:, :3] - environment.target).norm(dim=1))
                speeds.append(environment.state[:, 7:10].norm(dim=1))
    result = {
        "validation_reward": float(torch.stack(rewards).sum() / torch.stack(active).sum().clamp_min(1)),
        "validation_steps": steps,
        "validation_collision_fraction": float(collided.float().mean()),
        "validation_survival_fraction": float((~failed).float().mean()),
    }
    if errors:
        window = min(steps, round(2.0 / environment.solver.control_dt))
        held = (torch.stack(errors[-window:]) < 0.5).all(dim=0)
        held &= (torch.stack(speeds[-window:]) < 0.3).all(dim=0) & ~failed
        result.update(
            validation_hover_fraction=float(held.float().mean()),
            validation_final_position_error_m=float(errors[-1].mean()),
            validation_final_speed_mps=float(speeds[-1].mean()),
        )
    if environment.navigation is not None:
        result.update(
            validation_clean_goal_fraction=float(reached.float().mean()),
            validation_escape_fraction=float(escaped.float().mean()),
            validation_progress_m=float((environment.state[:, 0] - initial_position[:, 0]).mean()),
            validation_episode_length=float(lengths.mean()),
        )
    return result


def train(args, actor, configuration):
    """Optimize a closed-loop actor through native flight with BPTT or SHAC."""
    import torch
    from torch.utils.checkpoint import checkpoint

    environment = EnvironmentQuadrotor(args.num_envs, device=args.device, seed=args.seed, **configuration)
    validation_envs = args.validation_envs or args.num_envs
    checkpoint_actor = args.checkpoint_actor
    reset_each_update = args.reset_each_update
    validation_config_path = args.validation_config
    validation_configuration = (
        json.loads(validation_config_path.read_text()) if validation_config_path else configuration
    )
    validation_configuration = resolve_configuration(validation_configuration)
    validation_steps = args.validation_steps or validation_configuration["max_episode_steps"]
    validation_configuration = {
        **validation_configuration,
        "auto_reset": False,
        "max_episode_steps": max(validation_steps, validation_configuration["max_episode_steps"]),
    }
    validation = EnvironmentQuadrotor(
        validation_envs, device=args.device, requires_grad=False, **validation_configuration
    )
    stochastic = args.stochastic
    sum_rewards = args.sum_rewards
    discount = args.discount
    weight_decay = args.weight_decay
    depth_learning_rate = args.depth_learning_rate
    parameters = actor.parameters()
    if depth_learning_rate is not None:
        if not hasattr(actor, "depth_extractor"):
            raise ValueError("A depth learning rate requires a depth policy")
        depth_parameters = list(actor.depth_extractor.parameters())
        depth_ids = {id(parameter) for parameter in depth_parameters}
        parameters = [
            {"params": [parameter for parameter in actor.parameters() if id(parameter) not in depth_ids]},
            {"params": depth_parameters, "lr": depth_learning_rate},
        ]
    optimizer = create_optimizer(
        parameters,
        name=args.optimizer,
        lr=args.learning_rate,
        weight_decay=weight_decay,
        adamw=args.algorithm in ("shac_q", "shac_q_grad", "abpt", "sapo"),
    )
    initial_rates = [group["lr"] for group in optimizer.param_groups]
    args.output.mkdir(parents=True, exist_ok=True)
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "training-state.pt"
    settings = {
        "seed": args.seed,
        "configuration": environment.configuration,
        "num_envs": args.num_envs,
        "horizon": args.horizon,
        "learning_rate": args.learning_rate,
        "stochastic": stochastic,
        "sum_rewards": sum_rewards,
        "discount": discount,
        "weight_decay": weight_decay,
        "depth_learning_rate": depth_learning_rate,
        "validation_envs": validation_envs,
        "checkpoint_actor": checkpoint_actor,
        "reset_each_update": reset_each_update,
        "validation_configuration": validation.configuration,
        "algorithm": args.algorithm,
    }
    shac = None
    if args.optimizer != "adam":
        settings["optimizer"] = args.optimizer
    schedule = {
        "schedule": args.lr_schedule,
        "final_factor": args.lr_final_factor,
        "half_period_samples": args.lr_half_period_samples,
    }
    if args.lr_schedule != "constant":
        settings["learning_rate_schedule"] = schedule
    if settings["algorithm"] in ("shac", "shac_q", "shac_q_grad", "abpt", "sapo", "nabla_mimic", "nabla_po", "ppo", "grpo"):
        from .shac import SHAC  # noqa: PLC0415

        settings["shac"] = {
            "critic_hidden": tuple(args.critic_hidden),
            "critic_learning_rate": args.critic_learning_rate,
            "critic_iterations": args.critic_iterations,
            "critic_batches": args.critic_batches,
            "critic_buffer_device": args.critic_buffer_device,
            "critic_microbatch_size": args.critic_microbatch_size,
            "trace_lambda": args.trace_lambda,
            "target_tau": args.target_tau,
        }
        if settings["algorithm"] in ("shac_q", "shac_q_grad", "abpt"):
            from .shac_q import QSHAC  # noqa: PLC0415

            settings["shac"]["critic_discount"] = args.critic_discount
            settings["shac"]["formulation_version"] = 2
            if args.optimizer != "adam":
                settings["shac"]["optimizer"] = args.optimizer
            if settings["algorithm"] == "shac_q_grad":
                settings["shac"]["attached_bootstrap"] = True
            if settings["algorithm"] == "abpt":
                from .abpt import ABPT  # noqa: PLC0415

                settings["shac"].update(
                    zero_weight=args.abpt_zero_weight,
                    state_capacity=args.abpt_state_capacity,
                    state_seed=args.seed,
                    critic_discount=discount,
                    formulation_version=1,
                )
                shac = ABPT(actor, environment.get_observation(), settings["shac"])
            else:
                shac = QSHAC(actor, environment.get_observation(), settings["shac"])
            if args.init_critic_checkpoint is not None:
                initial = torch.load(args.init_critic_checkpoint, map_location=environment.device, weights_only=True)
                if initial["format"] != "quadrotor.q-init.v1":
                    raise ValueError("Unsupported critic initialization format")
                # Critic features alias the actor; mismatched initialization must not overwrite it.
                for key, value in shac.critic.state_dict().items():
                    if key.startswith(("state.", "depth.")) and not torch.equal(value, initial["critic"][key]):
                        raise ValueError("Initial actor and critic features differ")
                shac.critic.load_state_dict(initial["critic"])
                shac.target.load_state_dict(initial["target"])
        elif settings["algorithm"] == "sapo":
            from .sapo import SAPO  # noqa: PLC0415

            settings["shac"].update(
                initial_temperature=args.entropy_temperature,
                temperature_learning_rate=args.temperature_learning_rate,
            )
            shac = SAPO(actor, environment.get_observation(), settings["shac"])
        elif settings["algorithm"] in ("nabla_mimic", "nabla_po"):
            from .nabla import NablaLearner  # noqa: PLC0415

            settings["shac"].update(
                cot_clip=args.nabla_cot_clip,
                target_clip=args.nabla_target_clip,
                target_steps=args.nabla_target_steps,
                target_windows=args.nabla_target_windows,
                target_batch=(
                    args.nabla_target_batch
                    if args.nabla_target_batch is not None
                    else (
                        args.num_envs * args.horizon
                        if settings["algorithm"] == "nabla_po"
                        else math.ceil(args.num_envs * args.horizon / args.nabla_target_steps)
                    )
                ),
                step_rms=args.nabla_step_rms,
                step_floor=args.nabla_step_floor,
                target_decay_steps=None,
                act_noise=args.nabla_act_noise,
                ema_decay=args.nabla_ema_decay,
                action_bound=args.nabla_action_bound,
                critic_activation="silu",
                critic_layer_norm=True,
                critic_grad_clip=1.0,
            )
            shac = NablaLearner(
                actor, environment.get_observation(), settings["shac"], variant=settings["algorithm"]
            )
        elif settings["algorithm"] in ("ppo", "grpo"):
            from .rl import GRPO, PPO  # noqa: PLC0415

            settings["shac"].update(
                clip_eps=args.rl_clip_eps,
                entropy_coef=args.rl_entropy_coef,
                ppo_epochs=args.rl_epochs,
                ppo_minibatches=args.rl_minibatches,
                actor_grad_clip=0.5,
                critic_grad_clip=0.5,
                group_size=args.grpo_group_size,
                kl_coef=args.grpo_kl_coef,
                grpo_ref_refresh=args.grpo_ref_refresh,
            )
            shac = (PPO if settings["algorithm"] == "ppo" else GRPO)(
                actor, environment.get_observation(), settings["shac"]
            )
        else:
            shac = SHAC(actor, environment.get_observation(), settings["shac"])
    first_update = 0
    metrics = []
    if args.resume:
        saved = torch.load(state_path, map_location="cpu", weights_only=True)
        if settings["algorithm"] in ("nabla_mimic", "nabla_po"):
            saved_decay = saved["settings"].get("shac", {}).get("target_decay_steps")
            settings["shac"]["target_decay_steps"] = saved_decay
        if saved["settings"] != settings:
            raise ValueError("Resume settings differ from the saved training run")
        actor.load_state_dict(saved["actor"])
        optimizer.load_state_dict(saved["optimizer"])
        if shac is not None:
            shac.load_state_dict(saved["shac"])
        torch.set_rng_state(saved["torch_rng"])
        if environment.device.type == "cuda":
            torch.cuda.set_rng_state(saved["cuda_rng"], environment.device)
        environment.generator.set_state(saved["environment_rng"])
        if not reset_each_update:
            environment.load_state_dict(saved["environment_state"])
        first_update = saved["update"]
        metrics = saved["metrics"]
    else:
        if state_path.exists() or args.checkpoint.exists():
            raise FileExistsError("Training output exists; select a new output or use --resume")
        if settings["algorithm"] in ("nabla_mimic", "nabla_po"):
            shac.settings["target_decay_steps"] = args.updates
        eval_actor = shac.eval_actor(actor) if hasattr(shac, "eval_actor") else actor
        metrics = [{"update": 0, **evaluate(eval_actor, validation, validation_steps)}]

    write_manifest(
        args.output / "manifest.json",
        environment.configuration,
        checkpoint=args.init_checkpoint,
        device=environment.device,
        resume=args.resume,
    )

    def save(update):
        """Publish complete checkpoints through atomic file replacement."""
        temporary = args.checkpoint.with_suffix(args.checkpoint.suffix + ".tmp")
        export_actor = shac.eval_actor(actor) if hasattr(shac, "eval_actor") else actor
        PolicyQuadrotor.save(temporary, export_actor, environment_configuration=environment.configuration)
        temporary.replace(args.checkpoint)
        temporary = state_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "settings": settings,
                "update": update,
                "actor": actor.state_dict(),
                "optimizer": optimizer.state_dict(),
                **({"shac": shac.state_dict()} if shac is not None else {}),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(environment.device) if environment.device.type == "cuda" else None,
                "environment_rng": environment.generator.get_state(),
                "environment_state": environment.state_dict() if not reset_each_update else None,
                "metrics": metrics,
            },
            temporary,
        )
        temporary.replace(state_path)
        temporary = args.output / "train.json.tmp"
        temporary.write_text(json.dumps({**settings, "metrics": metrics}, indent=2) + "\n")
        temporary.replace(args.output / "train.json")
        current_score = validation_score(metrics[-1], validation_steps)
        if current_score is not None and current_score >= max(
            score for row in metrics if (score := validation_score(row, validation_steps)) is not None
        ):
            for source, best in (
                (args.checkpoint, args.checkpoint.with_stem(args.checkpoint.stem + ".best")),
                (state_path, state_path.with_stem(state_path.stem + ".best")),
            ):
                temporary = best.with_suffix(best.suffix + ".tmp")
                shutil.copyfile(source, temporary)
                temporary.replace(best)

    actor.train()
    save(first_update)
    training_started = time.perf_counter()
    max_seconds = args.max_seconds
    previous_wall_seconds = metrics[-1].get("wall_seconds", 0)
    with (
        TrainingLog(
            args.output,
            enabled=not args.no_tensorboard,
        ) as telemetry,
        (args.output / "train.jsonl").open("w") as log,
    ):
        # Replay saved history so enabling logging on resume retains earlier metrics.
        for row in metrics:
            telemetry.write(row)
        for row in metrics[1:]:
            log.write(json.dumps(row) + "\n")
        log.flush()
        for update in range(first_update + 1, args.updates + 1):
            started = time.perf_counter()
            factor = learning_rate_factor(update * args.num_envs * args.horizon, **schedule)
            update_learning_rates(optimizer, initial_rates, factor)
            if shac is not None and shac.optimizer is not None:
                update_learning_rates(
                    shac.optimizer, [args.critic_learning_rate] * len(shac.optimizer.param_groups), factor
                )
            observation = environment.reset() if reset_each_update or update == 1 else environment.get_observation()
            if settings["algorithm"] in ("ppo", "grpo"):
                shac.rollout(
                    actor,
                    environment,
                    observation,
                    horizon=args.horizon,
                    discount=discount,
                )
                row = {"update": update, **shac.step_update(actor, optimizer)}
                row["learning_rate"] = optimizer.param_groups[0]["lr"]
                if shac.optimizer is not None:
                    row["critic_learning_rate"] = shac.optimizer.param_groups[0]["lr"]
                environment.detach()
                row["elapsed_seconds"] = time.perf_counter() - started
                row["samples_per_second"] = args.num_envs * args.horizon / row["elapsed_seconds"]
                row["samples"] = update * args.num_envs * args.horizon
                budget_reached = max_seconds is not None and time.perf_counter() - training_started >= max_seconds
                if update % args.eval_interval == 0 or update == args.updates or budget_reached:
                    row.update(evaluate(shac.eval_actor(actor) if hasattr(shac, "eval_actor") else actor, validation, validation_steps))
                    print(json.dumps(row), flush=True)
                row["wall_seconds"] = previous_wall_seconds + time.perf_counter() - training_started
                metrics.append(row)
                telemetry.write(row)
                log.write(json.dumps(row) + "\n")
                log.flush()
                if "validation_reward" in row:
                    save(update)
                if budget_reached:
                    break
                continue
            if shac is not None:
                loss = shac.rollout(
                    actor,
                    environment,
                    observation,
                    horizon=args.horizon,
                    discount=discount,
                    stochastic=stochastic,
                    checkpoint_actor=checkpoint_actor,
                    sum_rewards=sum_rewards,
                )
            else:
                rewards = []
                weight = torch.ones(args.num_envs, device=environment.device)
                for _ in range(args.horizon):
                    action = (
                        checkpoint(actor, observation, deterministic=not stochastic, use_reentrant=False)
                        if checkpoint_actor
                        else actor(observation, deterministic=not stochastic)
                    )
                    observation, reward, terminal, timeout, _ = environment.step(action)
                    rewards.append(reward * weight)
                    weight = torch.where(terminal | timeout, 1.0, weight * discount)
                returns = torch.stack(rewards)
                loss = -returns.sum(dim=0).mean() if sum_rewards else -returns.mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            if settings["algorithm"] in ("nabla_mimic", "nabla_po"):
                nabla_stats = shac.step_actor_targets(actor, optimizer, loss)
                environment.detach()
                row = {"update": update, **nabla_stats}
                row["learning_rate"] = optimizer.param_groups[0]["lr"]
                row["critic_learning_rate"] = shac.optimizer.param_groups[0]["lr"]
            else:
                optimizer.zero_grad()
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5, error_if_nonfinite=True)
                optimizer.step()
                environment.detach()
                row = {"update": update, "loss": float(loss.detach()), "gradient_norm": float(norm)}
                row["learning_rate"] = optimizer.param_groups[0]["lr"]
                if shac is not None:
                    row["critic_learning_rate"] = shac.optimizer.param_groups[0]["lr"]
                row["mean_head_weight_gradient_norm"] = float(actor._mean_layer.weight.grad.norm())
            if shac is not None:
                row.update(shac.update())
            row["elapsed_seconds"] = time.perf_counter() - started
            row["samples_per_second"] = args.num_envs * args.horizon / row["elapsed_seconds"]
            row["samples"] = update * args.num_envs * args.horizon
            budget_reached = max_seconds is not None and time.perf_counter() - training_started >= max_seconds
            if update % args.eval_interval == 0 or update == args.updates or budget_reached:
                row.update(evaluate(shac.eval_actor(actor) if hasattr(shac, "eval_actor") else actor, validation, validation_steps))
                print(json.dumps(row), flush=True)
            row["wall_seconds"] = previous_wall_seconds + time.perf_counter() - training_started
            metrics.append(row)
            telemetry.write(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            if "validation_reward" in row:
                save(update)
            if budget_reached:
                break
