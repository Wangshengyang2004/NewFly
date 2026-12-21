# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Continue a complete navigation snapshot with one controlled learning change.

Every branch retains optimizer moments, target weights, flight memory and RNG.
The legacy exit-bounds default is upgraded explicitly, without relaxing other
configuration checks. These experiments do not change existing checkpoints.

Run with ``python -m experiments.quadrotor.tools.qshac_ablation --help``.
"""

import argparse
import copy
import hashlib
import json
import shutil
import time
from pathlib import Path

import warp as wp

from experiments.quadrotor.config import resolve_configuration
from experiments.quadrotor.environment import EnvironmentQuadrotor
from experiments.quadrotor.manifest import write_manifest
from experiments.quadrotor.optimization import learning_rate_factor, update_learning_rates
from experiments.quadrotor.policy import PolicyQuadrotor
from experiments.quadrotor.shac_q import QSHAC
from experiments.quadrotor.train import evaluate, validation_score
from experiments.quadrotor.training_log import TrainingLog


def write_json(path, value):
    """Publish a receipt without exposing a partially written JSON document."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def upgrade_configuration(configuration):
    """Accept only the known addition of the inactive navigation exit default."""
    expected = copy.deepcopy(configuration)
    expected.setdefault("navigation_exit_bounds", None)
    resolved = resolve_configuration(configuration)
    if resolved != expected:
        raise ValueError("Snapshot configuration differs beyond the known exit-bounds default")
    return resolved


def action_change(before, after):
    """Measure movement of the action function on a fixed observation probe."""
    delta = after - before
    return float(delta.square().mean().sqrt())


def encoder_vector(actor):
    """Copy the shared encoder parameters to attribute optimizer movement."""
    import torch

    return torch.cat(
        [
            parameter.detach().flatten()
            for module in (actor.state_extractor, actor.depth_extractor)
            for parameter in module.parameters()
        ]
    ).clone()


def run(args):
    """Run one resumable branch, retaining first-episode validation semantics."""
    import torch

    wp.init()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output / "training-state.pt"
    resumed = state_path.exists()
    saved = torch.load(state_path if resumed else args.snapshot, map_location="cpu", weights_only=True)
    settings = copy.deepcopy(saved["settings"])
    if settings["num_envs"] != 64 or settings["horizon"] != 384:
        raise ValueError("This experiment requires the 64-environment, 384-control navigation snapshot")
    origin = {
        "snapshot": str(args.snapshot.resolve()),
        "sha256": hashlib.sha256(args.snapshot.read_bytes()).hexdigest(),
        "branch": args.branch,
        "start_update": 2400,
    }
    if resumed and saved["experiment"] != origin:
        raise ValueError("Existing branch has a different experiment identity")
    if not resumed and saved["update"] != origin["start_update"]:
        raise ValueError("Expected the selected best snapshot at update 2400")
    configuration = upgrade_configuration(settings["configuration"])
    validation_configuration = upgrade_configuration(settings["validation_configuration"])
    settings["configuration"] = configuration
    settings["validation_configuration"] = validation_configuration
    environment = EnvironmentQuadrotor(64, device=args.device, **configuration)
    flight_snapshot = dict(saved["environment_state"], configuration=configuration)
    environment.load_state_dict(flight_snapshot)
    validation = EnvironmentQuadrotor(
        settings["validation_envs"], device=args.device, requires_grad=False, **validation_configuration
    )
    initial_policy = torch.load(args.actor, map_location="cpu", weights_only=True)
    actor_configuration = dict(initial_policy["configuration"])
    if args.branch == "std_reference":
        actor_configuration["std_bounds"] = (0.1, 1.0)
    actor = PolicyQuadrotor.create(**actor_configuration, device=args.device)
    actor.load_state_dict(saved["actor"])
    actor.environment_configuration = configuration
    actor.train()
    learner_settings = settings["shac"]
    if args.branch == "terminal_timeout":
        learner_settings["timeout_bootstrap"] = "terminal"
        learner_settings["formulation_version"] = 3
    learner = QSHAC(actor, environment.get_observation(), learner_settings)
    learner.load_state_dict(saved["shac"])
    optimizer = torch.optim.AdamW(actor.parameters(), lr=settings["learning_rate"], weight_decay=0)
    optimizer.load_state_dict(saved["optimizer"])
    probe = {key: value.detach().clone() for key, value in environment.get_observation().items()}
    if resumed:
        probe = {key: value.to(environment.device) for key, value in saved["fixed_probe"].items()}
    metrics = (
        saved["metrics"]
        if resumed
        else [
            {
                "update": saved["update"],
                "samples": saved["update"] * 64 * settings["horizon"],
                **evaluate(actor, validation, validation_configuration["max_episode_steps"]),
            }
        ]
    )
    # Restore after constructors and initial evaluation, so all forks start at the same RNG state.
    torch.set_rng_state(saved["torch_rng"])
    torch.cuda.set_rng_state(saved["cuda_rng"], environment.device)
    first_update = saved["update"]
    best_score = max(
        validation_score(row, validation_configuration["max_episode_steps"])
        for row in metrics
        if "validation_reward" in row
    )
    write_manifest(
        args.output / "manifest.json", configuration, checkpoint=args.snapshot, device=args.device, resume=resumed
    )
    protocol = {
        **origin,
        "end_update": args.updates,
        "additional_updates": args.updates - origin["start_update"],
        "num_envs": 64,
        "horizon": 384,
        "actor_configuration": actor_configuration,
        "settings": settings,
        "explicit_configuration_upgrade": "Add navigation_exit_bounds=None only",
        "intervention": {
            "control": "Unchanged historical recipe; check replay against existing logs",
            "low_lr": "Both optimizer rates fixed at 0.0002; keep existing moments",
            "std_reference": "Only target sampling bounds change to [0.1,1.0]; preserve all weights",
            "terminal_timeout": "Only timeout Q inputs change to pre-reset terminal observations",
        }[args.branch],
    }
    write_json(args.output / "protocol.json", protocol)
    baseline = json.loads((args.snapshot.parent / "train.json").read_text())["metrics"]
    baseline = {row["update"]: row for row in baseline}
    started = time.perf_counter()
    previous_seconds = metrics[-1].get("branch_wall_seconds", 0)

    def save(update, best=False):
        temporary = state_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "experiment": origin,
                "settings": settings,
                "update": update,
                "actor": actor.state_dict(),
                "optimizer": optimizer.state_dict(),
                "shac": learner.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(environment.device),
                "environment_rng": environment.generator.get_state(),
                "environment_state": environment.state_dict(),
                "fixed_probe": {key: value.cpu() for key, value in probe.items()},
                "metrics": metrics,
            },
            temporary,
        )
        temporary.replace(state_path)
        policy = args.output / "policy.pt"
        temporary = policy.with_suffix(".pt.tmp")
        PolicyQuadrotor.save(temporary, actor, environment_configuration=configuration)
        temporary.replace(policy)
        if best:
            shutil.copyfile(state_path, args.output / "training-state.best.pt")
            shutil.copyfile(policy, args.output / "policy.best.pt")

    if not resumed:
        save(first_update, best=True)
    with TrainingLog(args.output) as telemetry, (args.output / "train.jsonl").open("w") as log:
        for row in metrics:
            telemetry.write(row)
            log.write(json.dumps(row) + "\n")
        log.flush()
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"], environment.device)
        for update in range(first_update + 1, args.updates + 1):
            tick = time.perf_counter()
            factor = learning_rate_factor(update * 64 * settings["horizon"], **settings["learning_rate_schedule"])
            actor_rate = 0.0002 if args.branch == "low_lr" else settings["learning_rate"] * factor
            critic_rate = 0.0002 if args.branch == "low_lr" else settings["shac"]["critic_learning_rate"] * factor
            update_learning_rates(optimizer, [actor_rate], 1)
            update_learning_rates(learner.optimizer, [critic_rate], 1)
            with torch.no_grad():
                actions_before = actor(probe)
                encoder_before = encoder_vector(actor)
            loss = learner.rollout(
                actor,
                environment,
                environment.get_observation(),
                horizon=settings["horizon"],
                discount=settings["discount"],
                stochastic=False,
                checkpoint_actor=True,
                sum_rewards=True,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5, error_if_nonfinite=True)
            optimizer.step()
            environment.detach()
            with torch.no_grad():
                actions_after_actor = actor(probe)
                encoder_after_actor = encoder_vector(actor)
            critic_metrics = learner.update()
            with torch.no_grad():
                actions_after_critic = actor(probe)
                encoder_after_critic = encoder_vector(actor)
                actor_delta = encoder_after_actor - encoder_before
                critic_delta = encoder_after_critic - encoder_after_actor
                denominator = actor_delta.norm() * critic_delta.norm()
                cosine = float((actor_delta @ critic_delta) / denominator) if denominator > 0 else 0.0
            row = {
                "update": update,
                "samples": update * 64 * settings["horizon"],
                "branch_samples": (update - origin["start_update"]) * 64 * settings["horizon"],
                "loss": float(loss.detach()),
                "gradient_norm": float(norm),
                "learning_rate": actor_rate,
                "critic_learning_rate": critic_rate,
                **critic_metrics,
                "actor_action_change_rms": action_change(actions_before, actions_after_actor),
                "critic_action_change_rms": action_change(actions_after_actor, actions_after_critic),
                "actor_encoder_step_l2": float(actor_delta.norm()),
                "critic_encoder_step_l2": float(critic_delta.norm()),
                "encoder_step_cosine": cosine,
                "probe_action_saturated_fraction": float((actions_after_critic.abs() > 0.95).float().mean()),
                "elapsed_seconds": time.perf_counter() - tick,
            }
            if args.branch == "control":
                comparisons = {
                    key: abs(row[key] - baseline[update][key])
                    for key in ("loss", "gradient_norm", "critic_loss", "critic_target_mean", "actor_bootstrap_mean")
                }
                row["replay_max_abs_error"] = max(comparisons.values())
                if update == origin["start_update"] + 1 and any(
                    delta > 0.0002 * max(1, abs(baseline[update][key])) for key, delta in comparisons.items()
                ):
                    raise RuntimeError(f"Control update {update} differs from the original log: {comparisons}")
            checkpoint = update % args.eval_interval == 0 or update == args.updates
            if checkpoint:
                row.update(evaluate(actor, validation, validation_configuration["max_episode_steps"]))
            row["branch_wall_seconds"] = previous_seconds + time.perf_counter() - started
            metrics.append(row)
            telemetry.write(row)
            log.write(json.dumps(row) + "\n")
            log.flush()
            write_json(
                args.output / "status.json",
                {
                    "status": "running",
                    "branch": args.branch,
                    "update": update,
                    "target_update": args.updates,
                    "last_metrics": row,
                },
            )
            if checkpoint:
                score = validation_score(row, validation_configuration["max_episode_steps"])
                is_best = score >= best_score
                best_score = max(score, best_score)
                save(update, best=is_best)
                print(json.dumps(row), flush=True)
    write_json(args.output / "train.json", {**protocol, "metrics": metrics})
    write_json(
        args.output / "status.json",
        {
            "status": "complete",
            "branch": args.branch,
            "update": args.updates,
            "last_metrics": metrics[-1],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branch", choices=("control", "low_lr", "std_reference", "terminal_timeout"), required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--actor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=3600)
    parser.add_argument("--eval-interval", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as error:
        args.output.mkdir(parents=True, exist_ok=True)
        write_json(args.output / "status.json", {"status": "failed", "error": repr(error)})
        raise


if __name__ == "__main__":
    main()
