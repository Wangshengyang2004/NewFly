# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Train or play native quadrotor experiments from the repository checkout."""

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import warp as wp

from newton.quadrotor import Quadrotor

from .config import resolve_configuration
from .environment import EnvironmentQuadrotor
from .evaluate import play
from .policy import PolicyQuadrotor
from .train import train


def _create_parser():
    """Declare command options without initializing simulation or training."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("train", "play", "evaluate"))
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--profile", choices=[profile.value for profile in EnvironmentQuadrotor.Profile])
    parser.add_argument("--state-limits", choices=("none", "bounded"))
    parser.add_argument("--physics-dt", type=float)
    parser.add_argument("--scene", type=Path)
    parser.add_argument("--drone-config", type=Path)
    parser.add_argument(
        "--environment-config", type=Path, help="Explicit serialized EnvironmentQuadrotor configuration"
    )
    parser.add_argument("--integrator", choices=("euler", "rk4"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--viewer", choices=("none", "gl", "usd"), default="none")
    parser.add_argument("--headless", action="store_true", help="Render the GL viewer without a desktop window")
    parser.add_argument("--video", type=Path, help="Record GL playback as an MP4 at simulation speed")
    parser.add_argument("--visual-asset", type=Path, help="Native USD drone display mesh for viewer playback")
    parser.add_argument("--closeup", action="store_true", help="Track one drone closely in GL playback")
    parser.add_argument("--hide-trajectories", action="store_true", help="Hide trajectory overlays during playback")
    parser.add_argument("--baseline-starts", action="store_true", help="Use five fixed lateral starts at x=2 m")
    parser.add_argument(
        "--navigation-benchmark",
        action="store_true",
        help="Evaluate five starts per scene, 9 m/s targets, 512 controls and native 480x640 depth",
    )
    parser.add_argument(
        "--benchmark-camera",
        choices=("pooled", "training"),
        default="pooled",
        help="Navigation benchmark depth: pooled 480x640 or the checkpoint's training camera",
    )
    parser.add_argument("--one-episode", action="store_true", help="Record one episode per agent without auto-reset")
    parser.add_argument(
        "--policy-config", type=Path, help="Explicit PolicyQuadrotor.create network settings for a new run"
    )
    parser.add_argument("--init-checkpoint", type=Path, help="Warm-start actor weights in a new training run")
    parser.add_argument("--task-version", choices=("native-v2", "field-v1"))
    parser.add_argument("--resume", action="store_true", help="Resume the training state in --output")
    parser.add_argument("--updates", type=int, help="Total updates: visual hover 500, state hover 300, other tasks 50")
    parser.add_argument("--horizon", type=int, help="Gradient window: GRPO full episode (256/768), NablaPO 8, NablaMimic 64, hover 64, other Q-SHAC 150, otherwise 24")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--max-episode-steps", type=int)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--optimizer",
        choices=("adam", "muon"),
        default="adam",
        help="Actor and Q critic optimizer; Muon matrices with AdamW for other parameters",
    )
    parser.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    parser.add_argument("--lr-final-factor", type=float, default=0.2)
    parser.add_argument("--lr-half-period-samples", type=int, default=12_000_000)
    parser.add_argument(
        "--init-critic-checkpoint", type=Path, help="Native Q weights and frozen target for a warm start"
    )
    parser.add_argument(
        "--algorithm",
        choices=("bptt", "shac", "shac_q", "shac_q_grad", "abpt", "sapo", "nabla_mimic", "nabla_po", "ppo", "grpo"),
        default="bptt",
    )
    parser.add_argument("--nabla-cot-clip", type=float, help="Per-step BPTT cotangent median-clip multiplier")
    parser.add_argument("--nabla-target-clip", type=float, default=3.0, help="Action-gradient median-clip multiplier")
    parser.add_argument("--nabla-target-steps", type=int, default=8, help="Regression steps per update")
    parser.add_argument("--nabla-target-windows", type=int, default=1, help="Ring buffer window count")
    parser.add_argument("--nabla-target-batch", type=int, default=None, help="Regression minibatch size (default: num_envs * horizon for nabla_po, ceil(num_envs * horizon / target_steps) for nabla_mimic)")
    parser.add_argument("--nabla-step-rms", type=float, default=0.1, help="Target RMS action step size")
    parser.add_argument("--nabla-step-floor", type=float, default=0.3, help="Cosine decay floor for target RMS step")
    parser.add_argument("--nabla-act-noise", type=float, help="Exploration action noise added inside rollout")
    parser.add_argument("--nabla-ema-decay", type=float, default=0.999, help="EMA actor decay (0 disables)")
    parser.add_argument("--nabla-action-bound", type=float, default=1.0, help="Symmetric action clamp for targets")
    parser.add_argument("--rl-clip-eps", type=float, default=0.2, help="PPO/GRPO clipping epsilon")
    parser.add_argument("--rl-entropy-coef", type=float, default=0.01, help="PPO/GRPO entropy bonus coefficient")
    parser.add_argument("--rl-epochs", type=int, default=4, help="PPO/GRPO update epochs per rollout")
    parser.add_argument("--rl-minibatches", type=int, default=4, help="PPO/GRPO minibatches per epoch")
    parser.add_argument("--grpo-group-size", type=int, default=8, help="GRPO group size for advantage normalization")
    parser.add_argument("--grpo-kl-coef", type=float, default=0.01, help="GRPO KL penalty coefficient")
    parser.add_argument("--grpo-ref-refresh", type=int, default=0, help="Refresh GRPO frozen ref actor every N updates (0=never)")
    parser.add_argument(
        "--abpt-zero-weight", type=float, default=0.5, help="0-step mixture weight; zero selects N-step only"
    )
    parser.add_argument(
        "--abpt-state-capacity", type=int, default=4096, help="Visited instants per scene; zero disables replay"
    )
    parser.add_argument("--entropy-temperature", type=float, default=0.01, help="SAPO initial entropy temperature")
    parser.add_argument("--temperature-learning-rate", type=float, default=0.0003)
    parser.add_argument("--critic-discount", type=float, default=0.99, help="Q-SHAC critic return discount")
    parser.add_argument("--critic-hidden", type=int, nargs="+")
    parser.add_argument("--critic-learning-rate", type=float)
    parser.add_argument("--critic-iterations", type=int)
    parser.add_argument("--critic-batches", type=int)
    parser.add_argument(
        "--critic-microbatch-size",
        type=int,
        help="Accumulate critic gradients in chunks without changing optimizer batches",
    )
    parser.add_argument(
        "--critic-buffer-device",
        choices=("device", "cpu"),
        default="device",
        help="Store detached critic observations on the training device or CPU",
    )
    parser.add_argument("--trace-lambda", type=float, default=0.95)
    parser.add_argument(
        "--target-tau", type=float, help="Target fraction: per actor update for SHAC, per critic step for Q-SHAC"
    )
    parser.add_argument(
        "--depth-learning-rate", type=float, help="Optional separate learning rate for the depth encoder"
    )
    parser.add_argument("--discount", type=float, help="Reward discount: BPTT 1, SHAC 0.99, Q-SHAC 0.997")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--max-seconds", type=float, help="Stop after this training budget and save an atomic checkpoint"
    )
    parser.add_argument("--stochastic", action="store_true", help="Train with reparameterized action samples")
    parser.add_argument("--sum-rewards", action="store_true", help="Sum rewards over time before averaging agents")
    parser.add_argument(
        "--separate-std", action="store_true", help="Use a separate hidden network for the sampling std"
    )
    parser.add_argument("--log-std-bounds", type=float, nargs=2, help="Use a learned Gaussian log standard deviation")
    parser.add_argument("--eval-interval", type=int, default=10)
    parser.add_argument("--no-tensorboard", action="store_true", help="Disable TensorBoard event files")
    parser.add_argument(
        "--validation-steps", type=int, help="Independent full-flight validation length; defaults to episode length"
    )
    parser.add_argument("--validation-envs", type=int, default=128)
    parser.add_argument("--validation-config", type=Path, help="Independent validation scene and reset settings")
    parser.add_argument("--checkpoint-actor", action="store_true", help="Recompute actor activations during backward")
    parser.add_argument(
        "--reset-each-update", action="store_true", help="Restart every gradient window for an explicit ablation"
    )
    parser.add_argument("--actor-width", type=int, default=64)
    parser.add_argument("--output", type=Path, default=Path("runs/quadrotor/default"))
    return parser


def _training_budget(profile, *, updates=None, horizon=None, algorithm="bptt", max_episode_steps=None):
    """Resolve omitted task budgets while retaining explicit overrides."""
    hover_task = profile in ("hover", "hover_heading", "hover_visual", "hover_ego", "hover_ego_visual")
    if updates is None:
        updates = 500 if profile in ("hover_visual", "hover_ego_visual") else 300 if hover_task else 50
    if horizon is None:
        if algorithm == "grpo":
            horizon = max_episode_steps if max_episode_steps is not None else (256 if hover_task else 768)
        elif algorithm == "nabla_po":
            horizon = 8
        elif algorithm == "nabla_mimic":
            horizon = 64
        else:
            horizon = (
                64
                if hover_task
                else 150
                if algorithm in ("shac_q", "shac_q_grad", "abpt", "sapo")
                else 24
            )
    return updates, horizon


def _resolve_algorithm_options(args):
    """Fill algorithm defaults once before constructing a trainer."""
    q_shac = args.algorithm in ("shac_q", "shac_q_grad", "abpt")
    for name, value in {
        "critic_hidden": (512, 512) if q_shac else (128, 128),
        "critic_learning_rate": 0.0001 if q_shac else 0.002,
        "critic_iterations": 10 if q_shac else 16,
        "critic_batches": 1 if q_shac else 4,
        "target_tau": 0.005 if q_shac else 0.6,
    }.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.algorithm in ("nabla_mimic", "nabla_po"):
        if args.nabla_cot_clip is None:
            args.nabla_cot_clip = 3.0 if args.algorithm == "nabla_mimic" else 0.0
        if args.nabla_act_noise is None:
            args.nabla_act_noise = 0.1 if args.algorithm == "nabla_mimic" else 0.2
    if args.discount is None:
        args.discount = (
            0.997 if q_shac else 0.99 if args.algorithm in ("shac", "sapo", "nabla_mimic", "nabla_po", "ppo", "grpo") else 1.0
        )


def main():
    """Select training or playback with an explicit checkpoint task contract."""
    parser = _create_parser()
    args = parser.parse_args()
    if args.navigation_benchmark and (args.mode != "evaluate" or args.baseline_starts):
        parser.error("--navigation-benchmark requires evaluate mode and supplies its own starts")
    _resolve_algorithm_options(args)
    if args.algorithm in ("shac_q", "shac_q_grad", "abpt"):
        if args.critic_batches != 1 or args.critic_buffer_device != "device":
            parser.error("Q-SHAC uses one full-rollout critic batch on the training device")
        if args.algorithm != "abpt" and (args.stochastic or not args.sum_rewards):
            parser.error("--algorithm shac_q requires --sum-rewards and deterministic rollouts (omit --stochastic)")
        if not 0 < args.critic_discount <= 1 or not 0 <= args.trace_lambda < 1:
            parser.error("Q-SHAC requires critic discount in (0, 1] and trace lambda in [0, 1)")
    if args.algorithm in ("abpt", "sapo") and (not args.stochastic or not args.sum_rewards):
        parser.error("ABPT and SAPO require --stochastic and --sum-rewards")
    if args.algorithm == "abpt" and args.reset_each_update:
        parser.error("ABPT visited-state initialization is incompatible with --reset-each-update")
    if not math.isfinite(args.abpt_zero_weight) or not 0 <= args.abpt_zero_weight <= 1 or args.abpt_state_capacity < 0:
        parser.error("ABPT requires zero weight in [0, 1] and nonnegative state capacity")
    if args.algorithm in ("nabla_mimic", "nabla_po"):
        if args.stochastic:
            parser.error("NablaMimic and NablaPO use deterministic policy targets with --nabla-act-noise; omit --stochastic")
        for name in (
            "nabla_cot_clip",
            "nabla_target_clip",
            "nabla_step_rms",
            "nabla_step_floor",
            "nabla_act_noise",
            "nabla_ema_decay",
            "nabla_action_bound",
        ):
            if not math.isfinite(getattr(args, name)):
                parser.error(f"--{name.replace('_', '-')} must be finite")
        if args.nabla_target_steps < 1 or args.nabla_target_windows < 1 or (args.nabla_target_batch is not None and args.nabla_target_batch < 1):
            parser.error("Nabla target steps, windows, and batch must be positive")
        if args.nabla_step_rms <= 0 or not 0 < args.nabla_step_floor <= 1:
            parser.error("Nabla step-rms must be positive and step-floor must be in (0, 1]")
        if args.nabla_cot_clip < 0 or args.nabla_target_clip < 0:
            parser.error("Nabla cot-clip and target-clip must be >= 0")
        if not 0 < args.nabla_action_bound <= 1:
            parser.error("Nabla action-bound must be in (0, 1]")
        if args.nabla_act_noise < 0 or args.nabla_ema_decay < 0 or args.nabla_ema_decay >= 1:
            parser.error("Nabla act-noise must be >= 0 and ema-decay must be in [0, 1)")
    if args.algorithm in ("ppo", "grpo"):
        for name in ("rl_clip_eps", "rl_entropy_coef", "grpo_kl_coef"):
            if not math.isfinite(getattr(args, name)):
                parser.error(f"--{name.replace('_', '-')} must be finite")
        if args.rl_clip_eps <= 0 or args.rl_epochs < 1 or args.rl_minibatches < 1:
            parser.error("PPO/GRPO require positive clip-eps, epochs, and minibatches")
        if args.rl_entropy_coef < 0:
            parser.error("PPO/GRPO require non-negative entropy-coef")
        if args.algorithm == "grpo":
            if args.grpo_group_size < 2 or args.grpo_kl_coef < 0 or args.grpo_ref_refresh < 0:
                parser.error("GRPO requires group-size >= 2, kl-coef >= 0, and ref-refresh >= 0")
            if args.num_envs is not None and args.num_envs % args.grpo_group_size != 0:
                parser.error(f"GRPO requires --num-envs ({args.num_envs}) divisible by --grpo-group-size ({args.grpo_group_size})")
    if args.algorithm == "sapo" and args.critic_buffer_device != "device":
        parser.error("SAPO stores its rollout batch on the training device")
    for name in ("entropy_temperature", "temperature_learning_rate"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if args.resume and args.mode != "train":
        parser.error("--resume requires train mode")
    if args.init_checkpoint is not None and (args.mode != "train" or args.resume):
        parser.error("--init-checkpoint requires a new training run, not --resume")
    if args.init_critic_checkpoint is not None and (
        args.mode != "train" or args.resume or args.init_checkpoint is None or args.algorithm != "shac_q"
    ):
        parser.error("--init-critic-checkpoint requires a new Q-SHAC run with --init-checkpoint")
    if not 0 < args.lr_final_factor <= 1 or args.lr_half_period_samples < 1:
        parser.error("Learning rate final factor must be in (0, 1] and sample half period positive")
    if args.policy_config is not None and (args.mode != "train" or args.resume or args.init_checkpoint is not None):
        parser.error("--policy-config requires a new training run without --init-checkpoint")
    if args.mode == "evaluate":
        args.one_episode = True
    if args.video is not None:
        if args.viewer == "usd":
            parser.error("--video requires the GL viewer")
        args.viewer = "gl"
    if args.closeup and (args.mode == "train" or args.viewer != "gl" or args.num_envs != 1):
        parser.error("--closeup requires GL playback with --num-envs 1")
    for name in (
        "num_envs",
        "updates",
        "horizon",
        "steps",
        "eval_interval",
        "validation_envs",
        "actor_width",
        "critic_iterations",
        "critic_batches",
    ):
        if getattr(args, name) is not None and getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if any(width < 1 for width in args.critic_hidden):
        parser.error("--critic-hidden widths must be positive")
    if args.optimizer == "muon" and args.algorithm in ("shac", "sapo", "nabla_mimic", "nabla_po", "ppo"):
        parser.error("--optimizer muon supports BPTT and Q critics; state-value critics use Adam")
    if args.critic_microbatch_size is not None and args.critic_microbatch_size < 1:
        parser.error("--critic-microbatch-size must be positive")
    for name in ("learning_rate", "critic_learning_rate"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and positive")
    if not math.isfinite(args.trace_lambda) or not 0 <= args.trace_lambda <= 1:
        parser.error("--trace-lambda must be in [0, 1]")
    if not math.isfinite(args.target_tau) or not 0 < args.target_tau <= 1:
        parser.error("--target-tau must be in (0, 1]")
    if not math.isfinite(args.discount) or not 0 < args.discount <= 1:
        parser.error("--discount must be in (0, 1]")
    if not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("--weight-decay must be finite and nonnegative")
    if args.depth_learning_rate is not None and (
        not math.isfinite(args.depth_learning_rate) or args.depth_learning_rate <= 0
    ):
        parser.error("--depth-learning-rate must be finite and positive")
    if args.max_seconds is not None and (not math.isfinite(args.max_seconds) or args.max_seconds <= 0):
        parser.error("--max-seconds must be finite and positive")
    if args.validation_steps is not None and args.validation_steps < 1:
        parser.error("--validation-steps must be positive")
    wp.init()
    import torch

    torch.manual_seed(args.seed)
    # Tiny state actors otherwise spend most of their CPU time scheduling BLAS threads.
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.mode in ("play", "evaluate"):
        actor = PolicyQuadrotor.load(args.checkpoint, device=args.device)
        configuration = actor.environment_configuration
        if args.environment_config is not None:
            # Evaluation on a held-out scene set is an explicit saved override.
            configuration = json.loads(args.environment_config.read_text())
        if args.max_episode_steps is not None:
            configuration["max_episode_steps"] = args.max_episode_steps
        for argument in ("profile", "state_limits", "physics_dt", "integrator", "task_version"):
            value = getattr(args, argument)
            if value is not None:
                if argument in configuration and configuration[argument] != value:
                    parser.error(f"--{argument.replace('_', '-')} conflicts with the saved checkpoint contract")
                configuration[argument] = value
        if args.scene is not None:
            configuration["scene"] = str(args.scene.resolve())
            configuration["scenes"] = None
        if args.drone_config is not None:
            configuration["config"] = asdict(Quadrotor.Config.from_json(args.drone_config))
        if args.navigation_benchmark:
            if configuration["profile"] != "navigation":
                parser.error("--navigation-benchmark requires the navigation profile")
            configuration = {
                **configuration,
                "target": [9, 0, 0],
                "max_episode_steps": 512,
                "navigation_exit_bounds": [[0, -30], [58, 30]],
            }
            args.steps = 512
            args.one_episode = True
            args.num_envs = 5 * len(configuration.get("scenes") or [configuration.get("scene")])
        play(args, actor, resolve_configuration(configuration))
    else:
        source = args.init_checkpoint or (args.checkpoint if args.resume else None)
        actor = PolicyQuadrotor.load(source, device=args.device) if source else None
        configuration = dict(actor.environment_configuration) if actor is not None else {}
        if args.environment_config is not None:
            configuration = json.loads(args.environment_config.read_text())
        for name in ("profile", "state_limits", "physics_dt", "integrator", "max_episode_steps", "task_version"):
            value = getattr(args, name)
            if value is not None:
                configuration[name] = value
        if args.scene is not None:
            configuration["scene"] = str(args.scene.resolve())
            configuration["scenes"] = None
        if args.drone_config is not None:
            configuration["config"] = asdict(Quadrotor.Config.from_json(args.drone_config))
        configuration = resolve_configuration(configuration, training=True)
        profile = configuration["profile"]
        args.updates, args.horizon = _training_budget(
            profile,
            updates=args.updates,
            horizon=args.horizon,
            algorithm=args.algorithm,
            max_episode_steps=configuration.get("max_episode_steps"),
        )
        depth = (
            {"channel": [32, 64, 128], "kernel_size": 2, "stride": 2, "padding": 1, "layer": [256]}
            if profile.startswith("navigation") or profile in ("hover_visual", "hover_ego_visual")
            else None
        )
        policy_settings = {
            "log_std_bounds": tuple(args.log_std_bounds) if args.log_std_bounds is not None else None,
            "separate_std": args.separate_std,
            "depth": depth,
            "distribution": "tanh_normal" if args.algorithm in ("abpt", "sapo") or (depth and args.algorithm not in ("nabla_mimic", "nabla_po")) else "normal",
            "depth_shape": (1, 64, 64) if profile in ("hover_visual", "hover_ego_visual") else (1, 12, 16),
            "features": (args.actor_width,),
            "hidden": (args.actor_width, args.actor_width),
            "activation": "leaky_relu",
        }
        if args.policy_config is not None:
            supplied = json.loads(args.policy_config.read_text())
            if "device" in supplied:
                parser.error("Select the policy device with --device")
            policy_settings.update(supplied)
        actor = actor or PolicyQuadrotor.create(device=args.device, **policy_settings)
        if args.algorithm in ("abpt", "sapo") and actor.configuration["distribution"] != "tanh_normal":
            parser.error("ABPT and SAPO require a tanh_normal policy")
        train(args, actor, configuration)


if __name__ == "__main__":
    main()
