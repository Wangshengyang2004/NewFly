# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared single and batched policy playback and episode evaluation."""

import json

import numpy as np

from .environment import EnvironmentQuadrotor
from .manifest import write_manifest
from .recording import Recorder
from .scene import SceneSensors


def play(args, actor, configuration):
    """Replay a deterministic checkpoint and save states, rewards and termination."""
    import torch

    if args.one_episode:
        configuration = {**configuration, "auto_reset": False}
    environment = EnvironmentQuadrotor(
        args.num_envs,
        device=args.device,
        seed=args.seed,
        requires_grad=False,
        visuals=args.viewer != "none",
        visual_asset=str(args.visual_asset) if args.visual_asset else None,
        **configuration,
    )
    benchmark_camera = None
    if args.navigation_benchmark:
        # Protocol adapted from VisFly's cited real-world evaluation; all sensing is native.
        scene_count = len(environment.sensing.scenes)
        initial = torch.zeros((args.num_envs, 13))
        initial[:, 3] = 1
        initial[:, :3] = torch.tensor(
            [[2.2, -25 + 12.5 * (index // scene_count), 1.8] for index in range(args.num_envs)]
        )
        generator = torch.Generator().manual_seed(args.seed)
        initial[:, 1] += 4 * torch.rand(args.num_envs, generator=generator) - 2
        environment.reset(state=initial.to(environment.device))
        if args.benchmark_camera == "pooled":
            benchmark_camera = SceneSensors(
                environment.sensing.scenes, args.num_envs, device=environment.model.device, high_resolution=True
            )
    if args.baseline_starts:
        initial = torch.zeros((args.num_envs, 13), device=environment.device)
        starts = [[2, 0, 2], [2, -10, 2], [2, -20, 2], [2, 10, 2], [2, 20, 2]]
        scene_count = len(configuration.get("scenes") or [configuration.get("scene")])
        initial[:, :3] = torch.tensor(
            [starts[(index // scene_count) % 5] for index in range(args.num_envs)], device=environment.device
        )
        initial[:, 3] = 1
        environment.reset(state=initial)
    states, actions, rewards, terminated, truncated = [environment.state.cpu().numpy().copy()], [], [], [], []
    terminal_states, successes, collisions, active = [], [], [], []
    events = {name: [] for name in ("goal_reached", "clean_goal", "escaped", "invalid")}
    observation = environment.get_observation()
    returns = []
    finished = torch.zeros(args.num_envs, dtype=torch.bool, device=environment.device)
    write_manifest(
        args.output / "manifest.json", environment.configuration, checkpoint=args.checkpoint, device=environment.device
    )
    recorder = Recorder(args, environment)
    try:
        with torch.no_grad():
            for step in range(args.steps):
                if not recorder.is_running():
                    break
                if benchmark_camera is not None:
                    raw = benchmark_camera.depth_image(environment.state)
                    raw = torch.where(raw == 0, 20.0, raw)
                    pooled = torch.nn.functional.max_pool2d(raw, 10, 10)
                    observation = {
                        **observation,
                        "depth": torch.nn.functional.max_pool2d(1 / (1 + pooled.clamp(0.1, 24) / 3), 4, 4),
                    }
                action = actor(observation)
                observation, reward, terminal, timeout, info = environment.step(
                    action, active=~finished if args.one_episode else None
                )
                collision = info["collision"]
                if args.one_episode:
                    finished = finished | info["terminal_mask"]
                actions.append(action.cpu().numpy())
                rewards.append(reward.cpu().numpy())
                terminated.append(terminal.cpu().numpy())
                truncated.append(timeout.cpu().numpy())
                terminal_states.append(info["terminal_state"].cpu().numpy().copy())
                successes.append((info["boundary_exit"] & info["terminal_mask"]).cpu().numpy())
                collisions.append(collision.cpu().numpy())
                active.append(info["active"].cpu().numpy())
                for name, records in events.items():
                    records.append((info[name] & info["terminal_mask"]).cpu().numpy())
                states.append(environment.state.cpu().numpy().copy())
                returns.extend(info["episode_return"][info["terminal_mask"]].cpu().tolist())
                recorder.record(environment, observation, states, step)
                if args.one_episode and bool(finished.all()):
                    break
    finally:
        recorder.close()
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output / "play.npz",
        states=np.asarray(states),
        actions=np.asarray(actions),
        rewards=np.asarray(rewards),
        terminated=np.asarray(terminated),
        truncated=np.asarray(truncated),
        terminal_states=np.asarray(terminal_states),
        collision=np.asarray(collisions),
        success=np.asarray(successes),
        active=np.asarray(active),
        **{name: np.asarray(values) for name, values in events.items()},
    )
    states_array, active_array = np.asarray(states), np.asarray(active)
    velocity = states_array[1:, :, 7:10]
    jerk = np.diff(states_array[:, :, 7:10], n=2, axis=0) / environment.solver.control_dt**2
    jerk_active = active_array[1:] & active_array[:-1]
    metrics = {
        "checkpoint": str(args.checkpoint.resolve()),
        "configuration": environment.configuration,
        "seed": args.seed,
        "steps": len(actions),
        "num_envs": args.num_envs,
        "mean_reward": float(np.mean(rewards)),
        "mean_active_reward": float(np.asarray(rewards).sum() / max(int(active_array.sum()), 1)),
        "mean_progress_m": float((states_array[-1, :, 0] - states_array[0, :, 0]).mean()),
        "mean_speed_mps": float(np.linalg.norm(velocity[active_array], axis=-1).mean()) if active_array.any() else 0.0,
        "rms_jerk_mps3": float(np.sqrt(np.sum(jerk[jerk_active] ** 2, axis=-1).mean())) if jerk_active.any() else 0.0,
        "completed_episodes": len(returns),
        "mean_episode_return": float(np.mean(returns)) if returns else None,
        "termination_count": int(np.sum(terminated)),
        "timeout_count": int(np.sum(truncated)),
        "boundary_exit_count": int(np.sum(successes)),
        **{name + "_count": int(np.sum(values)) for name, values in events.items()},
        "collision_count": int(np.any(collisions, axis=0).sum()),
        "finite_states": bool(np.isfinite(states).all()),
        "video": str(args.video) if args.video else None,
    }
    if args.navigation_benchmark:
        reached_goal = np.any(events["clean_goal"], axis=0)
        ever_collided = np.any(collisions, axis=0)
        timed_out = np.any(truncated, axis=0)
        metrics["navigation_benchmark"] = {
            "agents_per_scene": 5,
            "camera_mode": args.benchmark_camera,
            "raw_depth_resolution": [480, 640]
            if benchmark_camera is not None
            else [environment.sensing.height, environment.sensing.width],
            "collision_free_finish_count": int((finished.cpu().numpy() & ~ever_collided).sum()),
            "clean_goal_count": int(reached_goal.sum()),
            "timeout_without_goal_count": int((timed_out & ~reached_goal).sum()),
            "unfinished_count": int((~finished).sum()),
        }
    if environment.profile.value.startswith("hover"):
        errors = np.linalg.norm(states_array[1:, :, :3] - environment.target.cpu().numpy(), axis=-1)
        speeds = np.linalg.norm(velocity, axis=-1)
        window = min(len(actions), round(2.0 / environment.solver.control_dt))
        held = (errors[-window:] < 0.5).all(axis=0) & (speeds[-window:] < 0.3).all(axis=0)
        held &= ~np.any(terminated, axis=0) & ~np.any(collisions, axis=0)
        metrics.update(
            hover_hold_count=int(held.sum()),
            hover_hold_fraction=float(held.mean()),
            hover_hold_seconds=window * environment.solver.control_dt,
            final_mean_position_error_m=float(errors[-1].mean()),
            final_mean_speed_mps=float(speeds[-1].mean()),
        )
    (args.output / "play.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)
    return metrics
