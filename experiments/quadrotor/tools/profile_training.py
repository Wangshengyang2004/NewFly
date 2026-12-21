# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Measure complete training updates and synchronized component timings on one GPU."""

import argparse
import gc
import json
import statistics
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import warp as wp

from newton.quadrotor import Quadrotor

from ..environment import EnvironmentQuadrotor
from ..policy import PolicyQuadrotor


class Timings:
    """Collect diagnostic timings with explicit synchronization and NVTX labels."""

    def __init__(self, torch):
        self.torch = torch
        self.phase = "setup"
        self.seconds = defaultdict(float)
        self.calls = defaultdict(int)
        self.enabled = False

    @contextmanager
    def scope(self, name):
        if not self.enabled:
            yield
            return
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.cuda.nvtx.range("quadrotor/" + name):
            try:
                yield
            finally:
                # Activation recomputation can deliberately stop with an exception.
                self.torch.cuda.synchronize()
                self.seconds[name] += time.perf_counter() - started
                self.calls[name] += 1

    def wrap(self, function, name):
        def measured(*args, **kwargs):
            with self.scope(self.phase + "/" + name):
                return function(*args, **kwargs)

        return measured


def measure(args, count, configuration):
    """Run the same native actor, physics, reward and backward path as training."""
    import torch
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(42)
    actor = PolicyQuadrotor.load(args.checkpoint, device="cuda:0").train()
    initial = {name: value.detach().clone() for name, value in actor.state_dict().items()}
    environment = EnvironmentQuadrotor(count, device="cuda:0", seed=42, **configuration)
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.0001)
    timings = Timings(torch)
    rendered_views = defaultdict(int)

    def update(*, capture=False):
        actor.load_state_dict(initial)
        optimizer.state.clear()
        environment.detach()
        torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.cuda.nvtx.range(f"quadrotor/update/{count}"):
            timings.phase = "reset"
            with timings.scope("reset"):
                observation = environment.reset(seed=42)
            rewards = []
            timings.phase = "rollout"
            for _ in range(args.horizon):
                with timings.scope("policy"):
                    action = checkpoint(actor, observation, use_reentrant=False)
                with timings.scope("environment"):
                    observation, reward, _, _, _ = environment.step(action)
                rewards.append(reward)
            loss = -torch.stack(rewards).mean()
            optimizer.zero_grad(set_to_none=True)
            timings.phase = "backward"
            with timings.scope("backward"):
                loss.backward()
            with timings.scope("optimizer"):
                norm = torch.nn.utils.clip_grad_norm_(actor.parameters(), 0.5, error_if_nonfinite=True)
                optimizer.step()
            environment.detach()
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        if capture:
            torch.save(
                {
                    "state": environment.state.detach().cpu(),
                    "rewards": torch.stack(rewards).detach().cpu(),
                    "actor": {name: value.detach().cpu() for name, value in actor.state_dict().items()},
                    "clipped_gradients": {
                        name: value.grad.detach().cpu()
                        for name, value in actor.named_parameters()
                        if value.grad is not None
                    },
                    "generator": environment.generator.get_state(),
                },
                args.output / f"n{count}-state.pt",
            )
        return elapsed, float(loss.detach()), float(norm)

    for _ in range(args.warmup):
        update()
    if args.cuda_profile:
        torch.cuda.cudart().cudaProfilerStart()
    try:
        baseline = [update(capture=args.save_state and index == args.repeats - 1) for index in range(args.repeats)]
    finally:
        if args.cuda_profile:
            torch.cuda.cudart().cudaProfilerStop()
    detailed = None
    if args.components:
        sensor = environment.navigation.sensing.sensor
        render = sensor.update

        def count_views(state, poses, rays, **kwargs):
            rendered_views[timings.phase] += poses.shape[0]
            return render(state, poses, rays, **kwargs)

        with ExitStack() as patches:
            patches.enter_context(patch.object(sensor, "update", side_effect=count_views))
            for target, name, label in (
                (actor, "forward", "actor"),
                (environment, "_validate_commands", "validation"),
                (environment, "_compute_observation", "observation"),
                (environment.navigation.sensing, "depth_image", "camera"),
                (environment.navigation, "reward", "reward"),
                (Quadrotor, "step_torch", "physics"),
            ):
                patches.enter_context(patch.object(target, name, timings.wrap(getattr(target, name), label)))
            timings.enabled = True
            detailed = update()
    median = statistics.median(row[0] for row in baseline)
    result = {
        "num_envs": count,
        "horizon": args.horizon,
        "scenes": len(configuration.get("scenes") or [configuration.get("scene")]),
        "camera": {
            "width": environment.navigation.sensing.width,
            "height": environment.navigation.sensing.height,
            "render_order": environment.navigation.sensing.sensor.default_render_config.render_order.name,
        },
        "baseline_seconds": [row[0] for row in baseline],
        "median_update_seconds": median,
        "agent_controls_per_second": count * args.horizon / median,
        "loss": baseline[-1][1],
        "gradient_norm": baseline[-1][2],
        "synchronized_update_seconds": detailed[0] if detailed else None,
        "component_seconds": dict(timings.seconds),
        "component_calls": dict(timings.calls),
        "component_rendered_views": dict(rendered_views),
        "component_note": "Nested timings overlap. Component timing adds synchronization; baseline does not.",
        "peak_torch_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    del environment, actor, optimizer, initial
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    return result


def main():
    """Write reproducible scaling measurements and optional component timings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--environment-config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[1024, 4096])
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--components", action="store_true")
    parser.add_argument(
        "--save-state", action="store_true", help="Save final states, rewards, weights and clipped gradients"
    )
    parser.add_argument("--cuda-profile", action="store_true", help="Mark measured updates for Nsight Systems capture")
    parser.add_argument(
        "--min-throughput-gain", type=float, help="Optional diagnostic scaling budget, not a CI contract"
    )
    args = parser.parse_args()
    if min(*args.sizes, args.horizon, args.warmup, args.repeats) < 1:
        parser.error("sizes, horizon, warmup and repeats must be positive")
    wp.init()
    import torch

    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    configuration = json.loads(args.environment_config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for count in args.sizes:
        row = measure(args, count, configuration)
        rows.append(row)
        (args.output / "timings.json").write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    if len(rows) > 1:
        gain = rows[-1]["agent_controls_per_second"] / rows[0]["agent_controls_per_second"]
        print(f"Throughput gain: {gain:.3f}x for {rows[-1]['num_envs'] / rows[0]['num_envs']:.1f}x environments")
        if args.min_throughput_gain is not None and gain < args.min_throughput_gain:
            raise SystemExit(f"Scaling diagnostic: {gain:.3f}x < {args.min_throughput_gain:.3f}x")


if __name__ == "__main__":
    main()
