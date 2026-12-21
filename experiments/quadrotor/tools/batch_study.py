# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run recoverable, serial local comparisons of navigation training batch sizes."""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .scene import generate


def write_json(path, value):
    """Atomically publish study progress."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare(output, *, scene_count=100):
    """Generate balanced native training and held-out scene sets once."""
    if scene_count < 4 or scene_count % 2:
        raise ValueError("scene_count must be even and at least four")
    root = Path(__file__).resolve().parents[3]
    scenes = output / "scenes"
    scenes.mkdir(parents=True, exist_ok=True)
    paths = []
    for index in range(scene_count):
        path = scenes / f"scene_{index:03d}.usda"
        kind = "mixed" if index < scene_count // 2 else "forest"
        if not path.exists():
            generate(path, seed=42 + index, density=(214 if kind == "mixed" else 81) / 2704, kind=kind)
        paths.append(str(path.resolve()))
    # A power-of-two training set gives 512/1024/4096 rows identical scene weights.
    training_count = 2 ** math.floor(math.log2(scene_count * 0.8))
    training_indices = set(range(training_count // 2)) | set(
        range(scene_count // 2, scene_count // 2 + training_count // 2)
    )
    training = [path for index, path in enumerate(paths) if index in training_indices]
    held_out = [path for index, path in enumerate(paths) if index not in training_indices]
    configuration = json.loads((root / "experiments/quadrotor/configs/mixed_navigation.json").read_text())
    configuration.update(scene=None, scenes=training)
    evaluation = {
        **configuration,
        "scenes": held_out,
        "reset_states": None,
        "target_speed": None,
        "target": [12, 0, 0],
        "auto_reset": False,
        "max_episode_steps": 768,
        "collision_reset": True,
        "position_mean": [2, 0, 2],
        "position_half": [0, 25, 0.2],
    }
    for name, value in (("training-config.json", configuration), ("evaluation-config.json", evaluation)):
        target = output / name
        if target.exists() and json.loads(target.read_text()) != value:
            raise ValueError(f"Existing study configuration differs: {target}")
        write_json(target, value)
    return len(held_out) * 5


def run(command, directory, name):
    """Run one local process, retaining logs, peak GPU memory and exit status."""
    receipt = directory / f"{name}.receipt.json"
    if receipt.exists() and json.loads(receipt.read_text())["returncode"] == 0:
        return
    directory.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    peak = 0
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    env["PYTHONUNBUFFERED"] = "1"
    active = {"command": command, "started": time.time(), "running": True}
    with (directory / f"{name}.log").open("a") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        active["pid"] = process.pid
        write_json(directory / "active.json", active)
        while process.poll() is None:
            usage = subprocess.run(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"],
                capture_output=True,
                text=True,
                check=False,
            )
            if usage.returncode == 0:
                used = int(usage.stdout.strip())
                peak = max(peak, used)
                write_json(
                    directory / "gpu.json",
                    {"pid": process.pid, "used_mib": used, "peak_mib": peak, "sampled_at": time.time()},
                )
            time.sleep(1)
    write_json(
        directory / "active.json",
        {**active, "running": False, "finished": time.time(), "returncode": process.returncode},
    )
    write_json(
        receipt,
        {
            "command": command,
            "returncode": process.returncode,
            "wall_seconds": time.monotonic() - started,
            "peak_device_memory_mib": peak,
        },
    )
    if process.returncode:
        raise RuntimeError(f"Local experiment failed; see {directory / (name + '.log')}")


def main():
    """Compare equal sample budgets and equal update counts, then continue the large run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", nargs="+", type=int, default=[4096, 1024, 512])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--comparison-updates", type=int, default=32)
    parser.add_argument("--continue-updates", type=int, default=1000)
    parser.add_argument("--continuation-interval", type=int, default=128)
    parser.add_argument("--record-video", action="store_true", help="Record final single- and five-agent playback")
    parser.add_argument("--actor-width", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    if min(*args.sizes, args.comparison_updates, args.actor_width, args.continuation_interval) < 1:
        parser.error("sizes, comparison updates, actor width and continuation interval must be positive")
    if args.continue_updates < 0:
        parser.error("continue updates must be nonnegative")
    budget = args.comparison_updates * 1024 * 64
    if any(budget % (count * 64) for count in args.sizes):
        parser.error("sample budget must be divisible by every batch size times the horizon")
    settings_path = args.output / "study-config.json"
    settings = {name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}
    if settings_path.exists():
        previous = json.loads(settings_path.read_text())
        for name in ("sizes", "seeds", "comparison_updates", "actor_width", "learning_rate"):
            if previous[name] != settings[name]:
                parser.error(f"Existing study differs in {name}; select a new output directory")
    held_out_count = prepare(args.output)
    training_scene_count = len(json.loads((args.output / "training-config.json").read_text())["scenes"])
    if any(count % training_scene_count for count in args.sizes):
        parser.error(f"Each batch size must be divisible by {training_scene_count} to keep scene weights identical")
    prefix = [sys.executable, "-m", "experiments.quadrotor"]
    write_json(settings_path, settings)

    def training(count, seed, updates, directory):
        command = [
            *prefix,
            "train",
            "--environment-config",
            str(args.output / "training-config.json"),
            "--validation-config",
            str(args.output / "evaluation-config.json"),
            "--validation-envs",
            str(held_out_count),
            "--checkpoint",
            str(directory / "policy.pt"),
            "--output",
            str(directory),
            "--device",
            "cuda:0",
            "--num-envs",
            str(count),
            "--seed",
            str(seed),
            "--horizon",
            "64",
            "--updates",
            str(updates),
            "--learning-rate",
            str(args.learning_rate),
            "--actor-width",
            str(args.actor_width),
            "--checkpoint-actor",
            "--eval-interval",
            "8",
        ]
        if (directory / "training-state.pt").exists():
            command.append("--resume")
        return command

    def evaluate(directory, updates):
        snapshot = directory / f"policy-{updates}.pt"
        if not snapshot.exists():
            shutil.copyfile(directory / "policy.pt", snapshot)
        run(
            [
                *prefix,
                "evaluate",
                "--checkpoint",
                str(snapshot),
                "--environment-config",
                str(args.output / "evaluation-config.json"),
                "--output",
                str(directory / f"evaluate-{updates}"),
                "--device",
                "cuda:0",
                "--num-envs",
                str(held_out_count),
                "--steps",
                "768",
                "--baseline-starts",
                "--seed",
                "173",
            ],
            directory,
            f"evaluate-{updates}",
        )
        from .report import summarize  # noqa: PLC0415

        summarize(args.output)

    for index, seed in enumerate(args.seeds):
        offset = index % len(args.sizes)
        for count in args.sizes[offset:] + args.sizes[:offset]:
            directory = args.output / f"n{count}-seed{seed}"
            sample_updates = budget // (count * 64)
            for updates in sorted({sample_updates, args.comparison_updates}):
                write_json(
                    args.output / "status.json",
                    {"stage": "comparison", "seed": seed, "num_envs": count, "updates": updates},
                )
                run(training(count, seed, updates, directory), directory, f"train-{updates}")
                evaluate(directory, updates)
    write_json(args.output / "status.json", {"stage": "comparisons_complete", "sample_budget": budget})
    if args.continue_updates:
        count, seed = max(args.sizes), args.seeds[0]
        directory = args.output / f"n{count}-seed{seed}"
        targets = list(range(args.continuation_interval, args.continue_updates, args.continuation_interval))
        for updates in [*targets, args.continue_updates]:
            if updates <= max(args.comparison_updates, budget // (count * 64)):
                continue
            write_json(
                args.output / "status.json",
                {"stage": "long_training", "seed": seed, "num_envs": count, "updates": updates},
            )
            run(training(count, seed, updates, directory), directory, f"train-{updates}")
            evaluate(directory, updates)
    if args.record_video:
        directory = args.output / f"n{max(args.sizes)}-seed{args.seeds[0]}"
        configuration = json.loads((args.output / "evaluation-config.json").read_text())
        for count in (1, 5):
            output = directory / f"video-{count}"
            write_json(args.output / "status.json", {"stage": "video", "num_envs": count})
            run(
                [
                    *prefix,
                    "evaluate",
                    "--checkpoint",
                    str(directory / "policy.best.pt"),
                    "--environment-config",
                    str(args.output / "evaluation-config.json"),
                    "--scene",
                    configuration["scenes"][0],
                    "--output",
                    str(output),
                    "--device",
                    "cuda:0",
                    "--num-envs",
                    str(count),
                    "--steps",
                    "768",
                    "--baseline-starts",
                    "--headless",
                    "--video",
                    str(output / "play.mp4"),
                ],
                directory,
                f"video-{count}",
            )
    write_json(args.output / "status.json", {"stage": "complete", "sample_budget": budget})


if __name__ == "__main__":
    main()
