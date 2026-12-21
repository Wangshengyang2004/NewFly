# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Run recoverable native navigation algorithm comparisons, serially per GPU.

Run from a frozen experiment checkout. Supply the same training, validation,
policy and benchmark JSON files to each host. A waiting study does not acquire
GPU memory until its predecessor's completion receipt appears.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .batch_study import write_json

VARIANTS = {
    "shac_q": ("shac_q", []),
    "q_attached": ("shac_q_grad", []),
    "abpt": ("abpt", ["--stochastic"]),
    "abpt_no_replay": ("abpt", ["--stochastic", "--abpt-state-capacity", "0"]),
    "abpt_n_step": ("abpt", ["--stochastic", "--abpt-state-capacity", "0", "--abpt-zero-weight", "0"]),
    "sapo": ("sapo", ["--stochastic"]),
    "bptt": ("bptt", []),
}


def run(command, output, phase, runtime, *, reference_actor=None):
    """Save phase receipts, complete initializations and actionable failure status."""
    import torch

    receipt = output / f"{phase}.receipt.json"
    if receipt.exists() and json.loads(receipt.read_text())["returncode"] == 0:
        return
    initial = output / phase / "training-state.initial.pt"
    if phase in VARIANTS and not initial.exists() and (initial.parent / "training-state.pt").exists():
        raise RuntimeError("Cannot recover training without its original initialization evidence")
    started = time.time()
    with (output / f"{phase}.log").open("a") as log:
        process = subprocess.Popen(command, cwd=runtime, stdout=log, stderr=subprocess.STDOUT)
        write_json(
            output / "status.json",
            {
                "status": "running",
                "phase": phase,
                "pid": process.pid,
                "launcher_pid": os.getpid(),
                "started": started,
                "command": command,
            },
        )
        try:
            while process.poll() is None:
                state = initial.parent / "training-state.pt"
                if phase in VARIANTS and not initial.exists() and state.exists():
                    saved = torch.load(state, map_location="cpu", weights_only=True)
                    if saved["update"] != 0:
                        raise RuntimeError("Missed initial checkpoint")
                    digest = hashlib.sha256()
                    for name, value in sorted(saved["actor"].items()):
                        if reference_actor is not None:
                            torch.testing.assert_close(value, reference_actor[name], rtol=0, atol=0)
                        digest.update(name.encode())
                        digest.update(value.contiguous().numpy().tobytes())
                    shutil.copyfile(state, initial)
                    write_json(
                        initial.parent / "initialization.json",
                        {
                            "actor_sha256": digest.hexdigest(),
                            "update": 0,
                            "reference_actor_equal": reference_actor is not None,
                            "optimizer_empty": not saved["optimizer"]["state"],
                        },
                    )
                time.sleep(0.25 if phase in VARIANTS and not initial.exists() else 5)
        except BaseException:
            process.terminate()
            process.wait()
            raise
    write_json(receipt, {"returncode": process.returncode, "command": command, "wall_seconds": time.time() - started})
    if process.returncode:
        raise RuntimeError(f"{phase} failed; see {output / (phase + '.log')}")


def report(output, variants):
    """Publish curves and independent flight counts without ranking raw algorithm losses."""
    summary = {}
    for variant in variants:
        path = output / variant / "train.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            continue
        values = [row for row in rows if "validation_clean_goal_fraction" in row]
        evaluations = []
        for evaluation in sorted((output / variant).glob("evaluation400-*/play.json")):
            data = json.loads(evaluation.read_text())
            if data["completed_episodes"] != 400 or not data["finite_states"]:
                raise RuntimeError(f"Incomplete benchmark: {evaluation}")
            evaluations.append(
                {
                    "name": evaluation.parent.name,
                    **{
                        key: data[key]
                        for key in (
                            "clean_goal_count",
                            "collision_count",
                            "escaped_count",
                            "timeout_count",
                            "mean_speed_mps",
                            "rms_jerk_mps3",
                        )
                    },
                }
            )
        summary[variant] = {
            "update": rows[-1]["update"],
            "samples": rows[-1]["samples"],
            "wall_seconds": rows[-1]["wall_seconds"],
            "validation_curve": [
                {key: row[key] for key in ("update", "samples", "validation_clean_goal_fraction")} for row in values
            ],
            "evaluations": evaluations,
        }
    write_json(output / "comparison.json", summary)


def main():
    """Train each branch from scratch with a fixed native flight contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", choices=tuple(VARIANTS), nargs="+", required=True)
    for name in ("training-config", "validation-config", "benchmark-config", "policy-config"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--reference-initialization", type=Path)
    parser.add_argument("--wait-for", type=Path, help="Predecessor study status.json; require status complete")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    runtime = Path(__file__).resolve().parents[3]
    plan = {key: str(value.resolve()) if isinstance(value, Path) else value for key, value in vars(args).items()}
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != plan:
        raise ValueError("Study arguments differ from the saved plan")
    write_json(plan_path, plan)
    try:
        if args.wait_for is not None:
            write_json(
                output / "status.json",
                {"status": "waiting", "predecessor": str(args.wait_for), "launcher_pid": os.getpid()},
            )
            while True:
                previous = json.loads(args.wait_for.read_text()) if args.wait_for.exists() else {}
                if previous.get("status") == "complete":
                    break
                if previous.get("status") == "failed":
                    raise RuntimeError("Predecessor failed; keep the new GPU study stopped")
                time.sleep(10)
        import torch

        reference_actor = None
        if args.reference_initialization:
            reference_actor = torch.load(args.reference_initialization, map_location="cpu", weights_only=True)["actor"]
        prefix = [sys.executable, "-u", "-m", "experiments.quadrotor"]
        for variant in args.variants:
            folder = output / variant
            folder.mkdir(exist_ok=True)
            algorithm, extra = VARIANTS[variant]
            command = [
                *prefix,
                "train",
                "--algorithm",
                algorithm,
                *extra,
                "--sum-rewards",
                "--num-envs",
                "64",
                "--horizon",
                "384",
                "--updates",
                str(args.updates),
                "--seed",
                str(args.seed),
                "--device",
                "cuda:0",
                "--learning-rate",
                "0.0002",
                "--critic-learning-rate",
                "0.0002",
                "--lr-schedule",
                "constant",
                "--discount",
                "0.998",
                "--critic-hidden",
                "512",
                "512",
                "--critic-iterations",
                "10",
                "--critic-batches",
                "1",
                "--critic-microbatch-size",
                "4096",
                "--target-tau",
                "0.005",
                "--trace-lambda",
                "0.95",
                "--checkpoint-actor",
                "--validation-envs",
                "36",
                "--validation-steps",
                "768",
                "--eval-interval",
                "16",
                "--environment-config",
                str(args.training_config.resolve()),
                "--validation-config",
                str(args.validation_config.resolve()),
                "--checkpoint",
                str(folder / "policy.pt"),
                "--output",
                str(folder),
            ]
            if (folder / "training-state.pt").exists():
                command.append("--resume")
            else:
                command.extend(["--policy-config", str(args.policy_config.resolve())])
            run(command, output, variant, runtime, reference_actor=reference_actor)
            report(output, args.variants)
            for selection in ("latest", "best"):
                policy = folder / ("policy.pt" if selection == "latest" else "policy.best.pt")
                for seed in args.eval_seeds:
                    destination = folder / f"evaluation400-{selection}-seed{seed}"
                    run(
                        [
                            *prefix,
                            "evaluate",
                            "--checkpoint",
                            str(policy),
                            "--environment-config",
                            str(args.benchmark_config.resolve()),
                            "--navigation-benchmark",
                            "--benchmark-camera",
                            "training",
                            "--seed",
                            str(seed),
                            "--device",
                            "cuda:0",
                            "--output",
                            str(destination),
                        ],
                        output,
                        f"{variant}-{selection}-{seed}",
                        runtime,
                    )
                    report(output, args.variants)
        write_json(output / "status.json", {"status": "complete", "finished": time.time()})
    except BaseException as error:
        write_json(output / "status.json", {"status": "failed", "error": str(error), "finished": time.time()})
        raise


if __name__ == "__main__":
    main()
