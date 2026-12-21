# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Compare visual SHAC learning under equal local time budgets, serially."""

import argparse
import json
import sys
from pathlib import Path

from .batch_study import run, write_json


def report(output):
    """Plot raw losses and validation against time, updates and sampled controls."""
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    records = []
    figure, axes = plt.subplots(3, 3, figsize=(15, 10), layout="constrained")
    for count in (100, 4096):
        directory = output / f"n{count}"
        path = directory / "train.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        elapsed = 0.0
        rows = []
        for row in data["metrics"]:
            elapsed += row.get("elapsed_seconds", 0)
            rows.append(
                {**row, "training_seconds": elapsed, "sample_millions": row["update"] * count * data["horizon"] / 1e6}
            )
        for row_index, key in enumerate(("loss", "critic_loss", "validation_hover_fraction")):
            samples = [row for row in rows if key in row]
            for column, x in enumerate(("training_seconds", "update", "sample_millions")):
                axes[row_index, column].plot(
                    [row[x] for row in samples],
                    [row[key] for row in samples],
                    marker=".",
                    markersize=4,
                    label=f"{count} envs",
                )
        final = rows[-1]
        record = {
            "num_envs": count,
            "updates": final["update"],
            "samples": final["update"] * count * data["horizon"],
            "training_update_seconds": elapsed,
            "controls_per_update_second": final["update"] * count * data["horizon"] / elapsed,
            "last_metrics": data["metrics"][-1],
        }
        for name, filename in (("process", "train.receipt.json"), ("acceptance", "evaluation/play.json")):
            receipt = directory / filename
            if receipt.exists():
                record[name] = json.loads(receipt.read_text())
        records.append(record)
    for row_index, label in enumerate(("Actor loss (reward + value)", "Critic MSE", "Full-flight hover hold fraction")):
        for column, xlabel in enumerate(
            ("Training update seconds", "Actor optimizer updates", "Agent controls (millions)")
        ):
            axes[row_index, column].set(xlabel=xlabel, ylabel=label)
            axes[row_index, column].grid(alpha=0.25)
            axes[row_index, column].legend()
    for axis in axes[2]:
        axis.set_ylim(-0.03, 1.03)
    figure.suptitle("Visual SHAC: same initialization/configuration, local serial runs, 300-second loop budgets")
    figure.savefig(output / "loss-curves.png", dpi=150)
    plt.close(figure)
    write_json(output / "findings.json", records)
    lines = [
        "# Visual SHAC: 100 versus 4096 environments",
        "",
        "Each run has a 300-second training-loop budget. The current optimizer update completes before stopping, "
        "so a long large-batch update can overrun the budget. Update timings exclude validation, setup and saves; "
        "process receipts include them. Both runs execute serially on the same local GPU.",
        "",
        "| Envs | Updates | Samples | Update seconds | Process wall seconds | Peak total GPU MiB | Independent hold | Final mean error m |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for record in records:
        process = record.get("process", {})
        acceptance = record.get("acceptance", {})
        lines.append(
            f"| {record['num_envs']} | {record['updates']} | {record['samples']:,} | "
            f"{record['training_update_seconds']:.1f} | {process.get('wall_seconds', 0):.1f} | "
            f"{process.get('peak_device_memory_mib', 0)} | {acceptance.get('hover_hold_count', 'pending')}/128 | "
            f"{acceptance.get('final_mean_position_error_m', float('nan')):.3f} |"
        )
    lines += [
        "",
        "Independent acceptance uses 128 fixed-seed flights, 333 controls (9.99 seconds), no automatic "
        "resets, and a final two-second hold with position error below 0.5 m and speed below 0.3 m/s.",
        "",
        "The raw actor loss includes a changing learned bootstrap value, and critic MSE uses changing TD(lambda) targets. "
        "Neither is a standalone task-success metric. Use independent full-flight hold/error alongside the losses. "
        "Equal time, equal optimizer updates and equal samples are different comparisons. This is one seed per size, "
        "not a multi-seed claim of algorithm superiority.",
        "",
        "Both runs use native 64x64 depth, horizon 64, seed 42, the same initial actor checkpoint, "
        "actor LR 1e-3, encoder LR 1e-5, critic LR 2e-3, discount .99, lambda .95, target tau .6, "
        "16 critic passes and four logical critic batches per pass. Detached critic observations are stored "
        "on CPU and critic gradients accumulate in chunks of at most 4096 rows; clipping/Adam still happen "
        "once per logical batch. Image precision/resolution, parallel flight count and gradient horizon are unchanged.",
        "",
    ]
    if len(records) == 2 and all("acceptance" in record for record in records):
        small, large = records
        speedup = large["controls_per_update_second"] / small["controls_per_update_second"]
        lines += [
            f"Measured update throughput is {small['controls_per_update_second']:.0f} versus "
            f"{large['controls_per_update_second']:.0f} agent controls/s ({speedup:.2f}x). "
            f"Independent collision counts are {small['acceptance']['collision_count']}/128 versus "
            f"{large['acceptance']['collision_count']}/128. "
            "The larger batch processes more samples but receives far fewer actor updates within this budget. "
            "This experiment does not isolate update count from batch-size effects; an equal-update study "
            "would be required for that attribution.",
            "",
        ]
    (output / "findings.md").write_text("\n".join(lines))


def main():
    """Run two bounded-memory visual SHAC experiments and independent acceptance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    common = [
        "--algorithm",
        "shac",
        "--environment-config",
        "experiments/quadrotor/configs/hover_visual.json",
        "--device",
        "cuda:0",
        "--seed",
        "42",
        "--horizon",
        "64",
        "--learning-rate",
        ".001",
        "--depth-learning-rate",
        ".00001",
        "--discount",
        ".99",
        "--weight-decay",
        ".00001",
        "--stochastic",
        "--sum-rewards",
        "--checkpoint-actor",
        "--critic-buffer-device",
        "cpu",
        "--critic-microbatch-size",
        "4096",
        "--updates",
        "100000",
        "--max-seconds",
        "300",
        "--validation-envs",
        "16",
        "--validation-steps",
        "333",
        "--eval-interval",
        "16",
    ]
    prefix = [sys.executable, "-m", "experiments.quadrotor"]
    write_json(
        args.output / "study-config.json",
        {
            "sizes": [100, 4096],
            "seconds": 300,
            "initial_checkpoint": str(args.initial_checkpoint.resolve()),
            "common_arguments": common,
        },
    )
    for count in (100, 4096):
        directory = args.output / f"n{count}"
        directory.mkdir(exist_ok=True)
        checkpoint = directory / "policy.pt"
        recovery = (
            ["--resume"]
            if (directory / "training-state.pt").exists()
            else ["--init-checkpoint", str(args.initial_checkpoint.resolve())]
        )
        write_json(args.output / "status.json", {"status": "running", "num_envs": count, "phase": "train"})
        run(
            [
                *prefix,
                "train",
                *common,
                "--num-envs",
                str(count),
                "--checkpoint",
                str(checkpoint),
                "--output",
                str(directory),
                *recovery,
            ],
            directory,
            "train",
        )
        write_json(args.output / "status.json", {"status": "running", "num_envs": count, "phase": "evaluate"})
        run(
            [
                *prefix,
                "evaluate",
                "--checkpoint",
                str(checkpoint),
                "--device",
                "cuda:0",
                "--num-envs",
                "128",
                "--seed",
                "901",
                "--steps",
                "333",
                "--max-episode-steps",
                "400",
                "--output",
                str(directory / "evaluation"),
            ],
            directory,
            "evaluate",
        )
        report(args.output)
    write_json(args.output / "status.json", {"status": "complete", "sizes": [100, 4096]})


if __name__ == "__main__":
    main()
