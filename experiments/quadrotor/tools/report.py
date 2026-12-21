# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Summarize completed local batch comparisons without treating pilots as convergence."""

import argparse
import json
import statistics
from pathlib import Path


def summarize(root):
    """Publish observed throughput, episode quality and learning curves."""
    runs, rows = [], []
    for directory in sorted(root.glob("n*-seed*")):
        training = directory / "train.json"
        if not training.exists():
            continue
        data = json.loads(training.read_text())
        count, seed = data["num_envs"], data["seed"]
        updates = [row for row in data["metrics"] if "elapsed_seconds" in row]
        seconds = statistics.median(row["elapsed_seconds"] for row in updates[2:]) if len(updates) > 2 else None
        runs.append({"directory": directory.name, "count": count, "seed": seed, "data": data})
        for evaluation in sorted(
            directory.glob("evaluate-*/play.json"), key=lambda path: int(path.parent.name.split("-")[1])
        ):
            metrics = json.loads(evaluation.read_text())
            update = int(evaluation.parent.name.split("-")[1])
            prefix = [row for row in updates if row["update"] <= update]
            timing = statistics.median(row["elapsed_seconds"] for row in prefix[2:]) if len(prefix) > 2 else seconds
            rows.append(
                {
                    "num_envs": count,
                    "seed": seed,
                    "updates": update,
                    "samples": update * count * data["horizon"],
                    "training_seconds": sum(row["elapsed_seconds"] for row in prefix),
                    "median_update_seconds": timing,
                    "controls_per_second": count * data["horizon"] / timing if timing else None,
                    "episodes": metrics["num_envs"],
                    "clean_goals": metrics["clean_goal_count"],
                    "collisions": metrics["collision_count"],
                    "escapes": metrics["escaped_count"],
                    "timeouts": metrics["timeout_count"],
                    "mean_progress_m": metrics["mean_progress_m"],
                    "mean_speed_mps": metrics["mean_speed_mps"],
                    "rms_jerk_mps3": metrics["rms_jerk_mps3"],
                    "gradient_clip_fraction": sum(row["gradient_norm"] > 0.5 for row in prefix) / max(len(prefix), 1),
                }
            )
    (root / "findings.json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = [
        "# Local navigation batch study",
        "",
        "Observed pilot results, not a converged-policy claim. All batches use the same native scene split, "
        "FP32 actor, Adam learning rate, 64-control horizon, 30 ms control period and 5 ms held-force RK4 substeps. "
        "Actor activations are recomputed for every batch size. Scene layouts are native procedural samples.",
        "",
        "Episode evaluation uses five fixed starts per held-out scene. A clean goal requires reaching the forward "
        "boundary without any collision. Throughput excludes validation, startup and checkpoint I/O; process receipts "
        "retain full wall time and sampled total-device peak memory. Equal updates and equal samples answer different questions.",
        "",
        "| Envs | Seed | Updates | Samples | Controls/s | Train s | Clean goals | Collisions | Escapes | Progress m | RMS jerk m/s³ |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['num_envs']} | {row['seed']} | {row['updates']} | {row['samples']:,} | "
            f"{row['controls_per_second']:.0f} | {row['training_seconds']:.1f} | "
            f"{row['clean_goals']}/{row['episodes']} | {row['collisions']} | {row['escapes']} | "
            f"{row['mean_progress_m']:.2f} | {row['rms_jerk_mps3']:.1f} |"
        )
    lines += [
        "",
        "The trainer is actor-only truncated BPTT, with no critic/bootstrap. Each run records its "
        "reset_each_update setting: true restarts flights at each horizon; false continues unfinished flights. "
        "Larger batches take fewer optimizer updates at the same sample budget. Increased throughput alone "
        "does not imply improved avoidance or sample efficiency. Several seeds are reported separately so "
        "that initialization sensitivity remains visible.",
        "",
    ]
    (root / "findings.md").write_text("\n".join(lines))
    if not runs:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)
    colors = {512: "tab:blue", 1024: "tab:orange", 4096: "tab:green"}
    labeled = set()
    for run in runs:
        elapsed = 0
        xs, samples, times, values = [], [], [], []
        for row in run["data"]["metrics"]:
            elapsed += row.get("elapsed_seconds", 0)
            if "validation_reward" in row:
                xs.append(row["update"])
                samples.append(row["update"] * run["count"] * run["data"]["horizon"] / 1e6)
                times.append(elapsed / 60)
                values.append(row["validation_reward"])
        label = f"{run['count']} envs" if run["count"] not in labeled else None
        for axis, horizontal in zip(axes, (xs, samples, times), strict=True):
            axis.plot(horizontal, values, color=colors.get(run["count"]), alpha=0.65, label=label)
        labeled.add(run["count"])
    for axis, label in zip(axes, ("Optimizer updates", "Agent controls (millions)", "Training minutes"), strict=True):
        axis.set_xlabel(label)
        axis.set_ylabel("Validation reward per active control")
        axis.grid(alpha=0.2)
    axes[0].legend()
    figure.suptitle("Navigation batch study: short-horizon learning, separate from episode success")
    figure.savefig(root / "learning-curves.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    summarize(parser.parse_args().output)
