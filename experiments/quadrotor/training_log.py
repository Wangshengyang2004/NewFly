# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Write training scalars and replay existing JSONL runs into TensorBoard."""

import argparse
import json
import time
from contextlib import ExitStack
from numbers import Real
from pathlib import Path


class TrainingLog:
    """Expose identical metrics against actor updates and environment samples."""

    def __init__(self, output, *, enabled=True):
        self.writers = []
        if enabled:
            from torch.utils.tensorboard import SummaryWriter

            for axis in ("updates", "samples"):
                self.writers.append(
                    SummaryWriter(
                        str(Path(output) / "tensorboard" / axis),
                        purge_step=0,
                        flush_secs=10,
                    )
                )

    def write(self, row):
        """Log scalar metrics without changing training tensors or random state."""
        for axis, writer in zip(("update", "samples"), self.writers, strict=False):
            if axis not in row:
                continue
            for name, value in row.items():
                if not isinstance(value, Real) or name in ("update", "samples"):
                    continue
                group = "validation" if name.startswith("validation_") else "train"
                tag = name.removeprefix("validation_")
                writer.add_scalar(f"{group}/{tag}", value, row[axis])
            writer.add_scalar("progress/updates", row["update"], row[axis])
            if "samples" in row:
                writer.add_scalar("progress/samples", row["samples"], row[axis])

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for writer in self.writers:
            writer.close()


def main():
    """Import past runs or follow JSONL logs from already-running trainers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outputs", type=Path, nargs="+")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        logs = [stack.enter_context(TrainingLog(output)) for output in args.outputs]
        previous = [-1] * len(logs)
        while True:
            for index, (output, log) in enumerate(zip(args.outputs, logs, strict=True)):
                path = output / "train.jsonl"
                if not path.exists():
                    continue
                for line in path.read_text().splitlines(keepends=True):
                    if not line.endswith("\n"):
                        continue  # A live writer may be midway through its final line.
                    row = json.loads(line)
                    if row["update"] > previous[index]:
                        log.write(row)
                        previous[index] = row["update"]
                for writer in log.writers:
                    writer.flush()
            if not args.follow:
                break
            time.sleep(5)


if __name__ == "__main__":
    main()
