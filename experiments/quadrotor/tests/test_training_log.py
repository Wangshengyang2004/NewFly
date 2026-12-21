# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Read real TensorBoard events, including replay after a checkpoint rollback."""

import tempfile
import unittest
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from experiments.quadrotor.training_log import TrainingLog


class TestTrainingLog(unittest.TestCase):
    def test_replay_replaces_stale_events(self):
        """Keep one consistent history on both axes after resuming an older checkpoint."""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with TrainingLog(output) as log:
                for update in (1, 2, 3):
                    log.write({"update": update, "samples": update * 128, "loss": 99.0})
            with TrainingLog(output) as log:
                for update in (1, 2):
                    log.write(
                        {
                            "update": update,
                            "samples": update * 128,
                            "loss": 1.0 / update,
                            "validation_clean_goal_fraction": 0.5,
                        }
                    )
            for axis, steps in (("updates", [1, 2]), ("samples", [128, 256])):
                events = EventAccumulator(str(output / "tensorboard" / axis)).Reload()
                loss = events.Scalars("train/loss")
                self.assertEqual([event.step for event in loss], steps)
                self.assertEqual([event.value for event in loss], [1.0, 0.5])
                self.assertEqual(events.Scalars("validation/clean_goal_fraction")[-1].value, 0.5)

    def test_disabled(self):
        """Leave event storage absent when TensorBoard logging is disabled."""
        with tempfile.TemporaryDirectory() as directory:
            with TrainingLog(directory, enabled=False) as log:
                log.write({"update": 1, "loss": 1.0})
            self.assertFalse((Path(directory) / "tensorboard").exists())
