# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Check mixed Muon/AdamW numerical updates and optimizer recovery."""

import copy
import unittest

from experiments.quadrotor.optimization import create_optimizer, update_learning_rates


class TestOptimization(unittest.TestCase):
    def test_muon_partitions_and_resume(self):
        """Match native optimizers and reproduce the next update after recovery."""
        import torch

        torch.set_num_threads(1)
        torch.manual_seed(42)
        model = torch.nn.Sequential(torch.nn.Conv2d(1, 2, 2), torch.nn.Flatten(), torch.nn.Linear(8, 1))
        expected = copy.deepcopy(model)
        optimizer = create_optimizer(model.parameters(), name="muon", lr=0.0002)
        reference = (
            torch.optim.Muon(
                [p for p in expected.parameters() if p.ndim == 2],
                lr=0.0002,
                weight_decay=0,
                adjust_lr_fn="match_rms_adamw",
            ),
            torch.optim.AdamW([p for p in expected.parameters() if p.ndim != 2], lr=0.0002, weight_decay=0),
        )
        inputs = torch.randn(3, 1, 3, 3)
        before = [p.detach().clone() for p in model.parameters()]
        model(inputs).square().mean().backward()
        expected(inputs).square().mean().backward()
        optimizer.step()
        for native in reference:
            native.step()
        for actual, native, initial in zip(model.parameters(), expected.parameters(), before, strict=True):
            torch.testing.assert_close(actual, native, rtol=0, atol=0)
            self.assertFalse(torch.equal(actual, initial))
        restored = copy.deepcopy(model)
        recovered = create_optimizer(restored.parameters(), name="muon", lr=0.0002)
        recovered.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        for network, opt in ((model, optimizer), (restored, recovered)):
            update_learning_rates(opt, [0.0002] * len(opt.param_groups), 0.5)
            opt.zero_grad()
            network(inputs).square().mean().backward()
            opt.step()
        for actual, saved in zip(model.parameters(), restored.parameters(), strict=True):
            torch.testing.assert_close(actual, saved, rtol=0, atol=0)
        self.assertTrue(all(group["lr"] == 0.0001 for group in recovered.param_groups))
