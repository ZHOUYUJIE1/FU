import os
import sys
import unittest

import torch
from torch.utils.data import DataLoader, TensorDataset

SYSTEM_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SYSTEM_ROOT not in sys.path:
    sys.path.insert(0, SYSTEM_ROOT)

from flcore.eval_attack import backdoor_attack


class AlwaysTargetModel(torch.nn.Module):
    def forward(self, x):
        logits = torch.zeros((x.shape[0], 10), dtype=torch.float32, device=x.device)
        logits[:, 0] = 1.0
        return logits


class DummyClient:
    def __init__(self, labels, batch_size):
        self.id = 5
        self.batch_size = batch_size
        images = torch.zeros((len(labels), 3, 8, 8), dtype=torch.float32)
        targets = torch.tensor(labels, dtype=torch.long)
        self._loader = DataLoader(
            TensorDataset(images, targets),
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
        )

    def load_test_data(self):
        return self._loader


class BackdoorASREvaluationTests(unittest.TestCase):
    def setUp(self):
        self.model = AlwaysTargetModel()
        self.device = torch.device("cpu")

    def evaluate(self, labels, batch_size, **kwargs):
        client = DummyClient(labels, batch_size)
        return backdoor_attack(
            self.model,
            client,
            self.device,
            auto_trigger=True,
            trigger_target_label=0,
            trigger_patch_size=3,
            trigger_patch_value=1.0,
            label_mode="fixed_target",
            exclude_target_label=True,
            max_batches=0,
            return_details=True,
            **kwargs,
        )

    def test_full_split_excludes_original_target_class(self):
        result = self.evaluate([0, 1, 2, 0, 3], batch_size=2)
        self.assertEqual(result["num_attack_samples"], 3)
        self.assertEqual(result["num_attack_successes"], 3)
        self.assertEqual(result["num_clean_samples"], 5)
        self.assertTrue(result["asr_valid"])
        self.assertAlmostEqual(result["asr"], 1.0)
        self.assertEqual(
            {key: value["num_samples"] for key, value in result["classwise_asr"].items()},
            {"1": 1, "2": 1, "3": 1},
        )

    def test_positive_batch_limit_counts_exact_batches(self):
        client = DummyClient([0, 1, 2, 3], batch_size=2)
        result = backdoor_attack(
            self.model,
            client,
            self.device,
            auto_trigger=True,
            trigger_target_label=0,
            exclude_target_label=True,
            max_batches=1,
            return_details=True,
        )
        self.assertEqual(result["num_attack_samples"], 1)

    def test_attack_portion_denominator_contains_only_triggered_samples(self):
        result = self.evaluate([0, 1, 2, 3], batch_size=4, attack_portion=0.5)
        self.assertEqual(result["num_attack_samples"], 2)
        self.assertEqual(sum(v["num_samples"] for v in result["classwise_asr"].values()), 2)

    def test_no_eligible_samples_is_marked_invalid_not_zero_success(self):
        result = self.evaluate([0, 0], batch_size=2)
        self.assertEqual(result["num_attack_samples"], 0)
        self.assertFalse(result["asr_valid"])


if __name__ == "__main__":
    unittest.main()
