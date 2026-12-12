"""Regression tests for targeted backdoor poisoning and ASR evaluation.

Run from the system directory:
    python -m unittest discover -s tests -p 'test_backdoor_asr.py' -v
"""
import unittest
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, TensorDataset

from flcore.clients.clientbase import Client
from flcore.eval_attack import (
    _evaluate_client_backdoor_split,
    _prepare_backdoor_attack_batch,
)


class _AlwaysPredictTarget(torch.nn.Module):
    def forward(self, x):
        logits = torch.zeros((x.shape[0], 10), device=x.device)
        logits[:, 0] = 1.0
        return logits


class _FakeClient:
    id = 5
    batch_size = 2

    def __init__(self, labels):
        images = torch.zeros((len(labels), 3, 8, 8))
        self._loader = DataLoader(
            TensorDataset(images, torch.tensor(labels, dtype=torch.long)),
            batch_size=self.batch_size,
            shuffle=False,
        )

    def load_test_data(self):
        return self._loader


class TargetedBackdoorASRTests(unittest.TestCase):
    def test_target_class_is_excluded_and_portion_is_applied_to_eligible_samples(self):
        x = torch.zeros((4, 3, 8, 8))
        y = torch.tensor([1, 0, 2, 3])
        attack_x, attack_y = _prepare_backdoor_attack_batch(
            x, y, target_label=0, attack_portion=0.5
        )
        self.assertEqual(attack_y.tolist(), [1, 2])
        self.assertEqual(tuple(attack_x.shape), (2, 3, 8, 8))

    def test_zero_attack_portion_returns_no_attack_batch(self):
        x = torch.zeros((2, 3, 8, 8))
        y = torch.tensor([1, 2])
        attack_x, attack_y = _prepare_backdoor_attack_batch(
            x, y, target_label=0, attack_portion=0.0
        )
        self.assertIsNone(attack_x)
        self.assertIsNone(attack_y)

    def test_asr_denominator_excludes_target_class_and_respects_max_batches(self):
        client = _FakeClient([1, 0, 2, 3, 4, 0])
        model = _AlwaysPredictTarget()
        asr, count = _evaluate_client_backdoor_split(
            model,
            client,
            torch.device("cpu"),
            trigger_func=lambda x, y: (x, torch.zeros_like(y)),
            max_batches=2,
            target_label=0,
            attack_portion=1.0,
        )
        self.assertEqual(count, 3)
        self.assertAlmostEqual(asr, 1.0)

    def test_zero_max_batches_evaluates_the_complete_test_split(self):
        client = _FakeClient([1, 0, 2, 3, 4, 0])
        model = _AlwaysPredictTarget()
        asr, count = _evaluate_client_backdoor_split(
            model,
            client,
            torch.device("cpu"),
            trigger_func=lambda x, y: (x, torch.zeros_like(y)),
            max_batches=0,
            target_label=0,
            attack_portion=1.0,
        )
        self.assertEqual(count, 4)
        self.assertAlmostEqual(asr, 1.0)

    def test_training_poison_rate_selects_exact_deterministic_quota(self):
        data = [
            (torch.zeros(3, 8, 8), torch.tensor(label))
            for label in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 1]
        ]
        client = SimpleNamespace(
            backdoor_train_poison_enabled=True,
            id=5,
            backdoor_train_poison_client_id=5,
            backdoor_train_poison_rate=0.5,
            backdoor_fedosd_target_client=False,
            backdoor_train_exclude_target_label=True,
            backdoor_train_target_label=0,
            backdoor_train_seed=19,
            backdoor_label_mode="fixed_target",
            _backdoor_train_poison_logged=False,
            _apply_backdoor_patch_to_sample=lambda x: (x.clone() + 1.0, True),
            _map_backdoor_label=lambda label: 0,
        )
        first = Client._maybe_apply_backdoor_train_poison(client, data)
        second = Client._maybe_apply_backdoor_train_poison(client, data)
        poisoned_first = [idx for idx, (x, _) in enumerate(first) if float(x.sum().item()) > 0]
        poisoned_second = [idx for idx, (x, _) in enumerate(second) if float(x.sum().item()) > 0]
        self.assertEqual(len(poisoned_first), 5)
        self.assertEqual(poisoned_first, poisoned_second)
        self.assertNotIn(0, poisoned_first)

    def test_target_client_is_the_only_client_poisoned(self):
        clean_data = [(torch.zeros(3, 8, 8), torch.tensor(1))]
        other_client = SimpleNamespace(
            backdoor_train_poison_enabled=True,
            id=4,
            backdoor_train_poison_client_id=5,
        )
        unchanged = Client._maybe_apply_backdoor_train_poison(other_client, clean_data)
        self.assertIs(unchanged, clean_data)

    def test_training_poison_excludes_original_target_class(self):
        data = [
            (torch.zeros(3, 8, 8), torch.tensor(0)),
            (torch.zeros(3, 8, 8), torch.tensor(1)),
        ]
        client = SimpleNamespace(
            backdoor_train_poison_enabled=True,
            id=5,
            backdoor_train_poison_client_id=5,
            backdoor_train_poison_rate=1.0,
            backdoor_fedosd_target_client=False,
            backdoor_train_exclude_target_label=True,
            backdoor_train_target_label=0,
            backdoor_train_seed=7,
            backdoor_label_mode="fixed_target",
            _backdoor_train_poison_logged=False,
            _apply_backdoor_patch_to_sample=lambda x: (x.clone() + 1.0, True),
            _map_backdoor_label=lambda label: 0,
        )
        poisoned = Client._maybe_apply_backdoor_train_poison(client, data)
        self.assertEqual(int(poisoned[0][1].item()), 0)
        self.assertEqual(float(poisoned[0][0].sum().item()), 0.0)
        self.assertEqual(int(poisoned[1][1].item()), 0)
        self.assertGreater(float(poisoned[1][0].sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
